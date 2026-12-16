#!/usr/bin/env python3
"""Read 3D multichannel microscope stacks from Zeiss CZI, TIFF / OME-TIFF, Leica LIF and
Nikon ND2, so the spine/PSD pipeline does not depend on one vendor format.

Every reader returns the same thing: a float32 (Z, Y, X) array per channel, the xy pixel
size and the z step in µm, and the channel name.

  list_images(path)            -> one entry per image in the file (LIF/ND2/CZI can hold
                                  several positions/series); dicts with path, series, label
  describe(path, series=0)     -> channel names, shape, voxel size, dtype, raw-Airyscan flag
  read_channel(path, c, series=0) -> (array ZYX float32, px_um, dz_um, channel name)
  export_tiff(path, series, out_tif, px=None, dz=None, names=None)
                               -> writes an ImageJ hyperstack (ZCYX) + <out>.json sidecar so
                                  the analysis scripts can read any format through one path

A TIFF may carry its calibration in the ImageJ tags, in OME-XML, or in a sidecar JSON
(<file>.json, written by export_tiff); the sidecar wins, so a calibration typed in the GUI
is the one used. A TIFF with no calibration anywhere reports px/dz = None: the GUI then asks
for them instead of guessing.
"""
import json
import os
import re

import numpy as np
import tifffile

FORMATS = (".czi", ".tif", ".tiff", ".lif", ".nd2")


def kind(path):
    p = path.lower()
    if p.endswith(".czi"):
        return "czi"
    if p.endswith((".tif", ".tiff")):
        return "tif"
    if p.endswith(".lif"):
        return "lif"
    if p.endswith(".nd2"):
        return "nd2"
    raise ValueError(f"unsupported file type: {path}")


def stem_of(path):
    """Same stem rule as the analysis scripts (os.path.splitext of the basename)."""
    return os.path.splitext(os.path.basename(path))[0]


# ------------------------------------------------------------------------------- CZI


def _czi(path):
    from aicspylibczi import CziFile
    return CziFile(path)


def _czi_describe(path):
    c = _czi(path)
    md = c.meta
    sc = {d.get("Id"): float(d.find("Value").text) * 1e6
          for d in md.iter("Distance") if d.get("Id") in ("X", "Y", "Z")}
    names = [ch.get("Name") or f"C{i}" for i, ch in enumerate(md.findall(".//Dimensions/Channels/Channel"))]
    dims = c.get_dims_shape()[0]
    nz = dims.get("Z", (0, 1))[1] - dims.get("Z", (0, 1))[0]
    ny = dims.get("Y", (0, 1))[1] - dims.get("Y", (0, 1))[0]
    nx = dims.get("X", (0, 1))[1] - dims.get("X", (0, 1))[0]
    ns = dims.get("S", (0, 1))[1] - dims.get("S", (0, 1))[0]
    nc = dims.get("C", (0, 1))[1] - dims.get("C", (0, 1))[0]
    names = (names + [f"C{i}" for i in range(len(names), nc)])[:nc]
    return dict(format="czi", channel_names=names, n_channels=nc, shape=(nz, ny, nx), n_series=ns,
                px=sc.get("X"), dz=sc.get("Z"), dtype=str(c.pixel_type),
                raw_airyscan="H" in dims)


def _czi_read(path, channel, series=0):
    c = _czi(path)
    kw = dict(C=channel)
    if "S" in c.get_dims_shape()[0]:
        kw["S"] = series
    arr, _ = c.read_image(**kw)
    return np.squeeze(arr).astype(np.float32)


# ------------------------------------------------------------------------------ TIFF


def _sidecar(path):
    j = os.path.splitext(path)[0] + ".json"
    if os.path.exists(j):
        with open(j, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _tif_axes(tf):
    s = tf.series[0]
    return s.axes.upper(), s.shape


def _tif_describe(path):
    with tifffile.TiffFile(path) as tf:
        axes, shape = _tif_axes(tf)
        px = dz = None
        names = None
        if tf.is_ome:
            try:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(tf.ome_metadata)
                pix = next(e for e in root.iter() if e.tag.endswith("Pixels"))
                px = float(pix.get("PhysicalSizeX")) if pix.get("PhysicalSizeX") else None
                dz = float(pix.get("PhysicalSizeZ")) if pix.get("PhysicalSizeZ") else None
                names = [e.get("Name") for e in pix if e.tag.endswith("Channel")]
            except Exception:  # noqa: BLE001 - fall back to the ImageJ tags
                pass
        ij = tf.imagej_metadata or {}
        if px is None and "XResolution" in tf.pages[0].tags:
            num, den = tf.pages[0].tags["XResolution"].value
            if num and den and num != den:
                px = den / num
        if dz is None and ij.get("spacing"):
            dz = float(ij["spacing"])
        if not names and ij.get("Labels"):
            names = list(ij["Labels"])
        dtype = str(tf.series[0].dtype)
    sc = _sidecar(path)
    px = sc.get("px", px)
    dz = sc.get("dz", dz)
    nc = shape[axes.index("C")] if "C" in axes else 1
    nz = shape[axes.index("Z")] if "Z" in axes else 1
    if sc.get("channel_names"):
        names = sc["channel_names"]
    if not names or len(names) != nc:
        names = [f"C{i}" for i in range(nc)]
    return dict(format="tif", channel_names=names, n_channels=nc,
                shape=(nz, shape[axes.index("Y")], shape[axes.index("X")]), n_series=1,
                px=px, dz=dz, dtype=dtype, raw_airyscan=False, axes=axes)


def _tif_read(path, channel, series=0):
    with tifffile.TiffFile(path) as tf:
        axes, _ = _tif_axes(tf)
        a = tf.series[0].asarray()
    for ax in "TSQ":          # a time/position axis: take the first entry
        if ax in axes:
            a = np.take(a, 0, axis=axes.index(ax))
            axes = axes.replace(ax, "")
    if "C" in axes:
        a = np.take(a, channel, axis=axes.index("C"))
        axes = axes.replace("C", "")
    if "Z" not in axes:
        a = a[None]
        axes = "Z" + axes
    order = [axes.index(x) for x in "ZYX"]
    return np.transpose(a, order).astype(np.float32)


# ------------------------------------------------------------------------------- LIF


def _lif(path):
    from readlif.reader import LifFile
    return LifFile(path)


def _lif_describe(path, series=0):
    f = _lif(path)
    img = f.get_image(series)
    nx, ny, nz = img.dims[0], img.dims[1], img.dims[2]
    sx, _, sz = (img.scale + (None,) * 3)[:3]
    names = []
    try:   # channel names, when the LIF settings carry them
        for i, ch in enumerate(img.info.get("settings", {}).get("Channels", [])):
            names.append(ch.get("Name") or f"C{i}")
    except Exception:  # noqa: BLE001
        names = []
    nc = img.channels
    if len(names) != nc:
        names = [f"C{i}" for i in range(nc)]
    return dict(format="lif", channel_names=names, n_channels=nc, shape=(nz, ny, nx),
                n_series=f.num_images, px=1.0 / sx if sx else None, dz=1.0 / sz if sz else None,
                dtype=f"uint{img.bit_depth[0]}" if img.bit_depth else "?", raw_airyscan=False,
                series_name=img.name)


def _lif_read(path, channel, series=0):
    img = _lif(path).get_image(series)
    return np.stack([np.asarray(img.get_frame(z=z, t=0, c=channel)) for z in range(img.dims[2])]
                    ).astype(np.float32)


# ------------------------------------------------------------------------------- ND2


def _nd2_describe(path, series=0):
    import nd2
    with nd2.ND2File(path) as f:
        s = dict(f.sizes)
        vx = f.voxel_size()
        try:
            names = [c.channel.name for c in f.metadata.channels]
        except Exception:  # noqa: BLE001
            names = []
        nc = s.get("C", 1)
        if len(names) != nc:
            names = [f"C{i}" for i in range(nc)]
        return dict(format="nd2", channel_names=names, n_channels=nc,
                    shape=(s.get("Z", 1), s["Y"], s["X"]), n_series=s.get("P", 1),
                    px=float(vx.x) if vx.x else None, dz=float(vx.z) if vx.z else None,
                    dtype=str(f.dtype), raw_airyscan=False)


def _nd2_read(path, channel, series=0):
    import nd2
    with nd2.ND2File(path) as f:
        dims = list(f.sizes)
        a = f.asarray()
    for ax in dims[:]:
        if ax in ("T", "P"):
            a = np.take(a, series if ax == "P" else 0, axis=dims.index(ax))
            dims.remove(ax)
    if "C" in dims:
        a = np.take(a, channel, axis=dims.index("C"))
        dims.remove("C")
    if "Z" not in dims:
        a = a[None]
        dims.insert(0, "Z")
    return np.transpose(a, [dims.index(x) for x in "ZYX"]).astype(np.float32)


# ------------------------------------------------------------------------------- API


def describe(path, series=0):
    k = kind(path)
    d = {"czi": lambda: _czi_describe(path), "tif": lambda: _tif_describe(path),
         "lif": lambda: _lif_describe(path, series), "nd2": lambda: _nd2_describe(path, series)}[k]()
    d["path"], d["series"] = path, series
    return d


def list_images(path):
    """One entry per 3D image in the file (several for multi-position LIF/ND2/CZI)."""
    d = describe(path)
    n = d.get("n_series", 1) or 1
    out = []
    for s in range(n):
        lab = stem_of(path)
        if n > 1:
            name = describe(path, s).get("series_name") if d["format"] == "lif" else None
            lab = f"{lab}__{re.sub(r'[^A-Za-z0-9_.-]+', '_', name) if name else f's{s + 1:02d}'}"
        out.append(dict(path=path, series=s, label=lab))
    return out


def read_channel(path, channel, series=0):
    d = describe(path, series)
    reader = {"czi": _czi_read, "tif": _tif_read, "lif": _lif_read, "nd2": _nd2_read}[d["format"]]
    arr = reader(path, channel, series)
    if d["px"] is None or d["dz"] is None:
        raise ValueError(f"{os.path.basename(path)}: voxel size unknown (px={d['px']}, dz={d['dz']}); "
                         "enter it in the GUI or add a <file>.json sidecar with px and dz in µm")
    return arr, float(d["px"]), float(d["dz"]), d["channel_names"][channel]


def export_tiff(path, series, out_tif, px=None, dz=None, names=None):
    """All channels of one image as an ImageJ ZCYX hyperstack + sidecar JSON."""
    d = describe(path, series)
    px = px or d["px"]
    dz = dz or d["dz"]
    names = names or d["channel_names"]
    if px is None or dz is None:
        raise ValueError(f"{path}: voxel size unknown; give px and dz")
    reader = {"czi": _czi_read, "tif": _tif_read, "lif": _lif_read, "nd2": _nd2_read}[d["format"]]
    chans = [reader(path, c, series) for c in range(d["n_channels"])]
    a = np.stack(chans, axis=1)                    # Z C Y X
    src_int = str(d["dtype"]).startswith(("uint", "Gray"))
    a = a.astype(np.uint16) if src_int and a.max() < 65536 else a.astype(np.float32)
    os.makedirs(os.path.dirname(out_tif), exist_ok=True)
    tifffile.imwrite(out_tif, a, imagej=True, resolution=(1.0 / px, 1.0 / px),
                     metadata={"unit": "um", "spacing": dz, "axes": "ZCYX"})
    with open(os.path.splitext(out_tif)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(px=float(px), dz=float(dz), channel_names=list(names), source=path,
                       series=series), f, indent=1)
    return out_tif
