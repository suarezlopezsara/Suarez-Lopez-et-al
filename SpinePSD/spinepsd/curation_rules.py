#!/usr/bin/env python3
"""Small helpers used by curation.py: per-spine measurements after an edit, bounding-box crop,
reading the saved segmentation parameters, and where the measured image falls to a set level
along the dendrite normal (used to narrow the shaft)."""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_spines import split_head_neck  # noqa: E402


def read_params(pp):
    a, on = {}, False
    for ln in open(pp, encoding="utf-8"):
        if ln.startswith("parameters:"):
            on = True
            continue
        if on and ln.startswith("  ") and " = " in ln:
            k, v = ln.strip().split(" = ", 1)
            for f in (int, float):
                try:
                    v = f(v)
                    break
                except ValueError:
                    pass
            else:
                v = {"True": True, "False": False, "None": None}.get(v, v)
            a[k] = v
        elif on and not ln.strip():
            break
    return SimpleNamespace(**a)


def spine_row(lab_id, S, sl, near, dt_fg, d_sh, C, px, zf, nz, a):
    b = S & near[sl]
    if not b.any():          # not touching the shaft: start from its voxel nearest the shaft
        dd = np.where(S, d_sh[sl], np.inf)
        b = dd <= dd.min()
    h, nk, meas = split_head_neck(S, b, dt_fg[sl], px, a)
    zz, yy, xx = np.nonzero(S)
    zz, yy, xx = zz + sl[0].start, yy + sl[1].start, xx + sl[2].start
    ax_i = C["ax"][zz, yy, xx]
    far = np.argmax(d_sh[zz, yy, xx])
    sv, wv = C["s"][zz[far], yy[far], xx[far]], C["w"][zz[far], yy[far], xx[far]]
    ang = math.degrees(math.atan2(wv, abs(sv)))
    direction = "up (+z)" if ang > 45 else "down (-z)" if ang < -45 else "in-plane"
    row = dict(spine_id=int(lab_id), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()},
               volume_um3=round(S.sum() * px ** 3, 4),
               head_volume_um3=round(float(h.sum()) * px ** 3, 4),
               neck_volume_um3=round(float(nk.sum()) * px ** 3, 4),
               height_above_shaft_um=round(float(d_sh[zz, yy, xx].max()) * px, 3),
               tip_elevation_deg=round(ang, 1), direction=direction,
               along_axis_um=round(float(np.median(ax_i[ax_i >= 0])) * px, 2) if (ax_i >= 0).any() else np.nan,
               centroid_x_px=round(float(xx.mean()), 1), centroid_y_px=round(float(yy.mean()), 1),
               centroid_z_native=round(float(zz.mean()) / zf, 2),
               touches_stack_top_or_bottom=bool(zz.min() == 0 or zz.max() == nz - 1))
    return row, h, nk


def crop(m, pad=2):
    sl = ndi.find_objects(m.astype(np.uint8))[0]
    return tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(sl, m.shape))


def level_dist(img, P, D, px, rel, maxd_um=3.0, centre_um=0.25):
    """Distance from the axis to where img falls below rel x the peak near the axis."""
    steps = np.arange(-centre_um / px, maxd_um / px, 0.5)
    pts = P[:, None, :] + steps[None, :, None] * D[:, None, :]
    v = ndi.map_coordinates(img, pts.reshape(-1, 3).T, order=1, mode="constant",
                            cval=0).reshape(len(P), len(steps))
    c = np.flatnonzero(np.abs(steps) <= centre_um / px)
    out = np.full(len(P), np.nan)
    for i in range(len(P)):
        j0 = c[np.argmax(v[i, c])]
        pk = v[i, j0]
        if pk <= 0:
            continue
        below = np.flatnonzero(v[i, j0:] < rel * pk)
        if len(below):
            out[i] = max(steps[j0 + below[0]], 0)
    return out
