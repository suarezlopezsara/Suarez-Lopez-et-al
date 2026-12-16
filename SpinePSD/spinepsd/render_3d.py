#!/usr/bin/env python3
"""3D render of a spine segmentation made by segment_spines.py.

Reads the ISOTROPIC masks the segmentation wrote (so nothing is re-detected) and
draws them as smoothed surfaces:
    shaft                       translucent blue-grey
    spine head                  magenta
    spine neck                  gold
    spine, no distinct head     cyan       (thin_nohead / filopodium)
    detached-head candidate     green      (not counted)
    other GFP (context)         faint grey (optional, --context)
    Shank2 PSD on a spine       blue       (optional, --psd: only puncta that
                                measure_psd.py assigned to a spine;
                                shaft and detached-head puncta are left out)

--minimal draws ONLY the shaft, the spines (one colour, translucent) and the Shank2 PSDs on
spines: no head/neck split, no detached heads, no context. Files get a _spine_shaft_PSD suffix;
--out sends them to another folder.

Outputs into <segmentation folder>/Render_3D/:
    *_top.png / _oblique.png / _side.png      stills (and *_labelled versions with spine ids)
    *_rotate_about_dendrite.mp4               360° turn about the dendrite's own long axis,
                                              starting from the microscope's top view
    PROCESSING_PARAMETERS.txt

Needs pyvista (requirements-render.txt):
    python render_3d.py <segmentation folder>
"""
import argparse
import csv
import glob
import math
import os
import sys
from datetime import datetime

import numpy as np
import pyvista as pv
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shutil  # noqa: E402
import subprocess  # noqa: E402
from PIL import ImageFont  # noqa: E402

# --- font + H.264 writer (ffmpeg via a pipe) ---
FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/System/Library/Fonts/Helvetica.ttc"]


def load_font(px):
    for p in FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, px)
            except OSError:
                pass
    return ImageFont.load_default()


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    for d in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/opt/local/bin"):
        c = os.path.join(d, "ffmpeg")
        if os.path.exists(c):
            return c
    return None


class Writer:
    def __init__(self, path, w, h, ffmpeg, fps, crf):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.tmp = path, path + ".tmp.mp4"
        self.proc = subprocess.Popen(
            [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "%dx%d" % (w, h), "-r", str(fps), "-i", "-", "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.tmp],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE)

    def write(self, rgb):
        self.proc.stdin.write(np.ascontiguousarray(rgb, np.uint8).tobytes())

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        err = self.proc.stderr.read()
        if self.proc.wait() != 0:
            raise RuntimeError(err.decode("replace")[-1500:])
        os.replace(self.tmp, self.path)

COL = dict(shaft=(0.62, 0.70, 0.88), head=(0.95, 0.25, 0.65), neck=(1.0, 0.80, 0.20),
           nohead=(0.35, 0.80, 0.95), detached=(0.45, 0.95, 0.45), context=(0.75, 0.75, 0.75),
           psd=(0.15, 0.40, 1.0), spine=(0.95, 0.25, 0.65))
NAMES = dict(shaft="shaft", head="spine head", neck="spine neck",
             nohead="spine, no distinct head", detached="detached head (not counted)",
             context="other GFP", psd="Shank2 PSD on a spine", spine="spine")


def find(folder, key):
    f = glob.glob(os.path.join(folder, "isotropic", f"*_{key}_iso.tif"))
    if not f:
        sys.exit(f"missing isotropic/*_{key}_iso.tif in {folder}")
    return tifffile.imread(f[0])


def voxel_um(folder):
    with open(os.path.join(folder, "PROCESSING_PARAMETERS.txt"), encoding="utf-8") as f:
        for line in f:
            if "to isotropic" in line:
                return float(line.split("to isotropic")[1].split()[0])
    sys.exit("voxel size not found in PROCESSING_PARAMETERS.txt")


def surface(mask, um, sigma, n_iter):
    """Smoothed iso-surface of a binary (z, y, x) mask, world coords (x, -y, z) in µm."""
    if not mask.any():
        return None
    v = ndi.gaussian_filter(np.pad(mask.astype(np.float32), 2), sigma)
    v = v[:, ::-1, :].transpose(2, 1, 0)                 # (x, y_flipped, z)
    g = pv.ImageData(dimensions=v.shape, spacing=(um, um, um), origin=(-2 * um, -2 * um, -2 * um))
    g.point_data["v"] = v.ravel(order="F")
    m = g.contour([0.5], scalars="v")
    if m.n_points == 0:
        return None
    return m.smooth_taubin(n_iter=n_iter, pass_band=0.05) if n_iter else m


def world(zyx, shape_y, um):
    z, y, x = zyx
    return np.array([x * um, (shape_y - 1 - y) * um, z * um])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of segment_spines.py")
    ap.add_argument("--margin-um", type=float, default=1.5, help="xy margin around the segmentation")
    ap.add_argument("--context", action="store_true", help="also draw the other GFP foreground, faint")
    ap.add_argument("--context-opacity", type=float, default=0.10)
    ap.add_argument("--shaft-opacity", type=float, default=0.45)
    ap.add_argument("--sigma-vox", type=float, default=0.8)
    ap.add_argument("--smooth-iter", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=240, help="frames per 360° turn")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--bar-um", type=float, default=5.0)
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--psd", action="store_true",
                    help="draw the Shank2 puncta assigned to SPINES (PSD_enrichment/ output); "
                         "spines go translucent so the PSD inside shows; files get a _spinePSD suffix")
    ap.add_argument("--spine-opacity", type=float, default=0.35, help="spine opacity with --psd")
    ap.add_argument("--minimal", action="store_true",
                    help="only shaft + spines (one colour) + Shank2 PSDs on spines; implies --psd")
    ap.add_argument("--out", default=None, help="output folder (default <folder>/Render_3D)")
    ap.add_argument("--label", default=None, help="title prefix, e.g. 'WT' (default: none)")
    a = ap.parse_args()
    if a.minimal:
        a.psd, a.context = True, False

    folder = os.path.abspath(a.folder)
    stem = os.path.basename(folder)
    title = f"{a.label} · {stem}" if a.label else stem
    out = os.path.abspath(a.out) if a.out else os.path.join(folder, "Render_3D")
    os.makedirs(out, exist_ok=True)
    um = voxel_um(folder)

    spine = find(folder, "spine_labels")
    head = find(folder, "head_labels") > 0
    neck = find(folder, "neck_labels") > 0
    shaft = find(folder, "shaft_mask") > 0
    det = find(folder, "detached_head_candidates") > 0
    fg = find(folder, "foreground_mask") > 0
    nohead = (spine > 0) & ~head & ~neck

    # crop to the segmentation (+ margin in xy, full depth)
    seg = shaft | (spine > 0) | (det if not a.minimal else False)
    zz, yy, xx = np.nonzero(seg)
    mg = int(round(a.margin_um / um))
    y0, y1 = max(0, yy.min() - mg), min(seg.shape[1], yy.max() + mg + 1)
    x0, x1 = max(0, xx.min() - mg), min(seg.shape[2], xx.max() + mg + 1)
    cs = (slice(None), slice(y0, y1), slice(x0, x1))
    ny = y1 - y0

    if a.minimal:
        parts = dict(shaft=shaft[cs], spine=(spine > 0)[cs])
    else:
        parts = dict(shaft=shaft[cs], head=head[cs], neck=neck[cs], nohead=nohead[cs], detached=det[cs])
    if a.context:
        parts["context"] = fg[cs] & ~ndi.binary_dilation(seg[cs], iterations=2)
    meshes = {k: surface(m, um, a.sigma_vox, a.smooth_iter) for k, m in parts.items()}
    psd_ids, psd_hosts = [], {}
    if a.psd:
        # only puncta the enrichment script put on a spine; shaft / detached / other neurite dropped
        pdir = os.path.join(folder, "PSD_enrichment")
        pcsv = glob.glob(os.path.join(pdir, "*_psd_rin1_enrichment.csv"))
        plab = glob.glob(os.path.join(pdir, "*_psd_labels_on_dendrite_iso.tif"))
        if not (pcsv and plab):
            sys.exit("run measure_psd.py first (PSD_enrichment/ missing)")
        with open(pcsv[0], encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["compartment"] == "spine":
                    psd_ids.append(int(r["psd_id"]))
                    psd_hosts[int(r["psd_id"])] = int(float(r["host_id"]))
        pl_iso = tifffile.imread(plab[0])
        assert pl_iso.shape == spine.shape, (pl_iso.shape, spine.shape)
        psd_mask = np.isin(pl_iso, psd_ids)[cs]
        meshes["psd"] = surface(psd_mask, um, a.sigma_vox, a.smooth_iter)
    print({k: (0 if m is None else m.n_points) for k, m in meshes.items()})

    # dendrite axis from the shaft voxels (PCA), centre = shaft centroid
    sz, sy, sx = np.nonzero(parts["shaft"])
    P = np.c_[sx * um, (ny - 1 - sy) * um, sz * um]
    c = P.mean(0)
    axis = np.linalg.svd(P - c, full_matrices=False)[2][0]
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    if axis[0] < 0:
        axis = -axis
    ez = np.array([0.0, 0, 1])
    nrm = np.cross(axis, ez)                                 # in-plane normal
    span = float(np.ptp(P @ axis)) + 2 * a.margin_um

    # spine centroids (for the labelled stills)
    ids, cents = [], []
    sp = spine[cs]
    for i in np.unique(sp):
        if i == 0:
            continue
        z_, y_, x_ = np.nonzero(sp == i)
        ids.append(int(i))
        cents.append(world((z_.mean(), y_.mean(), x_.mean()), ny, um))
    classes = {}
    csvs = glob.glob(os.path.join(folder, "*_spines_3d.csv"))
    if csvs:
        with open(csvs[0], encoding="utf-8") as f:
            for r in csv.DictReader(f):
                classes[int(r["spine_id"])] = r["class"]

    W, H = a.width, a.height
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("black")
    pl.enable_parallel_projection()
    opac = dict(shaft=a.shaft_opacity, context=a.context_opacity)
    if a.psd:
        opac.update(nohead=a.spine_opacity, neck=a.spine_opacity, head=a.spine_opacity,
                    detached=a.spine_opacity, spine=a.spine_opacity)
    for k in ("context", "shaft", "spine", "nohead", "neck", "head", "detached", "psd"):
        m = meshes.get(k)
        if m is None:
            continue
        op = opac.get(k, 1.0)
        pl.add_mesh(m, color=COL[k], opacity=op, smooth_shading=True,
                    specular=0.3, specular_power=20, ambient=0.25, name=k)
    def camera(theta_deg, lean=0.0):
        th = math.radians(theta_deg)
        d = math.cos(th) * ez + math.sin(th) * nrm + lean * axis
        d /= np.linalg.norm(d)
        up = np.cross(d, axis)
        up /= np.linalg.norm(up)
        pl.camera.focal_point = c
        pl.camera.position = c + d * 100
        pl.camera.up = up
        pl.camera.parallel_scale = 0.55 * span * H / W
        pl.render()                     # screenshot() returns the PREVIOUS frame without this
        return pl.screenshot(return_img=True)[..., :3]

    font = load_font(int(H / 36))
    small = load_font(int(H / 48))
    present = [k for k in ("shaft", "spine", "head", "neck", "nohead", "detached", "psd", "context")
               if meshes.get(k) is not None]

    def overlay(img, title, angle_txt=None):
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        pad = int(H / 40)
        d.text((pad, pad), title, fill="white", font=font)
        y = pad + int(H / 22)
        for k in present:
            s = int(H / 50)
            d.rectangle([pad, y, pad + s, y + s], fill=tuple(int(255 * v) for v in COL[k]))
            d.text((pad + s + 10, y - 3), NAMES[k], fill="white", font=small)
            y += int(s * 1.6)
        if angle_txt:
            d.text((W - pad - d.textlength(angle_txt, font=font), pad), angle_txt, fill="white", font=font)
        # scale bar on screen: parallel projection, so µm -> px is the same everywhere
        ppu = H / (2 * pl.camera.parallel_scale)
        L = a.bar_um * ppu
        x0b, yb = pad, H - pad - int(H / 25)
        d.rectangle([x0b, yb, x0b + L, yb + max(3, H // 270)], fill="white")
        lab = f"{a.bar_um:g} µm"
        d.text((x0b + L / 2 - d.textlength(lab, font=small) / 2, yb + 10), lab, fill="white", font=small)
        return np.asarray(im)

    sfx = "_spine_shaft_PSD" if a.minimal else ("_spinePSD" if a.psd else "")
    views = dict(top=(0.0, 0.0, "top view (as on the microscope)"),
                 oblique=(50.0, 0.25, "oblique view"),
                 side=(90.0, 0.0, "side view (z up)"))
    for nm, (th, lean, ttl) in views.items():
        Image.fromarray(overlay(camera(th, lean), f"{title} · {ttl}")).save(
            os.path.join(out, f"{stem}_{nm}{sfx}.png"))
    # labelled stills
    if ids:
        pl.add_point_labels(np.array(cents), [str(i) for i in ids], font_size=max(10, H // 70),
                            text_color="white", shape=None, show_points=False,
                            always_visible=True, name="ids")
        for nm in ("top", "oblique"):
            th, lean, ttl = views[nm]
            Image.fromarray(overlay(camera(th, lean), f"{title} · {ttl} · spine ids = CSV")).save(
                os.path.join(out, f"{stem}_{nm}{sfx}_labelled.png"))
        pl.remove_actor("ids")

    movie = None
    if not a.stills_only:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            print("ffmpeg not found - stills only")
        else:
            movie = os.path.join(out, f"{stem}_rotate_about_dendrite{sfx}.mp4")
            wr = Writer(movie, W, H, ffmpeg, a.fps, a.crf)
            for f in range(a.frames):
                th = 360.0 * f / a.frames
                wr.write(overlay(camera(th), f"{title} · rotating about the dendrite axis",
                                 f"{th:.0f}° from top view"))
            wr.close()
    pl.close()

    with open(os.path.join(out, f"PROCESSING_PARAMETERS{sfx}.txt"), "w", encoding="utf-8") as f:
        f.write(f"3D render of the spine segmentation  {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"script: {os.path.abspath(__file__)}\nsegmentation: {folder}\n")
        f.write("input = the isotropic masks written by segment_spines.py; nothing re-detected\n")
        f.write(f"voxel {um:.5f} µm (isotropic); crop y {y0}-{y1}, x {x0}-{x1}, all z\n")
        f.write(f"surfaces: Gaussian sigma {a.sigma_vox} voxel on each binary mask, iso-surface at 0.5, "
                f"Taubin smoothing {a.smooth_iter} iterations (display only)\n")
        f.write(f"shaft opacity {a.shaft_opacity}; context {'on' if a.context else 'off'}\n")
        f.write(f"camera: parallel projection; turn = rotation about the dendrite's long axis "
                f"(PCA of shaft voxels), 0° = top view; {a.frames} frames at {a.fps} fps, CRF {a.crf}\n")
        f.write(f"scale bar {a.bar_um} µm, drawn on screen (valid: parallel projection, no perspective)\n")
        f.write("colours: " + "; ".join(f"{NAMES[k]} {COL[k]}" for k in present) + "\n")
        if a.psd:
            f.write(f"Shank2 PSDs drawn: {len(psd_ids)} puncta assigned to a spine by measure_psd.py "
                    f"(ids {psd_ids}; host spine {psd_hosts}); each punctum drawn whole, including any part "
                    f"outside its spine. Puncta on the shaft, on detached heads and on other neurites are NOT drawn. "
                    f"Spines (head/neck/no-head) and detached heads at opacity {a.spine_opacity} so the PSD inside shows.\n")
        if a.minimal:
            f.write("MINIMAL mode: only shaft, spines (one colour, no head/neck split) and the PSDs above are drawn; "
                    "detached heads, other GFP and non-spine PSDs are left out.\n")
        f.write(f"spines {len(ids)}; classes {dict((k, list(classes.values()).count(k)) for k in set(classes.values()))}\n")
        f.write("caveat: z extent is inflated by axial blur (PSF z ~3-4x xy), so every object looks "
                "taller than it is; surface smoothing is cosmetic.\n")
    print("wrote", out, "movie" if movie else "")


if __name__ == "__main__":
    main()
