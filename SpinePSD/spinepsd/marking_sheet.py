#!/usr/bin/env python3
"""Marking sheet for SpinePSD: mark spines on paper (or in any drawing program), read the marks back.

One sheet with every stack as a pair (raw fill channel |
same image with the AUTOMATIC spine and shaft masks), max over z. The person draws on it

    RED (pure red, e.g. 255,0,0)        around something that is not a spine   -> "cut" outline
    TURQUOISE (e.g. 0,230,230)          around a spine the program missed       -> "add" outline

on either panel, open or closed shapes (an open stroke is closed by its convex hull).
Importing turns every mark into an outline in that stack's curation_outlines.json; 'Run' in tab 5
(or pipeline.py run) then applies them. The marks are read in the image pixels of each stack,
so the sheet can be any size as long as it is not cropped or rescaled.

  make    <config.json> [--blind] [--panel 400]  -> <output>/Marking_Sheet/marking_sheet.png/.tif
                                                   + marking_sheet_layout.json (where every panel is)
  import  <config.json> <marked sheet .tif/.png> [--layout <json>] [--keep-existing]

--blind: random order, panels labelled "Stack 1..n" only; the key is in the layout file.
Import replaces the outlines of every stack on the sheet (the dendrite setting is kept);
--keep-existing adds the sheet's outlines to those already saved instead.
The sheet shows the AUTOMATIC masks (isotropic/_automatic/ when a stack is already curated), because
outlines are applied to them.

"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage import morphology

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import curation as CS  # noqa: E402

PANEL, GAP, HEAD, COLS, KEY, SP = 400, 6, 30, 4, 44, 26     # sheet layout
SPINE, SHAFT = (1.0, 0.2, 0.7), (0.25, 0.45, 1.0)
A_SPINE, A_SHAFT = 0.6, 0.3
BAR_UM = 5.0
ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIALB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
LAYOUT = "marking_sheet_layout.json"


def colours(s):
    s = s.astype(int)
    R, G, B = s[..., 0], s[..., 1], s[..., 2]
    return dict(red=(R >= 200) & (G <= 80) & (B <= 80), turquoise=(R <= 90) & (G >= 190) & (B >= 190))


def disp(x, lo=0.5, hi=99.8):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


def font(p, n):
    win = "C:/Windows/Fonts/" + ("arialbd.ttf" if "Bold" in p else "arial.ttf")
    for q in (p, win):
        try:
            return ImageFont.truetype(q, n)
        except OSError:
            pass
    return ImageFont.load_default()


def place(i, w, h, panel=PANEL, cols=COLS, key=KEY):
    """where stack i's two panels sit, and how its image is fitted into a panel"""
    k = min(panel / w, panel / h)
    sw, sh = round(w * k), round(h * k)
    cell = 2 * panel + GAP
    return dict(x=(i % cols) * (cell + SP), y=key + (i // cols) * (panel + HEAD + 10) + HEAD,
                ox=(panel - sw) // 2, oy=(panel - sh) // 2, sw=sw, sh=sh, w=w, h=h, panel=panel,
                dx=[0, panel + GAP])


def regions(sheet, e):
    """marks inside one stack's two panels -> boolean regions in that stack's image pixels"""
    cm_all = colours(sheet)
    P, x, y, w, h = e["panel"], e["x"], e["y"], e["w"], e["h"]
    yy, xx = np.mgrid[0:h, 0:w]
    sy = np.clip(np.round(y + e["oy"] + (yy + 0.5) * e["sh"] / h - 0.5).astype(int), 0, sheet.shape[0] - 1)
    out = []
    for kind, cm in cm_all.items():
        for side, dx in zip(("left", "right"), e["dx"]):
            box = cm[y:y + P, x + dx:x + dx + P]
            if not box.any():
                continue
            lab, n = ndi.label(ndi.binary_dilation(box, morphology.disk(1)))
            for j in range(1, n + 1):
                m = lab == j
                f = ndi.binary_fill_holes(m)
                closed = f.sum() > m.sum() * 1.3
                if not closed:
                    f = morphology.convex_hull_image(m)
                big = np.zeros(sheet.shape[:2], bool)
                big[y:y + P, x + dx:x + dx + P] = f
                sx = np.clip(np.round(x + dx + e["ox"] + (xx + 0.5) * e["sw"] / w - 0.5).astype(int), 0,
                             sheet.shape[1] - 1)
                reg = big[sy, sx]
                if reg.any():
                    out.append(dict(kind=kind, panel=side, closed=bool(closed), region=reg))
    return out


def analysed(cfg):
    import pipeline as P
    out = []
    for f in cfg["files"]:
        seg = P.stack_dir(cfg, f)
        st = os.path.join(seg, "spinepsd_run.json")
        if f.get("include") and not f.get("problem") and os.path.exists(st):
            import stack_io
            out.append((f, seg, stack_io.stem_of(json.load(open(st, encoding="utf-8"))["input"])))
    return out


def auto_mip(seg, stem, key):
    bk = os.path.join(seg, "isotropic", CS.AUTO)
    src = bk if os.path.exists(os.path.join(bk, "DONE")) else os.path.join(seg, "isotropic")
    return tifffile.imread(os.path.join(src, f"{stem}_{key}_iso.tif")).max(0) > 0


def make(cfg_path, blind=False, panel=PANEL):
    import pipeline as P
    cfg = P.load_config(cfg_path)
    P.refresh(cfg)
    items = analysed(cfg)
    if not items:
        sys.exit("no analysed stacks - run them first")
    order = list(range(len(items)))
    if blind:
        np.random.default_rng().shuffle(order)
    out = os.path.join(cfg["output"], "Marking_Sheet")
    os.makedirs(out, exist_ok=True)
    rows = int(np.ceil(len(items) / COLS))
    W = COLS * (2 * panel + GAP) + (COLS - 1) * SP
    S = Image.new("RGB", (W, KEY + rows * (panel + HEAD + 10)), "white")
    dr = ImageDraw.Draw(S)
    fb, fr = font(ARIALB, 20), font(ARIAL, 17)
    kx = 8
    for name, col in (("automatic spines", SPINE), ("shaft", SHAFT)):
        dr.rectangle([kx, 12, kx + 22, 34], fill=tuple(int(c * 255) for c in col))
        dr.text((kx + 30, 12), name, fill="black", font=fb)
        kx += 30 + int(dr.textlength(name, font=fb)) + 26
    dr.text((kx, 14), "Draw RED around what is not a spine, TURQUOISE around a missed spine (either panel). "
            "Do not crop or resize the sheet. Max over z. Bar = 5 µm.", fill="black", font=fr)
    lay = dict(sheet_size=list(S.size), blind=blind, stacks=[])
    for pos, i in enumerate(order):
        f, seg, stem = items[i]
        raw = tifffile.imread(glob.glob(os.path.join(seg, f"{stem}_*_raw.tif"))[0])
        g = disp(raw.max(0).astype(float))
        sp, sh = auto_mip(seg, stem, "spine_labels"), auto_mip(seg, stem, "shaft_mask")
        assert sp.shape == g.shape, (sp.shape, g.shape)
        left = np.dstack([g, g, g])
        right = left.copy()
        right[sh] = right[sh] * (1 - A_SHAFT) + np.array(SHAFT) * A_SHAFT
        right[sp] = right[sp] * (1 - A_SPINE) + np.array(SPINE) * A_SPINE
        txt = open(os.path.join(seg, "PROCESSING_PARAMETERS.txt"), encoding="utf-8").read()
        px = float(re.search(r"isotropic ([\d.]+) µm voxels", txt).group(1))
        e = place(pos, g.shape[1], g.shape[0], panel)
        for dx, arr in zip(e["dx"], (left, right)):
            im = Image.fromarray((arr * 255).astype(np.uint8)).resize((e["sw"], e["sh"]), Image.LANCZOS)
            cv = Image.new("RGB", (panel, panel), "black")
            cv.paste(im, (e["ox"], e["oy"]))
            k = e["sw"] / g.shape[1]
            ImageDraw.Draw(cv).rectangle([12, panel - 18, 12 + BAR_UM / px * k, panel - 13], fill="white")
            S.paste(cv, (e["x"] + dx, e["y"]))
        name = f"Stack {pos + 1}" if blind else f"{f['condition']} {f['stack']}"
        dr.text((e["x"] + 4, e["y"] - HEAD + 5), name, fill="black", font=fb)
        lay["stacks"].append(dict(e, label=name, seg=os.path.relpath(seg, cfg["output"]), stem=stem,
                                  condition=f["condition"], stack=f["stack"]))
    S.save(os.path.join(out, "marking_sheet.png"))
    tifffile.imwrite(os.path.join(out, "marking_sheet.tif"), np.asarray(S), photometric="rgb", compression="zlib")
    json.dump(lay, open(os.path.join(out, LAYOUT), "w", encoding="utf-8"), indent=1)
    print(f"{len(items)} stacks -> {out}/marking_sheet.png ({S.size[0]} x {S.size[1]})")
    return out


def read_sheet(path):
    a = tifffile.imread(path) if path.lower().endswith((".tif", ".tiff")) else np.asarray(Image.open(path).convert("RGB"))
    return a[..., :3]


def import_marks(cfg_path, sheet_path, layout=None, keep_existing=False):
    import pipeline as P
    cfg = P.load_config(cfg_path)
    layout = layout or os.path.join(cfg["output"], "Marking_Sheet", LAYOUT)
    lay = json.load(open(layout, encoding="utf-8"))
    s = read_sheet(sheet_path)
    if list(s.shape[1::-1]) != lay["sheet_size"]:
        sys.exit(f"the marked sheet is {s.shape[1]} x {s.shape[0]} px but the sheet was made "
                 f"{lay['sheet_size'][0]} x {lay['sheet_size'][1]} - it must not be cropped or resized")
    rows = []
    for e in lay["stacks"]:
        seg = os.path.join(cfg["output"], e["seg"])
        regs = regions(s, e)
        d = CS.load(seg) or CS.empty([e["h"], e["w"]])
        if d.get("image_shape") is None:
            d["image_shape"] = [e["h"], e["w"]]
        if not keep_existing:
            d["outlines"] = []
        for r in regs:
            CS.add_outline(d, "cut" if r["kind"] == "red" else "add", r["region"],
                           source=f"marking sheet ({r['kind']}, {r['panel']} panel)")
        CS.save(seg, d)
        rows.append((e["label"], sum(r["kind"] == "red" for r in regs), sum(r["kind"] != "red" for r in regs)))
        print(f"{e['label']:30s} {rows[-1][1]:3d} cut  {rows[-1][2]:3d} add")
    print(f"{len(rows)} stacks: {sum(r[1] for r in rows)} cut, {sum(r[2] for r in rows)} add outlines saved. "
          "Run the project (tab 5 'Run', or pipeline.py run) to apply them.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "import"])
    ap.add_argument("config")
    ap.add_argument("sheet", nargs="?")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--panel", type=int, default=PANEL)
    ap.add_argument("--layout")
    ap.add_argument("--keep-existing", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.config, a.blind, a.panel)
    else:
        if not a.sheet:
            sys.exit("give the marked sheet")
        import_marks(a.config, a.sheet, a.layout, a.keep_existing)


if __name__ == "__main__":
    main()
