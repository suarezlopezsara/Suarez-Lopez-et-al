#!/usr/bin/env python3
"""Replayable hand curation for SpinePSD: outlines, a left-out piece of dendrite, missed-spine
points, a narrower shaft.

Hand corrections are saved as instructions, not as edited masks, so the result can be rebuilt
from the automatic segmentation plus the saved instructions:

  <stack>/curation_outlines.json   what the person marked; nothing else is needed to rebuild
      outlines: top-view regions in image pixels (stored as row runs), each
          "cut"  = what is inside is not spine: every spine voxel under it is removed (all z);
                   a cut spine keeps its largest remaining piece only if it still passes the
                   segmentation's own spine rules (>= min_obj_um3, touching the shaft, >=
                   min_height_um above it), else it is deleted. The shaft is never cut.
          "add"  = a missed spine: inside the outline (all z), foreground at or above the stack's
                   spine floor, not in another spine, not in the inner half of the shaft band;
                   the connected piece with most signal, trimmed to trim_rel of its own peak
                   (the same trim as the automatic spines). Added voxels leave the shaft.
      dendrite: keep_from_point / keep_to_point (z, y, x on the saved dendrite axis): the axis
          before / after that point is another neuron's dendrite. Shaft voxels nearest a left-out
          axis point are removed; a spine or detached head goes if most of its voxels are nearest
          one; the dendrite length is shortened by the same fraction of the axis.
      points: "missed spine here" marks, [y, x] in image pixels (e.g. a reviewer's arrow): a round
          outline of point_radius_um is put on the brightest allowed signal within point_snap_um of
          the point, and handled like an "add" outline, except that it may never take a voxel of the
          FINAL shaft (the narrowed shaft when narrowing is on, else the whole shaft).
  settings (project): narrow shaft = off | base_empty | base_to_spine
      the shaft is cut back to where the measured image falls below shaft_rel (0.5) of its peak
      on the dendrite axis (per axis point and side, smoothed like the shaft band, no margin);
      base_empty    : the freed band belongs to neither spine nor shaft
      base_to_spine : freed voxels beneath a spine's own base join it
      The paper used base_empty with shaft_rel 0.15 (shaft edge at 15 % of the axis peak). Voxels
      in both the spine and the shaft mask stay spine.

Order: outlines (cut, then add) -> dendrite piece -> points -> narrow shaft. Each apply starts again from the
untouched automatic segmentation, kept in isotropic/_automatic/, so editing an outline and applying
again never stacks edits on top of edits.

Checked: replaying the saved instructions on the automatic masks rebuilds the hand-curated
masks of the paper voxel for voxel.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

OUTLINES = "curation_outlines.json"
AUTO = "_automatic"
NARROW_MODES = ("off", "base_empty", "base_to_spine")
MASKS = ("spine_labels", "head_labels", "neck_labels", "shaft_mask", "detached_head_candidates")
BASE_PAD_UM = 0.15


# ------------------------------------------------------------------ the instruction file

def rle_encode(m):
    runs = []
    for r in np.flatnonzero(m.any(1)):
        row = np.concatenate([[0], m[r].astype(np.int8), [0]])
        d = np.flatnonzero(np.diff(row))
        runs += [[int(r), int(a), int(b)] for a, b in zip(d[::2], d[1::2])]
    return runs


def rle_decode(runs, shape):
    m = np.zeros(shape, bool)
    for r, a, b in runs:
        m[r, a:b] = True
    return m


def empty(shape=None):
    return dict(version=1, image_shape=list(shape) if shape else None, outlines=[], points=[],
                dendrite=dict(keep_from_point=None, keep_to_point=None))


def load(seg):
    p = os.path.join(seg, OUTLINES)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    d.setdefault("outlines", [])
    d.setdefault("points", [])
    d.setdefault("dendrite", dict(keep_from_point=None, keep_to_point=None))
    return d


def save(seg, d):
    p = os.path.join(seg, OUTLINES)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    os.replace(tmp, p)


def has_edits(d):
    return bool(d) and (bool(d.get("outlines")) or bool(d.get("points"))
                        or any((d.get("dendrite") or {}).values()))


def settings(cfg):
    c = cfg.get("curation") or {}
    return dict(narrow_shaft=c.get("narrow_shaft", "off"), shaft_rel=float(c.get("shaft_rel", 0.5)),
                min_add_um3=float(c.get("min_add_um3", 0.005)),
                point_radius_um=float(c.get("point_radius_um", 0.6)),
                point_snap_um=float(c.get("point_snap_um", 0.4)))


def post_hash(cfg, seg):
    """None when there is nothing to apply (old projects: unchanged behaviour), else a hash of the
    instructions + settings, so a change re-applies them without segmenting again."""
    d = load(seg)
    s = settings(cfg)
    if not has_edits(d) and s["narrow_shaft"] == "off":
        return None
    blob = json.dumps(dict(o=d if has_edits(d) else None, s=s), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def add_point(d, y, x, source="clicked"):
    d.setdefault("points", []).append(dict(yx=[round(float(y), 2), round(float(x), 2)], source=source,
                                           when=time.strftime("%Y-%m-%d %H:%M")))
    return d


def import_points_csv(path, cfg_files=None):
    """CSV with columns x, y (image pixels) and stack (+ optional construct, arrow/id, note).
    Returns {(construct or None, stack): [(y, x, source), ...]} in file order."""
    import pandas as pd
    t = pd.read_csv(path)
    low = {c.lower(): c for c in t.columns}
    for need in ("x", "y", "stack"):
        if need not in low:
            raise SystemExit(f"{os.path.basename(path)}: needs columns x, y, stack (has {list(t.columns)})")
    con = low.get("construct") or low.get("condition")
    idc = low.get("arrow") or low.get("id")
    out = {}
    for r in t.itertuples(index=False):
        r = r._asdict()
        k = (str(r[con]) if con else None, str(r[low["stack"]]))
        src = f"{os.path.basename(path)}" + (f" #{r[idc]}" if idc else "")
        out.setdefault(k, []).append((float(r[low["y"]]), float(r[low["x"]]), src))
    return out


def import_points_to_project(cfg, path, replace=True, stack_dir=None):
    """Write the points of a CSV (see import_points_csv) into the matching stacks' instruction files.
    A row matches a stack by stack name, and by condition / folder when the CSV has a construct column.
    replace=True replaces each matched stack's saved points; outlines and dendrite are kept.
    Returns (rows [(label, n_points)], unmatched keys)."""
    pts = import_points_csv(path)
    rows, used = [], set()
    for f in cfg.get("files", []):
        for (con, st), lst in pts.items():
            if st != f.get("stack"):
                continue
            if con is not None and con not in (f.get("condition"), f.get("folder")) \
                    and not str(f.get("folder", "")).endswith(con):
                continue
            seg = stack_dir(cfg, f) if stack_dir else os.path.join(cfg["output"], f["folder"], f["stack"])
            if not os.path.isdir(seg):
                continue
            d = load(seg) or empty()
            if replace:
                d["points"] = []
            for y, x, src in lst:
                add_point(d, y, x, source=src)
            save(seg, d)
            used.add((con, st))
            rows.append((f"{f.get('condition', f.get('folder'))} / {st}", len(lst)))
    return rows, [k for k in pts if k not in used]


def add_outline(d, kind, mask, polygon=None, source="drawn"):
    assert kind in ("cut", "add")
    d["outlines"].append(dict(kind=kind, rle=rle_encode(mask), polygon=polygon, source=source,
                              when=time.strftime("%Y-%m-%d %H:%M")))
    return d


# ------------------------------------------------------------------ helpers

def _imread(p):
    import tifffile
    return tifffile.imread(p)


def _px_of(path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        xr = tf.pages[0].tags["XResolution"].value
    return xr[1] / xr[0]


def restore_or_backup(seg, stem):
    """First apply: copy the automatic result to isotropic/_automatic/. Later applies: put it back
    first. Returns the backup folder."""
    iso = os.path.join(seg, "isotropic")
    bk = os.path.join(iso, AUTO)
    files = [os.path.join(iso, f"{stem}_{k}_iso.tif") for k in MASKS] + \
        [os.path.join(iso, f"{stem}_dendrite_axis_iso.csv"), os.path.join(seg, f"{stem}_spines_3d.csv"),
         os.path.join(seg, "PROCESSING_PARAMETERS.txt")]
    files += [q for q in (os.path.join(seg, f"{stem}_{k}.tif") for k in MASKS) if os.path.exists(q)
              or os.path.exists(os.path.join(bk, os.path.basename(q)))]     # native-plane copies
    if not os.path.exists(os.path.join(bk, "DONE")):
        os.makedirs(bk, exist_ok=True)
        for f in files:
            shutil.copy2(f, bk)
        open(os.path.join(bk, "DONE"), "w", encoding="utf-8").write("automatic segmentation, before hand curation\n")
    else:
        for f in files:
            shutil.copy2(os.path.join(bk, os.path.basename(f)), f)
    return bk


def drop_backup(seg):
    """Called before a new automatic segmentation: the backup would describe the old one."""
    bk = os.path.join(seg, "isotropic", AUTO)
    if os.path.exists(bk):
        shutil.rmtree(bk)


def remove(seg, stem, log_fn=print):
    """All outlines deleted and narrowing off: put the automatic masks back."""
    bk = os.path.join(seg, "isotropic", AUTO)
    if not os.path.exists(os.path.join(bk, "DONE")):
        return "nothing to undo"
    restore_or_backup(seg, stem)
    shutil.rmtree(bk)
    q = os.path.join(seg, f"{stem}_hand_curation.csv")
    if os.path.exists(q):
        os.remove(q)
    log_fn("    hand curation removed: automatic masks restored")
    return "automatic masks restored"


def measure_image(src, channel, fg, bg_gap_um):
    """The image the PSD step measures (export_measure_image.py): raw, sigma 0.7 px in-plane,
    linear z to cubic voxels, minus the median of voxels > bg_gap_um from the foreground."""
    from scipy import ndimage as ndi
    from segment_spines import iso_planes, read_stack, to_iso
    g_raw, px, dz, _ = read_stack(src, int(channel))
    n_iso, _ = iso_planes(g_raw.shape[0], px, dz)
    g = to_iso(ndi.gaussian_filter(g_raw, (0, 0.7, 0.7)), n_iso)
    far = ~ndi.binary_dilation(fg, iterations=max(1, int(bg_gap_um / px)))
    return (g - float(np.median(g[far]))).astype(np.float32)


# ------------------------------------------------------------------ step 1: outlines

def apply_outlines(M, regs, a, px, zf, min_add_um3, log):
    """regs: list of dict(kind='cut'|'add', region=2D bool). Same rules as
    curation_rules.curate (red = cut, turquoise = add)."""
    import pandas as pd
    from scipy import ndimage as ndi
    from curation_rules import crop, spine_row
    from segment_spines import CUBE, shaft_and_coords, trim_piece

    spine, shaft, fg, det, th, P = M["spine"], M["shaft"], M["fg"], M["det"], M["th"], M["P"]
    shaft_pre, C, _, _, _ = shaft_and_coords(fg, P, px, a)
    n_diff = int((shaft & ~shaft_pre).sum() + (shaft_pre & ~shaft & (spine == 0)).sum())
    if n_diff > 0.01 * shaft.sum():
        log.append(dict(mark="check", outcome=f"WARNING rebuilt shaft differs from the saved shaft by {n_diff} voxels"))
    floor = a.local_rel * float(np.median(th[shaft])) if a.local_rel > 0 else 0.0
    ids0 = [int(i) for i in np.unique(spine) if i]
    vol0 = {int(i): int(c) for i, c in zip(*np.unique(spine[spine > 0], return_counts=True))}

    cut = np.zeros(spine.shape[1:], bool)
    for j, r in enumerate([r for r in regs if r["kind"] == "cut"], 1):
        ids, cnt = np.unique(spine[:, r["region"]], return_counts=True)
        for i, c in zip(ids, cnt):
            if i:
                log.append(dict(mark=f"cut{j}", kind="cut", spine_id=int(i), voxels_under_outline=int(c),
                                frac_of_spine=round(c / vol0[int(i)], 3)))
        if not (ids > 0).any():
            log.append(dict(mark=f"cut{j}", kind="cut", spine_id=np.nan,
                            outcome="no spine voxel under this outline (nothing cut)"))
        cut |= r["region"]
    cutset = sorted({int(i) for i in np.unique(spine[:, cut]) if i})
    spine[:, cut] = 0
    near0 = ndi.binary_dilation(shaft, CUBE)
    d_sh0 = ndi.distance_transform_edt(~shaft).astype(np.float32)
    outcome = {}
    for i in cutset:
        m = spine == i
        if not m.any():
            outcome[i] = "deleted (fully inside the outline)"
            continue
        lab, n = ndi.label(m, structure=CUBE)
        keep = lab == (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
        spine[m & ~keep] = 0
        hgt = float(d_sh0[keep].max()) * px
        if keep.sum() * px ** 3 < a.min_obj_um3:
            why = f"deleted (remaining piece < {a.min_obj_um3} µm³)"
        elif not (keep & near0).any():
            why = "deleted (remaining piece no longer touches the shaft)"
        elif hgt < a.min_height_um:
            why = f"deleted (remaining piece only {hgt:.2f} µm above the shaft, < {a.min_height_um}: a sliver)"
        else:
            why = None
        if why:
            spine[keep] = 0
            outcome[i] = why
        else:
            outcome[i] = f"cut (kept {keep.sum() / vol0[i]:.0%} of the mask)"
    for row in log:
        if row.get("kind") == "cut" and not pd.isna(row.get("spine_id", np.nan)):
            row["outcome"] = outcome[int(row["spine_id"])]

    core = shaft & (C["rho"] < a.reclaim_outer)
    nid = max(ids0, default=0)
    added = []
    for j, r in enumerate([r for r in regs if r["kind"] == "add"], 1):
        col = np.broadcast_to(r["region"], spine.shape)
        cand = col & fg & (spine == 0) & ~core & (th >= floor)
        rec = dict(mark=f"add{j}", kind="add", spine_id=np.nan,
                   overlapping_existing_spine=bool((col & (spine > 0)).any()))
        lab, n = ndi.label(cand, structure=CUBE)
        if n == 0:
            rec["outcome"] = "not added: nothing above the spine floor inside the outline"
            log.append(rec)
            continue
        score = ndi.sum_labels(th, lab, index=np.arange(1, n + 1))
        comp = lab == (int(np.argmax(score)) + 1)
        sl = crop(comp)
        m = comp[sl]
        base = m & ndi.binary_dilation(shaft[sl] & ~m, CUBE)
        if base.any():
            t = trim_piece(m, base, th[sl], px, a)
        else:
            t = m & (th[sl] >= a.trim_rel * th[sl][m].max())
            lt, nt = ndi.label(t, structure=CUBE)
            if nt > 1:
                t = lt == (int(np.argmax(np.bincount(lt.ravel())[1:])) + 1)
        piece = np.zeros(spine.shape, bool)
        piece[sl] = t
        vol = piece.sum() * px ** 3
        if vol < min_add_um3:
            rec["outcome"] = f"not added: piece {vol:.4f} µm³ < {min_add_um3} µm³"
            log.append(rec)
            continue
        nid += 1
        from_shaft = (piece & shaft).sum() / piece.sum()
        spine[piece] = nid
        shaft &= ~piece
        det[piece] = 0
        added.append(nid)
        rec.update(spine_id=nid, outcome="added", volume_um3=round(vol, 4),
                   frac_from_shaft=round(float(from_shaft), 3), touches_shaft=bool(base.any()))
        log.append(rec)

    # head / neck and table rows for the spines that changed
    near = ndi.binary_dilation(shaft, CUBE)
    dt_fg = ndi.distance_transform_edt(fg)
    d_sh = ndi.distance_transform_edt(~shaft).astype(np.float32)
    head = np.where(spine > 0, M["head"], 0).astype(np.int32)
    neck = np.where(spine > 0, M["neck"], 0).astype(np.int32)
    nz = spine.shape[0]
    rows = []
    for i in [i for i in cutset if (spine == i).any()] + added:
        m = spine == i
        sl = crop(m)
        row, h, nk = spine_row(i, m[sl], sl, near, dt_fg, d_sh, C, px, zf, nz, a)
        head[sl][m[sl]] = 0
        neck[sl][m[sl]] = 0
        head[sl][h] = i
        neck[sl][nk] = i
        row["curation"] = "added" if i in added else "cut"
        rows.append(row)
    tab = M["table"]
    keep_old = tab[tab["spine_id"].isin([i for i in ids0 if i not in cutset])].copy()
    keep_old["curation"] = keep_old.get("curation", "automatic") if "curation" in keep_old else "automatic"
    new = pd.DataFrame(rows, columns=list(tab.columns) + (["curation"] if "curation" not in tab else []))
    M["table"] = pd.concat([keep_old, new], ignore_index=True).sort_values("spine_id", kind="stable")
    M.update(spine=spine, shaft=shaft, det=det, head=head, neck=neck)
    return dict(deleted=sum(o.startswith("deleted") for o in outcome.values()),
                cut=sum(o.startswith("cut") for o in outcome.values()), added=len(added),
                floor=floor, shaft_check_voxels=n_diff)


# ------------------------------------------------------------------ step 2: dendrite piece

def apply_dendrite_piece(M, dend, pp_text, log):
    from scipy.spatial import cKDTree
    P = M["P"]
    tree = cKDTree(P)
    lo, hi = 0, len(P)
    if dend.get("keep_from_point") is not None:
        lo = int(tree.query(np.asarray(dend["keep_from_point"], float))[1])
    if dend.get("keep_to_point") is not None:
        hi = int(tree.query(np.asarray(dend["keep_to_point"], float))[1]) + 1
    if lo == 0 and hi == len(P):
        return pp_text, None
    px = float(re.search(r"xy ([\d.]+) µm/px", pp_text).group(1))
    old_len = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) * px

    def foreign(coords):
        k = tree.query(coords, k=1)[1]
        return (k < lo) | (k >= hi)

    z = np.argwhere(M["shaft"])
    f = foreign(z)
    M["shaft"][tuple(z[f].T)] = False

    def gone(L):
        out = []
        for i in np.unique(L[L > 0]):
            if foreign(np.argwhere(L == i)).mean() > 0.5:
                out.append(int(i))
        return out

    g_sp = gone(M["spine"])
    for k in ("spine", "head", "neck"):
        M[k] = np.where(np.isin(M[k], g_sp), 0, M[k])
    g_d = gone(M["det"])
    M["det"] = np.where(np.isin(M["det"], g_d), 0, M["det"])
    Pk = P[lo:hi]
    M["P"] = Pk
    new_len = float(np.linalg.norm(np.diff(Pk, axis=0), axis=1).sum()) * px
    M["table"] = M["table"][~M["table"]["spine_id"].isin(g_sp)]
    m = re.search(r"dendrite axis: ([\d.]+) µm", pp_text)
    rep_old = float(m.group(1))
    rep_new = rep_old * new_len / old_len
    pp_text = pp_text.replace(m.group(0), f"dendrite axis: {rep_new:.2f} µm", 1)
    info = dict(axis_points=len(P), kept_from=lo, kept_to=hi, axis_um_before=round(rep_old, 2),
                axis_um_after=round(rep_new, 2), shaft_voxels_removed=int(f.sum()),
                spines_removed=" ".join(map(str, g_sp)), detached_heads_removed=len(g_d))
    log.append(dict(mark="dendrite", kind="dendrite piece left out",
                    outcome=f"axis points kept {lo}-{hi - 1} of {len(P)}; spines removed {g_sp}"))
    return pp_text, info


# ------------------------------------------------------------------ step 2b: points (missed spines)

def apply_points(M, pts, a, px, zf, protect, radius_um, snap_um, min_add_um3, log):
    """pts: list of (y, x, source). 
    protect = the final shaft: a point never takes one of its voxels."""
    import pandas as pd
    from scipy import ndimage as ndi
    from curation_rules import crop, spine_row
    from segment_spines import CUBE, shaft_and_coords, trim_piece

    spine, shaft, fg, det, th, P = M["spine"], M["shaft"], M["fg"], M["det"], M["th"], M["P"]
    _, C, _, _, _ = shaft_and_coords(fg, P, px, a)
    floor = a.local_rel * float(np.median(th[shaft])) if a.local_rel > 0 else 0.0
    protect = protect & (spine == 0)
    h, w = spine.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w]
    allowed = fg & (spine == 0) & ~protect & (th >= floor)
    mip_ok = np.where(allowed, th, 0).max(0)
    nid = int(spine.max())
    added = []
    for j, (py, pxx, src) in enumerate(pts, 1):
        rec = dict(mark=f"point{j}", kind="point", spine_id=np.nan, y=py, x=pxx, source=src)
        snap = (xx - pxx) ** 2 + (yy - py) ** 2 <= (snap_um / px) ** 2
        if not snap.any() or mip_ok[snap].max() <= 0:
            rec["outcome"] = "not added: no signal above the spine floor near the point"
            log.append(rec)
            continue
        k = np.argmax(np.where(snap, mip_ok, -1))
        cy, cx = np.unravel_index(k, mip_ok.shape)
        region = (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius_um / px) ** 2
        rec.update(y_used=int(cy), x_used=int(cx), overlapping_existing_spine=bool((spine[:, region] > 0).any()))
        cand = np.broadcast_to(region, spine.shape) & fg & (spine == 0) & ~protect & (th >= floor)
        lab, n = ndi.label(cand, structure=CUBE)
        if n == 0:
            rec["outcome"] = "not added: nothing above the spine floor inside the round outline"
            log.append(rec)
            continue
        score = ndi.sum_labels(th, lab, index=np.arange(1, n + 1))
        comp = lab == (int(np.argmax(score)) + 1)
        sl = crop(comp)
        m = comp[sl]
        base = m & ndi.binary_dilation(protect[sl] & ~m, CUBE)
        if base.any():
            t = trim_piece(m, base, th[sl], px, a)
        else:
            t = m & (th[sl] >= a.trim_rel * th[sl][m].max())
            lt, nt = ndi.label(t, structure=CUBE)
            if nt > 1:
                t = lt == (int(np.argmax(np.bincount(lt.ravel())[1:])) + 1)
        piece = np.zeros(spine.shape, bool)
        piece[sl] = t
        vol = piece.sum() * px ** 3
        if vol < min_add_um3:
            rec["outcome"] = f"not added: piece {vol:.4f} µm³ < {min_add_um3} µm³"
            log.append(rec)
            continue
        nid += 1
        rec.update(spine_id=nid, outcome="added", volume_um3=round(vol, 4),
                   frac_from_shaft=round(float((piece & shaft).sum() / piece.sum()), 3),
                   frac_from_detached_head=round(float((piece & (det > 0)).sum() / piece.sum()), 3),
                   touches_final_shaft=bool(base.any()))
        spine[piece] = nid
        shaft &= ~piece
        det[piece] = 0
        allowed &= ~piece
        mip_ok = np.where(allowed, th, 0).max(0)
        added.append(nid)
        log.append(rec)
    if added:
        near = ndi.binary_dilation(shaft, CUBE)
        dt_fg = ndi.distance_transform_edt(fg)
        d_sh = ndi.distance_transform_edt(~shaft).astype(np.float32)
        head = np.where(spine > 0, M["head"], 0).astype(np.int32)
        neck = np.where(spine > 0, M["neck"], 0).astype(np.int32)
        nz = spine.shape[0]
        rows = []
        for i in added:
            m = spine == i
            sl = crop(m)
            row, hh, nk = spine_row(i, m[sl], sl, near, dt_fg, d_sh, C, px, zf, nz, a)
            head[sl][m[sl]] = 0
            neck[sl][m[sl]] = 0
            head[sl][hh] = i
            neck[sl][nk] = i
            row["curation"] = "added (point)"
            rows.append(row)
        tab = M["table"]
        cols = list(tab.columns) + (["curation"] if "curation" not in tab else [])
        M["table"] = pd.concat([tab, pd.DataFrame(rows, columns=cols)], ignore_index=True).sort_values("spine_id", kind="stable")
        M.update(head=head, neck=neck)
    M.update(spine=spine, shaft=shaft, det=det)
    return dict(points=len(pts), added=len(added), floor=floor)


# ------------------------------------------------------------------ step 3: narrow shaft

def narrow_band(fg, P, px, a, img, rel):
    """The shaft band with its edge at rel x the measured image's peak on the dendrite axis (per axis
    point and side, smoothed like the automatic shaft, no margin). Returns (band, widths)."""
    import argparse as _ap
    import segment_spines as S3
    from curation_rules import level_dist
    a0 = _ap.Namespace(**vars(a))
    a0.shaft_margin_px = 0.0
    keep_fn = S3.edge_dist

    def half_max(f, PP, D, p):
        x = level_dist(img, PP, D, p, rel)
        return np.where(np.isnan(x), x, np.maximum(x, 1.0))

    S3.edge_dist = half_max
    try:
        band, _, _, _, w_new = S3.shaft_and_coords(fg, P, px, a0)
    finally:
        S3.edge_dist = keep_fn
    return band, w_new

def apply_narrow(M, mode, rel, img, regs, a, px, zf, log):
    """Narrow the shaft (see module docstring); base_empty stops after the new shaft."""
    import pandas as pd
    from scipy import ndimage as ndi
    from skimage import segmentation
    import segment_spines as S3
    from curation_rules import crop, spine_row

    spine, shaft, fg, th, P = M["spine"], M["shaft"], M["fg"], M["th"], M["P"]
    _, C, _, _, w_old = S3.shaft_and_coords(fg, P, px, a)
    band, w_new = narrow_band(fg, P, px, a, img, rel)
    new_shaft = shaft & band
    overlap = int((new_shaft & (spine > 0)).sum())   # voxels in both masks stay spine
    new_shaft &= spine == 0
    freed = shaft & ~new_shaft & (spine == 0)
    info = dict(shaft_um3_before=round(shaft.sum() * px ** 3, 2), shaft_um3_after=round(new_shaft.sum() * px ** 3, 2),
                width_inplane_um_after=round(w_new["width_inplane_um"], 3), width_z_um_after=round(w_new["width_z_um"], 3),
                freed_um3=round(freed.sum() * px ** 3, 2), overlap_vox_kept_as_spine=overlap)
    grown = {}
    if mode == "base_to_spine":
        cut = np.zeros(spine.shape[1:], bool)
        for r in regs:
            if r["kind"] == "cut":
                cut |= r["region"]
        near_old = ndi.binary_dilation(shaft, S3.CUBE)
        pad = max(1, int(round(BASE_PAD_UM / px)))
        ids = [int(i) for i in np.unique(spine) if i]
        owner = np.zeros(spine.shape, np.int32)
        for i in ids:
            b = (spine == i) & near_old
            if not b.any():
                continue
            ax = C["ax"][b]
            ax = ax[ax >= 0]
            if not ax.size:
                continue
            col = freed & (C["ax"] >= ax.min() - pad) & (C["ax"] <= ax.max() + pad)
            col[:, cut] = False
            clash = col & (owner != 0)
            owner[col & (owner == 0)] = i
            owner[clash] = -1
        elig = owner != 0
        ws = segmentation.watershed(-th, markers=spine, mask=(spine > 0) | elig, connectivity=3)
        ws[elig & (owner > 0) & (ws != owner) & (ws > 0)] = 0
        new_spine = spine.copy()
        near_new = ndi.binary_dilation(new_shaft, S3.CUBE)
        for i in ids:
            gain = (ws == i) & elig
            if not gain.any():
                continue
            m_all = (spine == i) | gain
            sl = crop(m_all)
            m = m_all[sl]
            base = m & near_new[sl]
            if not base.any():
                continue
            t = S3.trim_piece(m, base, th[sl], px, a)
            add = t & gain[sl]
            lab, _ = ndi.label((spine[sl] == i) | add, structure=S3.CUBE)
            add &= np.isin(lab, np.unique(lab[spine[sl] == i]))
            if add.any():
                new_spine[sl][add] = i
                grown[i] = int(add.sum())
        near = ndi.binary_dilation(new_shaft, S3.CUBE)
        dt_fg = ndi.distance_transform_edt(fg)
        d_sh = ndi.distance_transform_edt(~new_shaft).astype(np.float32)
        head = np.where(new_spine > 0, M["head"], 0).astype(np.int32)
        neck = np.where(new_spine > 0, M["neck"], 0).astype(np.int32)
        old = M["table"]
        nz = spine.shape[0]
        rows = []
        for i in grown:
            m = new_spine == i
            sl = crop(m)
            try:
                row, h, nk = spine_row(i, m[sl], sl, near, dt_fg, d_sh, C, px, zf, nz, a)
            except (OverflowError, ValueError):
                row = old[old["spine_id"] == i].iloc[0].to_dict()
                row["volume_um3"] = round(m.sum() * px ** 3, 4)
                row["remeasured"] = False
                rows.append(row)
                continue
            row["remeasured"] = True
            head[sl][m[sl]] = 0
            neck[sl][m[sl]] = 0
            head[sl][h] = i
            neck[sl][nk] = i
            row["curation"] = old.loc[old["spine_id"] == i, "curation"].iloc[0] if "curation" in old else ""
            rows.append(row)
        keep_old = old[~old["spine_id"].isin(list(grown))].copy()
        new = pd.DataFrame(rows, columns=list(old.columns) + ["remeasured"])
        tab = pd.concat([keep_old, new], ignore_index=True).sort_values("spine_id", kind="stable")
        tab["grown_from_shaft_um3"] = tab["spine_id"].map(lambda i: round(grown.get(int(i), 0) * px ** 3, 4))
        M.update(spine=new_spine, head=head, neck=neck, table=tab)
    M["shaft"] = new_shaft
    info.update(spines_grown=len(grown), freed_to_spines_um3=round(sum(grown.values()) * px ** 3, 3))
    log.append(dict(mark="shaft", kind=f"narrow shaft ({mode})",
                    outcome=f"shaft {info['shaft_um3_before']} -> {info['shaft_um3_after']} µm³; "
                            f"{len(grown)} spines grew"))
    return info


# ------------------------------------------------------------------ apply everything

def apply(seg, stem, src, measure_channel, cfg, log_fn=print):
    """Apply the saved instructions + settings to one stack (after its automatic segmentation).
    Returns a short status string, or None if there was nothing to do."""
    import pandas as pd
    from curation_rules import read_params
    from segment_spines import save_stack

    d = load(seg) or empty()
    s = settings(cfg)
    if not has_edits(d) and s["narrow_shaft"] == "off":
        return None
    t0 = time.time()
    iso = os.path.join(seg, "isotropic")
    restore_or_backup(seg, stem)
    pp = os.path.join(seg, "PROCESSING_PARAMETERS.txt")
    a = read_params(pp)
    pp_text = open(pp, encoding="utf-8").read()
    L = lambda k: _imread(os.path.join(iso, f"{stem}_{k}_iso.tif"))  # noqa: E731
    lab_path = os.path.join(iso, f"{stem}_spine_labels_iso.tif")
    px = _px_of(lab_path)
    th_path = [p for p in glob.glob(os.path.join(iso, f"{stem}_*_bgsub_iso.tif"))]
    M = dict(spine=L("spine_labels").astype(np.int32), shaft=L("shaft_mask") > 0,
             fg=L("foreground_mask") > 0, det=L("detached_head_candidates").astype(np.int32),
             head=L("head_labels").astype(np.int32), neck=L("neck_labels").astype(np.int32),
             th=_imread(th_path[0]).astype(np.float32),
             P=np.loadtxt(os.path.join(iso, f"{stem}_dendrite_axis_iso.csv"), delimiter=",", skiprows=1),
             table=pd.read_csv(os.path.join(seg, f"{stem}_spines_3d.csv")))
    nz = M["spine"].shape[0]
    mn = re.search(r"native stack \((\d+),", pp_text)
    n_nat = int(mn.group(1)) if mn else None
    raw = glob.glob(os.path.join(seg, f"{stem}_*_raw.tif"))
    if raw:
        n_nat = _imread(raw[0]).shape[0]
    zf = (nz - 1) / (n_nat - 1) if n_nat and n_nat > 1 else 1.0
    shp = M["spine"].shape[1:]
    regs = []
    for o in d.get("outlines", []):
        r = rle_decode(o["rle"], shp)
        if r.any():
            regs.append(dict(kind=o["kind"], region=r))
    log = []
    summ = dict(spines_automatic=len(np.unique(M["spine"])) - 1)
    if regs:
        summ.update(apply_outlines(M, regs, a, px, zf, s["min_add_um3"], log))
    frag = None
    if any((d.get("dendrite") or {}).values()):
        pp_text, frag = apply_dendrite_piece(M, d["dendrite"], pp_text, log)
    narrow = None
    img = None
    if s["narrow_shaft"] != "off":
        img_p = os.path.join(iso, f"{stem}_EGFP_measure_iso.tif")
        img = measure_image(src, measure_channel, M["fg"], float((cfg.get("psd") or {}).get("bg_gap_um", 1.0)))
        save_stack(img_p, img, px, px)
    pts = [(float(p["yx"][0]), float(p["yx"][1]), p.get("source", "")) for p in d.get("points", [])]
    pinfo = None
    if pts:
        protect = (M["shaft"] & narrow_band(M["fg"], M["P"], px, a, img, s["shaft_rel"])[0]) if img is not None \
            else M["shaft"].copy()
        pinfo = apply_points(M, pts, a, px, zf, protect, s["point_radius_um"], s["point_snap_um"],
                             s["min_add_um3"], log)
    if s["narrow_shaft"] != "off":
        narrow = apply_narrow(M, s["narrow_shaft"], s["shaft_rel"], img, regs, a, px, zf, log)
    present = set(int(i) for i in np.unique(M["spine"]) if i)
    tab = M["table"]
    assert set(tab["spine_id"].astype(int)) == present, f"{stem}: spine table and mask disagree"
    tab.to_csv(os.path.join(seg, f"{stem}_spines_3d.csv"), index=False, lineterminator="\n")
    np.savetxt(os.path.join(iso, f"{stem}_dendrite_axis_iso.csv"), M["P"], delimiter=",",
               header="z,y,x", comments="", fmt="%.3f")
    out = dict(spine_labels=M["spine"].astype(np.uint16), head_labels=M["head"].astype(np.uint16),
               neck_labels=M["neck"].astype(np.uint16), detached_head_candidates=M["det"].astype(np.uint16),
               shaft_mask=M["shaft"].astype(np.uint8) * 255)
    mz = re.search(r"z step ([\d.]+) µm", pp_text)
    dz = float(mz.group(1)) if mz else px
    idx = np.round(np.arange(n_nat) * zf).astype(int) if n_nat else None
    for nm, v in out.items():
        save_stack(os.path.join(iso, f"{stem}_{nm}_iso.tif"), v, px, px)
        if idx is not None and nm != "detached_head_candidates":
            save_stack(os.path.join(seg, f"{stem}_{nm}.tif"), v[idx], px, dz)
    summ["spines_final"] = len(present)
    lg = pd.DataFrame(log)
    lg.insert(0, "stack", stem)
    lg.to_csv(os.path.join(seg, f"{stem}_hand_curation.csv"), index=False, lineterminator="\n")
    txt = (pp_text.rstrip() + f"\n\nHand curation applied {time.strftime('%Y-%m-%d %H:%M')} "
           f"(SpinePSD curation.py, from {OUTLINES}; automatic result kept in isotropic/{AUTO}/)\n"
           f"  outlines: {sum(o['kind'] == 'cut' for o in d.get('outlines', []))} cut, "
           f"{sum(o['kind'] == 'add' for o in d.get('outlines', []))} add; "
           + ", ".join(f"{k} = {v}" for k, v in summ.items()) + "\n"
           + (f"  dendrite piece left out: {frag}\n" if frag else "")
           + (f"  points (missed spines, round outline {s['point_radius_um']} µm within {s['point_snap_um']} µm, "
              f"never a voxel of the final shaft): {pinfo}\n" if pinfo else "")
           + (f"  narrow shaft ({s['narrow_shaft']}, edge at {s['shaft_rel']} of the axis peak): {narrow}\n"
              if narrow else ""))
    open(pp, "w", encoding="utf-8").write(txt)
    msg = (f"curation applied: {summ['spines_automatic']} -> {summ['spines_final']} spines"
           + (f", {summ.get('deleted', 0)} deleted, {summ.get('cut', 0)} cut, {summ.get('added', 0)} added" if regs else "")
           + (", dendrite piece left out" if frag else "")
           + (f", {pinfo['added']} of {pinfo['points']} points added" if pinfo else "")
           + (f", shaft narrowed ({s['narrow_shaft']})" if narrow else "") + f" ({time.time() - t0:.0f} s)")
    log_fn("    " + msg)
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seg")
    ap.add_argument("src")
    ap.add_argument("--channel", type=int, required=True)
    ap.add_argument("--narrow", default="off", choices=NARROW_MODES)
    a = ap.parse_args()
    stem = os.path.basename(os.path.normpath(a.seg))
    print(apply(a.seg, stem, a.src, a.channel, dict(curation=dict(narrow_shaft=a.narrow))))


if __name__ == "__main__":
    main()
