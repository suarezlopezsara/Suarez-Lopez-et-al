#!/usr/bin/env python3
"""Segment dendritic spines in 3D, and split each spine into HEAD and NECK, from a z-stack.

Built from an earlier 2D version of the same rules; what changes is that a spine head lying
above or below the shaft is no longer hidden inside it, and a neurite crossing at
a different depth no longer touches the dendrite.

Pipeline (all lengths in µm, converted with the stack's own voxel size)
  1. Read one channel (EGFP). Per native plane: Gaussian smooth + grey-opening
     background subtraction (as in 2D). Then resample z (linear) to ISOTROPIC voxels
     (xy pixel size), so distances, skeletons and widths are the same in every
     direction. Labels are written back on the native planes as well.
  2. Foreground = 3D hysteresis threshold (Otsu seeds, noise / --low-rel floor),
     26-connected.
  3. Dendrite axis: on the z-max projection, an opening of radius --axis-open-um
     removes thin neurites; in the brightest remaining object the dendrite is the
     longest walk through the skeleton that continues straightest at every junction
     (--axis-mode straightest; 'branch' = the old longest single branch). Its depth per point = peak of the z-profile there.
     The 3D path is Gaussian-smoothed (--centreline-sigma-um).
  4. Shaft = an elliptical cross-section around the axis with FOUR radii (left /
     right in the image plane, up / down in z). Each radius = where the foreground
     ends along that ray, taken as a low percentile (--shaft-pct) over a window of
     --radius-window-um along the dendrite and capped at --shaft-cap x its median.
  5. Spines = foreground outside the shaft, within --shell-um of the axis:
       core = voxels rising >= --core-height-um above the shaft surface; each core
       is grown back down only through voxels within --footprint-px of it (drops the
       blur rim that wraps the whole shaft). Pieces touching the shaft are spines if
       they rise >= --min-height-um, do not reach the shell (that is a neurite passing
       through) and are not longer along the dendrite than --max-along-um (a fibre
       running alongside). Touching spines are split by 3D watershed (--split-h).
  6. Head / neck: identical rule to the 2D script, with 3D geodesic distance from
     the base and width = 2 x largest distance-to-background (in the whole
     foreground) per geodesic band.

Axial resolution caveat: the z extent of every object is blurred by the axial PSF
(~3-4x the lateral one). Widths are dominated by the lateral (in-plane) extent
because they are inscribed-sphere diameters, but a neck that runs along z is not
resolvable. Every spine row records its direction (in-plane / up / down).

Usage
  python segment_spines.py stack.czi --channel 2
"""
import argparse
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import filters, graph, measure, morphology, segmentation
from skimage.morphology import disk, skeletonize
import skan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CUBE = np.ones((3, 3, 3), bool)


# 2D skeleton pruning (from the earlier 2D version of this analysis), used for the dendrite axis
def prune_skeleton(skel, prune_px, border_px):
    h, w = skel.shape
    skel = skel.copy()
    for _ in range(100):
        if skel.sum() < 2:
            break
        S = skan.Skeleton(skel)
        deg = S.degrees
        removed = False
        for i in range(S.n_paths):
            path = S.path(i)
            ends = [path[0], path[-1]]
            n_tip = sum(deg[e] == 1 for e in ends)
            if n_tip == 0:
                continue                      # junction-junction or cycle: keep
            length = S.path_lengths()[i]
            if length >= prune_px:
                continue
            tips = [S.coordinates[e] for e in ends if deg[e] == 1]
            at_border = any(t[0] < border_px or t[1] < border_px or
                            t[0] >= h - border_px or t[1] >= w - border_px
                            for t in tips)
            if at_border and n_tip == 1:
                continue                      # dendrite leaving the field
            coords = S.coordinates[[p for p in path if deg[p] <= 2]].astype(int)
            skel[coords[:, 0], coords[:, 1]] = False
            removed = True
        skel = skeletonize(skel)
        if not removed:
            break
    return skel


# ----------------------------------------------------------------------------- io


def read_stack(path, channel):
    if not path.lower().endswith(".czi"):          # TIFF / LIF / ND2 (stack_io.py)
        from stack_io import read_channel
        return read_channel(path, channel)
    from aicspylibczi import CziFile
    c = CziFile(path)
    arr, _ = c.read_image(C=channel)
    arr = np.squeeze(arr).astype(np.float32)
    md = c.meta
    sc = {d.get("Id"): float(d.find("Value").text) * 1e6
          for d in md.iter("Distance") if d.get("Id") in ("X", "Y", "Z")}
    names = [ch.get("Name") for ch in md.findall(".//Dimensions/Channels/Channel")]
    name = names[channel] if channel < len(names) else f"C{channel}"
    return arr, sc["X"], sc["Z"], name


def save_stack(path, arr, px, dz):
    tifffile.imwrite(path, arr, imagej=True,
                     resolution=(1.0 / px, 1.0 / px),
                     metadata={"unit": "um", "spacing": dz, "axes": "ZYX"})


# ---------------------------------------------------------------- foreground


def preprocess(raw, px, dz, a):
    r = max(1, int(round(a.bg_radius_um / px)))
    th = np.empty_like(raw)
    sm = np.empty_like(raw)
    for k, p in enumerate(raw):
        s = ndi.gaussian_filter(p, a.sigma_px)
        bg = ndi.gaussian_filter(ndi.grey_opening(s, footprint=disk(r)), r / 2.0)
        sm[k] = s
        th[k] = np.clip(s - bg, 0, None)
    n_iso, zf = iso_planes(raw.shape[0], px, dz)
    return to_iso(th, n_iso), to_iso(sm, n_iso), zf


def iso_planes(n, px, dz):
    """Number of isotropic planes spanning the same depth, and native->iso index factor."""
    n_iso = int(round((n - 1) * dz / px)) + 1
    return n_iso, (n_iso - 1) / (n - 1)


def to_iso(v, n_iso):
    """Linear z resampling with first and last planes kept (iso k <-> native k / zf).
    The zoom FACTOR must be n_iso / n: ndi.zoom sizes its output as round(n * factor),
    so passing zf itself gave 50 planes instead of 47 and squeezed z by 7%."""
    out = ndi.zoom(v, (n_iso / v.shape[0], 1, 1), order=1)
    assert out.shape[0] == n_iso, (out.shape, n_iso)
    return out


def foreground(th, px, a):
    med = float(np.median(th))
    mad = float(np.median(np.abs(th - med))) * 1.4826
    high = float(filters.threshold_otsu(th)) * a.high_scale
    noise_low = med + a.k_low * mad
    low = max(noise_low, a.low_rel * high)
    lab, _ = ndi.label(th > low, structure=CUBE)
    seeds = np.unique(lab[th > high])
    fg = np.isin(lab, seeds[seeds > 0])
    fg = morphology.remove_small_objects(fg, max_size=max(1, int(a.min_obj_um3 / px ** 3)),
                                         connectivity=3)
    return fg, dict(noise_median=med, noise_mad=mad, noise_low=noise_low, low=low, high=high)


# ---------------------------------------------------------------------- axis


def straightest_path(S, px, a):
    """Longest walk through the skeleton that, at every junction, continues on the
    branch with the smallest change of direction (and stops if every turn exceeds
    --axis-max-turn). A single skan branch ends at the first junction, so where other
    neurites cross the dendrite the longest BRANCH can be a short piece at the
    crossing; this follows the dendrite through the crossing instead."""
    n = S.n_paths
    ends = [(int(S.path(i)[0]), int(S.path(i)[-1])) for i in range(n)]
    co = [S.path_coordinates(i).astype(float) for i in range(n)]
    at = {}
    for i, (u, v) in enumerate(ends):
        at.setdefault(u, []).append(i)
        at.setdefault(v, []).append(i)
    k = max(2, int(round(a.axis_dir_um / px)))

    def oriented(i, start):
        return co[i] if ends[i][0] == start else co[i][::-1]

    def direction(c, head):
        c = c[:k + 1] if head else c[-(k + 1):]
        d = (c[-1] - c[0]) if len(c) > 1 else np.zeros(2)
        return d / (np.linalg.norm(d) + 1e-12)

    best, best_len = None, -1.0
    starts = [(i, u) for i, (u, v) in enumerate(ends) for u in (u, v) if len(at[u]) == 1]
    if not starts:
        starts = [(int(np.argmax(S.path_lengths())), ends[int(np.argmax(S.path_lengths()))][0])]
    for i0, u0 in starts:
        used = {i0}
        cur = oriented(i0, u0)
        node = ends[i0][1] if ends[i0][0] == u0 else ends[i0][0]
        pts = [cur]
        while True:
            cand = [j for j in at.get(node, []) if j not in used]
            if not cand:
                break
            din = direction(np.vstack(pts)[-(k + 1):], head=False)
            ang = [math.degrees(math.acos(np.clip(din @ direction(oriented(j, node), True), -1, 1)))
                   for j in cand]
            j = cand[int(np.argmin(ang))]
            if min(ang) > a.axis_max_turn:
                break
            used.add(j)
            c = oriented(j, node)
            pts.append(c[1:])
            node = ends[j][1] if ends[j][0] == node else ends[j][0]
        P = np.vstack(pts)
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        if L > best_len:
            best, best_len = P, L
    return best


def drawn_axis(mip, csv_path, px, a):
    """The dendrite the user drew (y,x pixel points, any spacing) -> a 1-px-spaced path,
    each point moved along the local normal onto the brightest ridge within
    --axis-snap-um, so a line drawn slightly off the dendrite still lies on its centre."""
    pts = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)[:, :2]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, seg > 0]
    pts = pts[keep]
    if len(pts) < 2:
        sys.exit(f"drawn dendrite in {csv_path} needs at least 2 distinct points")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    q = np.arange(0, s[-1] + 1e-9, 1.0)
    path = np.c_[np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]
    path[:, 0] = path[:, 0].clip(0, mip.shape[0] - 1)
    path[:, 1] = path[:, 1].clip(0, mip.shape[1] - 1)
    snap = a.axis_snap_um / px
    if snap > 0 and len(path) > 3:
        tng = np.gradient(ndi.gaussian_filter1d(path, max(1.0, 0.5 / px), axis=0, mode="nearest"), axis=0)
        tng /= np.linalg.norm(tng, axis=1, keepdims=True) + 1e-12
        nrm = np.c_[-tng[:, 1], tng[:, 0]]
        offs = np.arange(-snap, snap + 0.5, 0.5)
        smp = path[:, None, :] + offs[None, :, None] * nrm[:, None, :]
        v = ndi.map_coordinates(mip, smp.reshape(-1, 2).T, order=1, mode="nearest").reshape(len(path), len(offs))
        o = offs[np.argmax(v, axis=1)]
        o = ndi.gaussian_filter1d(ndi.median_filter(o, size=max(3, int(round(1.0 / px))) | 1, mode="nearest"),
                                  max(1.0, 0.5 / px), mode="nearest")
        path = path + o[:, None] * nrm
        path[:, 0] = path[:, 0].clip(0, mip.shape[0] - 1)
        path[:, 1] = path[:, 1].clip(0, mip.shape[1] - 1)
        how = f"drawn by hand ({len(pts)} points, {s[-1] * px:.1f} µm), snapped to the ridge within " \
              f"{a.axis_snap_um} µm (median shift {np.median(np.abs(o)) * px:.2f} µm)"
    else:
        how = f"drawn by hand ({len(pts)} points, {s[-1] * px:.1f} µm), not snapped"
    return path, how


def dendrite_axis(th, px, a):
    """3D centreline (k, y, x) of the main dendrite, in iso voxel units."""
    mip = ndi.gaussian_filter(th.max(0), 2)
    if getattr(a, "axis_path", None):
        path, how = drawn_axis(mip, a.axis_path, px, a)
        a.axis_open_used_um, a.axis_tried, a.axis_mode = "n/a", how, "drawn"
        return _axis_depth(th, path, px, a), None
    m0 = mip > filters.threshold_otsu(mip)

    def attempt(open_um):
        m = morphology.opening(m0, disk(int(round(open_um / px)))) if open_um > 0 else m0
        lab = measure.label(m)
        if lab.max() == 0:
            return None
        best = max(range(1, lab.max() + 1), key=lambda i: mip[lab == i].sum())
        obj = lab == best
        sk = prune_skeleton(skeletonize(obj), int(a.prune_um / px), 0)
        if sk.sum() < 3:
            return None
        S = skan.Skeleton(sk)
        if a.axis_mode == "branch":
            # old behaviour: the longest single skeleton branch (junction to junction)
            path = S.path_coordinates(int(np.argmax(S.path_lengths()))).astype(float)
        else:
            path = straightest_path(S, px, a)
        return path, obj, float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) * px

    # a thin dendrite can break apart under the opening: try smaller openings too and
    # keep the longest axis; the largest opening wins if it is within 10% of that
    tried = []
    for r in [a.axis_open_um] + [x for x in (0.25, 0.15, 0.1, 0.0) if x < a.axis_open_um]:
        res = attempt(r)
        if res is not None:
            tried.append((res[2], r, res))
    if not tried:
        sys.exit("no dendrite found on the projection")
    Lmax = max(t[0] for t in tried)
    L, r, (path, obj, _) = next(t for t in tried if t[0] >= 0.9 * Lmax)
    a.axis_open_used_um = r
    a.axis_tried = ", ".join(f"{t[1]} µm -> {t[0]:.1f} µm" for t in tried)
    return _axis_depth(th, path, px, a), obj


def _axis_depth(th, path, px, a):
    if a.centreline_sigma_um > 0 and len(path) > 3:
        path = ndi.gaussian_filter1d(path, a.centreline_sigma_um / px, axis=0, mode="nearest")
    # depth per point: peak of the z profile averaged over a small disk
    rr = max(1, int(round(0.25 / px)))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    dsk = (yy ** 2 + xx ** 2) <= rr ** 2
    zs = []
    for y, x in np.round(path).astype(int):
        y0, y1, x0, x1 = max(0, y - rr), y + rr + 1, max(0, x - rr), x + rr + 1
        blk = th[:, y0:y1, x0:x1]
        msk = dsk[(y0 - y + rr):(y0 - y + rr) + blk.shape[1], (x0 - x + rr):(x0 - x + rr) + blk.shape[2]]
        prof = ndi.gaussian_filter1d(blk[:, msk].mean(1), 2)
        zs.append(float(np.argmax(prof)))
    zs = ndi.gaussian_filter1d(np.array(zs), a.centreline_sigma_um / px, mode="nearest")
    P = np.c_[zs, path]                      # (k, y, x)
    return P


def frame(P):
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    ez = np.array([1.0, 0, 0])
    n = np.cross(t, ez)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    u = np.cross(n, t)
    u *= np.sign(u[:, :1] + 1e-12)           # u points to +z
    return t, n, u


# --------------------------------------------------------------------- shaft


def edge_dist(fg, P, D, px, maxd_um=3.0, enter_um=0.5):
    steps = np.arange(0, maxd_um / px, 0.5)
    enter = enter_um / px
    pts = P[:, None, :] + steps[None, :, None] * D[:, None, :]
    v = ndi.map_coordinates(fg.astype(np.uint8), pts.reshape(-1, 3).T, order=0,
                            mode="constant", cval=0).reshape(len(P), len(steps)).astype(bool)
    out = np.full(len(P), np.nan)
    for i in range(len(P)):
        ins = np.flatnonzero(v[i])
        if not len(ins) or steps[ins[0]] > enter:
            continue
        after = np.flatnonzero(~v[i, ins[0]:])
        out[i] = steps[ins[0] + after[0]] if len(after) else steps[-1]
    return out


def envelope(d, win, a):
    med = np.nanmedian(d) if np.isfinite(d).any() else 1.0
    d = np.where(np.isfinite(d), d, med)
    env = ndi.percentile_filter(d, a.shaft_pct, size=win, mode="nearest")
    if a.shaft_cap > 0:
        env = np.minimum(env, a.shaft_cap * np.median(env))
    return env


def shaft_and_coords(fg, P, px, a):
    t, n, u = frame(P)
    win = max(3, int(round(2 * a.radius_window_um / px)))
    R = {k: envelope(edge_dist(fg, P, s * D, px), win, a)
         for k, (s, D) in dict(np_=(1, n), nm=(-1, n), up=(1, u), dn=(-1, u)).items()}
    m = a.shaft_margin_px
    reach = a.shell_um / px
    tree = cKDTree(P)
    # every voxel within the shell (foreground or not) gets axis coordinates
    lo = np.floor(P.min(0) - reach).astype(int).clip(0)
    hi = np.minimum(np.ceil(P.max(0) + reach).astype(int) + 1, fg.shape)
    sub = tuple(slice(l, h) for l, h in zip(lo, hi))
    grid = np.argwhere(np.ones(fg[sub].shape, bool)) + lo
    dist, k = tree.query(grid, distance_upper_bound=reach)
    ok = np.isfinite(dist)
    grid, dist, k = grid[ok], dist[ok], k[ok]
    v = grid - P[k]
    s_ = (v * n[k]).sum(1)
    w_ = (v * u[k]).sum(1)
    tt = (v * t[k]).sum(1)
    tlim = np.ones(len(P))
    tlim[[0, -1]] = np.mean([R["np_"][[0, -1]], R["nm"][[0, -1]]])
    beyond_end = np.abs(tt) > tlim[k] + m
    rn = np.where(s_ >= 0, R["np_"][k], R["nm"][k]) + m
    ru = np.where(w_ >= 0, R["up"][k], R["dn"][k]) + m
    inside = ((s_ / rn) ** 2 + (w_ / ru) ** 2 <= 1) & ~beyond_end
    shaft = np.zeros(fg.shape, bool)
    gi = tuple(grid[inside].T)
    shaft[gi] = True
    shaft &= fg
    shaft = morphology.remove_small_holes(shaft, max_size=200)
    # coordinate volumes (only defined inside the shell, beyond the ends excluded)
    C = dict(ax=np.full(fg.shape, -1, np.int32), s=np.zeros(fg.shape, np.float32),
             w=np.zeros(fg.shape, np.float32), d=np.full(fg.shape, np.inf, np.float32),
             rho=np.full(fg.shape, np.inf, np.float32))
    keep = ~beyond_end
    gk = tuple(grid[keep].T)
    C["ax"][gk] = k[keep]
    C["s"][gk] = s_[keep]
    C["w"][gk] = w_[keep]
    C["d"][gk] = dist[keep]
    C["rho"][gk] = np.sqrt((s_[keep] / rn[keep]) ** 2 + (w_[keep] / ru[keep]) ** 2)
    widths = dict(width_inplane_um=float(np.median(R["np_"] + R["nm"])) * px,
                  width_z_um=float(np.median(R["up"] + R["dn"])) * px)
    return shaft, C, (t, n, u), R, widths


# -------------------------------------------------------------------- spines


def reclaim_heads(shaft, th, C, px, a):
    """Give back to the spines the bright blobs the smooth shaft band ran through.
    Bright = >= --shaft-reclaim-rel x the median shaft signal within +-1 um along the
    axis. Only the outer part of the band (normalised radius >= --reclaim-outer) can be
    taken and the blob must touch the outside of the shaft, so a bead on the axis stays."""
    sel = shaft & (C["ax"] >= 0)
    n = int(C["ax"].max()) + 1
    idx = C["ax"][sel]
    order = np.argsort(idx)
    vals = th[sel][order]
    cuts = np.searchsorted(idx[order], np.arange(n + 1))
    med = np.array([np.median(vals[cuts[i]:cuts[i + 1]]) if cuts[i + 1] > cuts[i] else np.nan
                    for i in range(n)])
    med = np.interp(np.arange(n), np.nonzero(np.isfinite(med))[0], med[np.isfinite(med)])
    win = 2 * int(round(1.0 / px)) + 1
    med = ndi.median_filter(med, size=win, mode="nearest")
    B = np.zeros(shaft.shape, bool)
    B[sel] = th[sel] >= a.shaft_reclaim_rel * med[C["ax"][sel]]
    B &= C["rho"] >= a.reclaim_outer
    lab, nb = ndi.label(B, structure=CUBE)
    if nb == 0:
        return shaft, np.zeros(shaft.shape, bool)
    edge = ndi.binary_dilation(~shaft, CUBE)
    ids = np.unique(lab[edge & B])
    took = np.isin(lab, ids[ids > 0])
    return shaft & ~took, took


def trim_piece(m, base, I, px, a):
    """Tighten a spine to --trim-rel of its OWN brightness, measured in bands of equal
    path length from the shaft, so a dim neck is judged against the neck and not the head.
    The part still connected to the base is kept."""
    if not base.any():
        return m
    g, _ = graph.MCP_Geometric(np.where(m, 1.0, np.inf), fully_connected=True).find_costs(np.argwhere(base))
    bw = max(2, int(round(a.trim_band_um / px)))
    gi = (np.nan_to_num(g, posinf=0.0).astype(int) // bw)
    peak = np.zeros(gi[m].max() + 1)
    np.maximum.at(peak, gi[m], I[m])
    keep = m & (I >= a.trim_rel * peak[gi])
    lab, _ = ndi.label(keep, structure=CUBE)
    ids = np.unique(lab[keep & base])
    if ids.size == 0 or ids.max() == 0:
        return m
    return morphology.remove_small_holes(np.isin(lab, ids[ids > 0]), max_size=50)


def find_spines(fg, th, sm, shaft, C, px, a, keep=None):
    """keep: optional dict; if given, keep['turned_down'] = int32 labels of every attached piece a
    test turned down (one id per piece) and keep['turned_down_reason'] = {id: reason}, so a user can
    add one back by hand. The return value is unchanged."""
    in_shell = C["ax"] >= 0
    # local floor: spine voxels must be >= --local-rel x the shaft's median brightness;
    # the dim GFP neuropil around the dendrite is above the global floor and would
    # otherwise join every spine into one network
    floor = a.local_rel * float(np.median(th[shaft])) if a.local_rel > 0 else 0.0
    rest = fg & ~shaft & in_shell & (th >= floor)
    d_sh = ndi.distance_transform_edt(~shaft).astype(np.float32)
    core = rest & (d_sh >= a.core_height_um / px)
    d_core = ndi.distance_transform_edt(~core)
    # beneath a core = within the core height (+ footprint) of it, so the core can
    # reach the shaft surface; rim further along the shaft stays out
    grow = rest & (core | (d_core <= a.core_height_um / px + a.footprint_px))
    lab_core, _ = ndi.label(core, structure=CUBE)
    cand = segmentation.watershed(d_sh, lab_core, mask=grow, connectivity=3)
    near = ndi.binary_dilation(shaft, CUBE)
    reasons = dict(rim=0, neurite_reaches_shell=0, along_dendrite=0, too_small=0, not_attached=0,
                   crescent=0, too_big=0)
    code = {k: i + 1 for i, k in enumerate(reasons)}
    why = np.zeros(fg.shape, np.uint8)       # rejected pieces, coded by reason
    attached = np.zeros(fg.shape, np.int32)
    k = 0
    for r in measure.regionprops(cand):
        m = cand[r.slice] == r.label
        if (m & near[r.slice]).any():
            k += 1
            attached[r.slice][m] = k
        else:
            reasons["not_attached"] += 1
            why[r.slice][m] = code["not_attached"]
    n_before = k
    # split touching spines BEFORE judging, so one spine merged with a passing
    # neurite loses only the neurite basin
    pieces = split_touching(attached, sm, near, px, a) if a.split_h > 0 else attached
    if a.resplit_h > 0:                     # pieces too long along the dendrite: split harder
        for r in measure.regionprops(pieces):
            m = pieces[r.slice] == r.label
            if (C["ax"][r.slice][m].max() - C["ax"][r.slice][m].min()) * px > a.max_along_um:
                sub = np.where(pieces == r.label, 1, 0).astype(np.int32)
                parts = split_touching(sub, sm, near, px, a, h=a.resplit_h)
                pieces[pieces == r.label] = 0
                pieces[parts > 0] = parts[parts > 0] + pieces.max()
    if a.trim_rel > 0:                      # tighten BEFORE judging, so haze cannot fail a piece
        tr = np.zeros(fg.shape, np.int32)
        for r in measure.regionprops(pieces):
            sl = r.slice
            m = pieces[sl] == r.label
            tr[sl][trim_piece(m, m & near[sl], th[sl], px, a)] = r.label
        pieces = tr
    out = np.zeros(fg.shape, np.int32)
    nid = 0
    shell_px = a.shell_um / px
    minvol = max(1, int(a.min_spine_um3 / px ** 3))
    for r in measure.regionprops(pieces):
        sl = r.slice
        m = pieces[sl] == r.label
        if r.area < minvol:
            bad = "too_small"
        elif a.max_spine_um3 > 0 and r.area * px ** 3 > a.max_spine_um3:
            bad = "too_big"
        elif d_sh[sl][m].max() < a.min_height_um / px:
            bad = "rim"
        elif C["d"][sl][m].max() >= shell_px - 2 or (ndi.binary_dilation(m, CUBE) & ~in_shell[sl]).any():
            bad = "neurite_reaches_shell"      # runs out of the analysed region
        elif (C["ax"][sl][m].max() - C["ax"][sl][m].min()) * px > a.max_along_um:
            bad = "along_dendrite"
        elif is_crescent(m, near[sl], C["ax"][sl], d_sh[sl], px, a):
            bad = "crescent"
        else:
            nid += 1
            out[sl][m] = nid
            continue
        reasons[bad] += 1
        why[sl][m] = code[bad]
        if keep is not None and bad != "too_small":
            td = keep.setdefault("turned_down", np.zeros(fg.shape, np.int32))
            rid = len(keep.setdefault("turned_down_reason", {})) + 1
            td[sl][m] = rid
            keep["turned_down_reason"][rid] = bad
    # detached heads: unattached pieces close to the shaft, compact, not reaching the
    # shell. Saved separately (neck below detection), never counted as spines.
    det = np.zeros(fg.shape, np.int32)
    nd = 0
    for r in measure.regionprops(cand):
        m = cand[r.slice] == r.label
        if (m & near[r.slice]).any() or r.area < minvol:
            continue
        dmin = d_sh[r.slice][m].min() * px
        ext = max(s_.stop - s_.start for s_ in r.slice) * px
        if dmin <= a.detached_gap_um and ext <= a.detached_max_um and \
                C["d"][r.slice][m].max() < shell_px - 2:
            nd += 1
            det[r.slice][m] = nd
    return out, d_sh, reasons, n_before, why, code, floor, det


def is_crescent(m, near, ax_i, d_sh, px, a):
    """A piece much longer along the shaft than it is high (the 2D crescent rule)."""
    b = m & near
    if not b.any():
        return False
    base_len = (ax_i[b].max() - ax_i[b].min() + 1) * px
    height = d_sh[m].max() * px
    return height < a.crescent_ratio * base_len and height < a.max_crescent_um


def split_touching(lab, sm, near, px, a, h=None):
    h = a.split_h if h is None else h
    out = np.zeros_like(lab)
    nid = 0
    minvol = max(1, int(a.min_spine_um3 / px ** 3))
    for r in measure.regionprops(lab):
        sl = r.slice
        m = lab[sl] == r.label
        I = np.where(m, sm[sl], 0)
        mk = morphology.h_maxima(I, h * I.max()) & m
        mk, nm = ndi.label(mk, structure=CUBE)
        if nm > 1:
            ws = segmentation.watershed(-I, mk, mask=m, connectivity=3)
            # a basin with no contact to the shaft (a head split from its own neck)
            # goes back to the neighbour it shares the largest face with
            base_ids = set(np.unique(ws[near[sl] & m])) - {0}
            for b in set(np.unique(ws)) - {0} - base_ids:
                ring = ndi.binary_dilation(ws == b, CUBE) & (ws > 0) & (ws != b)
                if ring.any():
                    ids, cnt = np.unique(ws[ring], return_counts=True)
                    ws[ws == b] = ids[np.argmax(cnt)]
            pieces = [ws == i for i in np.unique(ws) if i > 0]
        else:
            pieces = [m]
        for p in pieces:
            if (p & near[sl]).any():
                nid += 1
                out[sl][p] = nid
    return out


# ------------------------------------------------------------ head / neck


def split_head_neck(S, base, dt_fg, px, a):
    """S, base: bool 3D crops. Same rule as the 2D script, in 3D."""
    dts = ndi.distance_transform_edt(np.pad(S, 1))[1:-1, 1:-1, 1:-1]
    cost = np.where(S, 1.0, np.inf)
    g, _ = graph.MCP_Geometric(cost, fully_connected=True).find_costs(np.argwhere(base))
    g = np.where(S, g, np.nan)
    L = float(np.nanmax(g)) * px + px
    W = 2 * float(dts.max()) * px
    out = dict(length_um=L, max_width_um=W)
    head = np.zeros_like(S)
    neck = np.zeros_like(S)
    gi = np.floor(np.nan_to_num(g, nan=-1)).astype(int)
    nb = int(np.nanmax(g)) + 1
    wprof = np.zeros(nb + 1)
    np.maximum.at(wprof, gi[S], 2 * dt_fg[S])
    wprof = np.maximum(wprof[:nb], np.r_[wprof[1:nb], 0])
    wprof = ndi.median_filter(wprof, size=3, mode="nearest")
    start = int(math.ceil(a.min_neck_um / px))
    w_head = w_min = np.nan
    if nb > start + 2:
        pk = start + int(np.argmax(wprof[start:]))
        if pk > 1:
            mn = int(np.argmin(wprof[1:pk])) + 1
            half = 0.5 * (wprof[mn] + wprof[pk])
            rise = mn + int(np.argmax(wprof[mn:pk + 1] >= half))
            head = S & (np.nan_to_num(g, nan=-1) >= rise)
            lb = measure.label(head, connectivity=3)
            ids = np.unique(lb[S & (gi == pk)])
            head = np.isin(lb, ids[ids > 0])
            neck = S & ~head
            w_head, w_min = float(wprof[pk]) * px, float(wprof[mn]) * px
    out["head_width_um"] = 2 * float(dts[head].max()) * px if head.any() else np.nan
    if neck.any() and head.any():
        out["neck_width_min_um"] = w_min
        out["neck_length_um"] = float(np.nanmin(np.where(head, g, np.nan))) * px
        ratio = w_head / w_min if w_min > 0 else np.nan
    else:
        out["neck_width_min_um"] = np.nan
        out["neck_length_um"] = 0.0
        ratio = np.nan
    out["head_neck_ratio"] = ratio
    distinct = (head.any() and neck.any() and out["neck_length_um"] >= a.min_neck_um
                and ratio >= a.min_ratio)
    out["distinct_head"] = bool(distinct)
    if distinct:
        cls = "mushroom" if out["head_width_um"] >= a.mushroom_um else "thin"
    else:
        if L / max(W, 1e-9) < a.stubby_lw:
            cls = "stubby"
            head, neck = S.copy(), np.zeros_like(S)
        elif L >= a.filopodium_um:
            cls = "filopodium"
            head, neck = np.zeros_like(S), np.zeros_like(S)
        else:
            cls = "thin_nohead"
            head, neck = np.zeros_like(S), np.zeros_like(S)
        out["head_width_um"] = W if cls == "stubby" else np.nan
        out["neck_width_min_um"] = np.nan
        out["neck_length_um"] = 0.0 if cls == "stubby" else np.nan
        out["head_neck_ratio"] = np.nan
    out["class"] = cls
    return head, neck, out


# --------------------------------------------------------------------- figures


CLASS_COL = dict(mushroom=(230, 60, 150), thin=(60, 200, 230), stubby=(250, 170, 40),
                 thin_nohead=(150, 150, 255), filopodium=(120, 230, 120))


def disp(x, lo=0.5, hi=99.8):
    l, h = np.percentile(x, [lo, hi])
    return np.clip((x - l) / (h - l + 1e-9), 0, 1)


def write_figures(P, base, th, shaft, lab, head, neck, rows, C, axP, px, chname, why=None, code=None, det=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def overlay(img2d, sh2d, hd2d, nk2d):
        g = disp(img2d)
        rgb = np.dstack([g, g, g]) * 0.85
        for m, col, al in ((sh2d, (0.25, 0.45, 1.0), 0.30), (nk2d, (1.0, 0.85, 0.1), 0.55),
                           (hd2d, (1.0, 0.2, 0.7), 0.55)):
            rgb[m] = rgb[m] * (1 - al) + np.array(col) * al
        return rgb

    # 1. top view (max over z)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.4))
    ax[0].imshow(disp(th.max(0)), cmap="gray_r")
    ax[0].set_title(f"{chname}, max over z (background-subtracted)")
    ax[1].imshow(overlay(th.max(0), shaft.any(0), head.any(0), neck.any(0)))
    for r in measure.regionprops(lab.max(0)):
        y, x = r.centroid
        ax[1].text(x + 6, y, str(r.label), color="w", fontsize=8, weight="bold")
    ax[1].plot(axP[:, 2], axP[:, 1], color=(0.3, 0.6, 1.0), lw=0.6, ls="--")
    if det is not None and det.any():
        from skimage.segmentation import find_boundaries
        yy, xx = np.nonzero(find_boundaries(det.max(0) > 0))
        ax[1].plot(xx, yy, ",", color=(0.4, 1.0, 0.4))
        ax[1].text(10, 20, "green outline = detached-head candidate (not counted)",
                   color=(0.4, 1.0, 0.4), fontsize=8)
    ax[1].set_title("shaft (blue) · neck (yellow) · head (magenta) · numbers = spine id")
    for a_ in ax:
        a_.set_axis_off()
    bar = 5 / px
    ax[1].plot([20, 20 + bar], [th.shape[1] - 20] * 2, color="w", lw=3)
    ax[1].text(20, th.shape[1] - 30, "5 µm", color="w", fontsize=9)
    fig.tight_layout()
    fig.savefig(base + "_overview_top.png", dpi=150)
    plt.close(fig)

    # 1b. rejected candidates by reason (so every call can be checked)
    if why is not None:
        pal = dict(not_attached=(0.6, 0.6, 0.6), too_small=(0.3, 0.9, 0.3), too_big=(1.0, 1.0, 0.2),
                   crescent=(0.1, 0.8, 0.8),
                   rim=(1.0, 0.6, 0.0), neurite_reaches_shell=(1.0, 0.2, 0.2),
                   along_dendrite=(0.7, 0.4, 1.0))
        cols = {code[k]: c for k, c in pal.items()}
        names = {code[k]: k.replace("_", " ") for k in pal}
        g = disp(th.max(0))
        rgb = np.dstack([g, g, g]) * 0.8
        wm = why.max(0)
        for c_, col in cols.items():
            rgb[wm == c_] = rgb[wm == c_] * 0.4 + np.array(col) * 0.6
        rgb[lab.max(0) > 0] = rgb[lab.max(0) > 0] * 0.4 + np.array((1.0, 0.2, 0.7)) * 0.6
        rgb[shaft.any(0)] = rgb[shaft.any(0)] * 0.7 + np.array((0.25, 0.45, 1.0)) * 0.3
        fig, ax = plt.subplots(figsize=(9, 9.6))
        ax.imshow(rgb)
        ax.set_axis_off()
        import matplotlib.patches as mp
        hs = [mp.Patch(color=c, label=names[k]) for k, c in cols.items()] + \
             [mp.Patch(color=(1.0, 0.2, 0.7), label="accepted spine"),
              mp.Patch(color=(0.25, 0.45, 1.0), label="shaft")]
        ax.legend(handles=hs, loc="lower left", fontsize=8, framealpha=0.8)
        ax.set_title("every candidate piece, coloured by the rule that decided it (max over z)")
        fig.tight_layout()
        fig.savefig(base + "_candidates_by_reason.png", dpi=150)
        plt.close(fig)

    # 2. straightened dendrite: top (along x in-plane offset) and side (along x z offset)
    ax_i = C["ax"]
    sel = ax_i >= 0
    L = len(axP)
    sh = int(np.ceil(np.abs(C["s"][sel]).max())) + 1
    wh = int(np.ceil(np.abs(C["w"][sel]).max())) + 1
    def straight(coord, half, vol, how="max"):
        out = np.zeros((2 * half + 1, L), np.float32)
        idx = np.round(C[coord][sel]).astype(int) + half
        np.maximum.at(out, (idx, ax_i[sel]), vol[sel].astype(np.float32))
        return out
    I_top, I_side = straight("s", sh, th), straight("w", wh, th)
    M = {}
    for nm, v in (("sh", shaft), ("hd", head), ("nk", neck), ("lb", lab)):
        M[nm + "t"] = straight("s", sh, v.astype(np.float32))
        M[nm + "s"] = straight("w", wh, v.astype(np.float32))
    fig, ax = plt.subplots(2, 1, figsize=(18, 6.5),
                           gridspec_kw=dict(height_ratios=[2 * sh + 1, 2 * wh + 1]))
    for a_, I, k, ttl, yl in ((ax[0], I_top, "t", "TOP view (in-plane offset from the axis)", "in-plane (µm)"),
                              (ax[1], I_side, "s", "SIDE view (z offset from the axis); up = +z plane index", "z (µm)")):
        rgb = overlay(I, M["sh" + k] > 0, M["hd" + k] > 0, M["nk" + k] > 0)
        half = (I.shape[0] - 1) / 2
        a_.imshow(rgb[::-1], aspect="equal",
                  extent=[0, L * px, -half * px, half * px])
        for r in measure.regionprops(M["lb" + k].astype(int)[::-1]):
            y, x = r.centroid
            a_.text(x * px, (half - y) * px, str(r.label), color="w", fontsize=7, weight="bold")
        a_.set_title(ttl, fontsize=10)
        a_.set_ylabel(yl)
    ax[1].set_xlabel("distance along the dendrite axis (µm)")
    fig.tight_layout()
    fig.savefig(base + "_straightened_top_side.png", dpi=150)
    plt.close(fig)

    # 3. gallery: per spine, three orthogonal max projections of the crop
    ids = [r["spine_id"] for r in rows]
    if ids:
        nc = 6
        nr = int(math.ceil(len(ids) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(nc * 3.0, nr * 3.4))
        axs = np.atleast_2d(axs)
        for a_ in axs.ravel():
            a_.set_axis_off()
        for j, r in enumerate(rows):
            i = r["spine_id"]
            zz, yy, xx = np.nonzero(lab == i)
            cy, cx = int(yy.mean()), int(xx.mean())
            h = int(1.6 / px)
            y0, y1 = max(0, cy - h), min(th.shape[1], cy + h)
            x0, x1 = max(0, cx - h), min(th.shape[2], cx + h)
            crop = (slice(None), slice(y0, y1), slice(x0, x1))
            S = lab[crop] == i
            top = overlay(th[crop].max(0), shaft[crop].any(0), (head[crop] & S).any(0), (neck[crop] & S).any(0))
            xz = overlay(th[crop].max(1)[::-1], shaft[crop].any(1)[::-1], (head[crop] & S).any(1)[::-1],
                         (neck[crop] & S).any(1)[::-1])
            pan = np.vstack([top, np.ones((3, top.shape[1], 3)), xz])
            a_ = axs.ravel()[j]
            a_.imshow(pan)
            a_.set_title(f"#{i} {r['class']}\nL {r['length_um']:.2f}  V {r['volume_um3']:.3f} µm³  {r['direction']}",
                         fontsize=8)
        fig.suptitle("each spine: top = max over z;  below = side view (max over y, z up)", fontsize=10)
        fig.tight_layout()
        fig.savefig(base + "_gallery.png", dpi=130)
        plt.close(fig)


# ------------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stack")
    p.add_argument("--channel", type=int, default=2, help="0-based (Fiji C3 = 2)")
    p.add_argument("--out", default=None)
    p.add_argument("--sigma-px", type=float, default=1.0)
    p.add_argument("--bg-radius-um", type=float, default=1.5)
    p.add_argument("--k-low", type=float, default=4.0)
    p.add_argument("--low-rel", type=float, default=0.08)
    p.add_argument("--high-scale", type=float, default=1.0)
    p.add_argument("--min-obj-um3", type=float, default=0.02)
    p.add_argument("--axis-open-um", type=float, default=0.35,
                   help="opening radius on the projection that removes thin neurites")
    p.add_argument("--prune-um", type=float, default=3.0)
    p.add_argument("--axis-mode", choices=("straightest", "branch"), default="straightest",
                   help="straightest = follow the dendrite through junctions; branch = old "
                        "behaviour (longest single skeleton branch)")
    p.add_argument("--axis-max-turn", type=float, default=50.0,
                   help="stop the walk at a junction if every continuation turns more (deg)")
    p.add_argument("--axis-dir-um", type=float, default=2.0,
                   help="length over which the direction at a junction is measured")
    p.add_argument("--axis-path", default=None,
                   help="CSV (header y,x) of points drawn along the dendrite to analyse, in pixels of "
                        "the image; replaces the automatic axis")
    p.add_argument("--axis-snap-um", type=float, default=1.0,
                   help="a drawn line is moved onto the brightest ridge within this distance (0 = off)")
    p.add_argument("--centreline-sigma-um", type=float, default=1.0)
    p.add_argument("--radius-window-um", type=float, default=2.0)
    p.add_argument("--shaft-pct", type=float, default=25)
    p.add_argument("--shaft-cap", type=float, default=1.25)
    p.add_argument("--shaft-margin-px", type=float, default=1.0)
    p.add_argument("--shell-um", type=float, default=3.5,
                   help="spines must end within this distance of the axis")
    p.add_argument("--local-rel", type=float, default=0.4,
                   help="spine voxels >= this x the shaft's median brightness (0 = off)")
    p.add_argument("--core-height-um", type=float, default=0.15)
    p.add_argument("--footprint-px", type=float, default=2.0)
    p.add_argument("--min-height-um", type=float, default=0.3)
    p.add_argument("--max-along-um", type=float, default=2.5)
    p.add_argument("--crescent-ratio", type=float, default=0.4)
    p.add_argument("--max-crescent-um", type=float, default=0.6)
    p.add_argument("--detached-gap-um", type=float, default=1.0)
    p.add_argument("--detached-max-um", type=float, default=1.5)
    p.add_argument("--min-spine-um3", type=float, default=0.01)
    p.add_argument("--split-h", type=float, default=0.2)
    p.add_argument("--trim-rel", type=float, default=0,
                   help="0 = off. Tighten each spine to this fraction of its own band peak")
    p.add_argument("--trim-band-um", type=float, default=0.12)
    p.add_argument("--shaft-reclaim-rel", type=float, default=0,
                   help="0 = off. Shaft voxels this many times the local shaft median go back to the spine")
    p.add_argument("--reclaim-outer", type=float, default=0.5,
                   help="only this outer part of the shaft band (normalised radius) can be reclaimed")
    p.add_argument("--max-spine-um3", type=float, default=0, help="0 = off")
    p.add_argument("--resplit-h", type=float, default=0,
                   help="0 = off. Second split for pieces longer than --max-along-um")
    p.add_argument("--min-neck-um", type=float, default=0.15)
    p.add_argument("--min-ratio", type=float, default=1.2)
    p.add_argument("--mushroom-um", type=float, default=0.6)
    p.add_argument("--stubby-lw", type=float, default=1.0)
    p.add_argument("--filopodium-um", type=float, default=2.0)
    p.add_argument("--labels-only", action="store_true",
                   help="stop after finding the spines: write only isotropic/<stem>_spine_labels_iso.tif "
                        "(used by SpinePSD's stability check; no figures, no tables)")
    p.add_argument("--axis-only", action="store_true",
                   help="find the dendrite axis, save it, and stop (preview)")
    a = p.parse_args()

    raw, px, dz, chname = read_stack(a.stack, a.channel)
    stem = os.path.splitext(os.path.basename(a.stack))[0]
    out = a.out or os.path.join(os.path.dirname(a.stack), "Spine_Segmentation_3D", stem)
    os.makedirs(os.path.join(out, "isotropic"), exist_ok=True)
    base = os.path.join(out, stem)
    print(f"{stem}: {raw.shape} {chname}  xy {px:.4f} µm  z {dz:.3f} µm")

    th, sm, zf = preprocess(raw, px, dz, a)
    fg, thr = foreground(th, px, a)
    P, obj2d = dendrite_axis(th, px, a)
    # the centreline actually used (iso voxels; y,x = image pixels), so the GUI can show
    # which dendrite was analysed
    np.savetxt(os.path.join(out, "isotropic", f"{stem}_dendrite_axis_iso.csv"), P, delimiter=",",
               header="z,y,x", comments="", fmt="%.3f")
    seg = np.diff(P, axis=0)
    axis_len = float(np.linalg.norm(seg, axis=1).sum()) * px
    if a.axis_only:
        print(f"axis only: {axis_len:.1f} µm ({a.axis_mode}; {a.axis_tried})")
        return
    print(f"iso {th.shape} (z x{zf:.2f}); axis {axis_len:.1f} µm (opening {a.axis_open_used_um} µm, "
          f"{a.axis_mode}), depth "
          f"{P[:, 0].min() * px:.2f}-{P[:, 0].max() * px:.2f} µm")
    shaft, C, (t, n, u), R, widths = shaft_and_coords(fg, P, px, a)
    if a.shaft_reclaim_rel > 0:
        shaft, taken = reclaim_heads(shaft, th, C, px, a)
    kept = {}
    lab, d_sh, reasons, n_before, why, code, floor, det = find_spines(fg, th, sm, shaft, C, px, a, keep=kept)
    if a.shaft_reclaim_rel > 0:
        # what no accepted spine used goes back to the shaft
        print(f"reclaimed from the shaft: {taken.sum() * px ** 3:.2f} µm³, "
              f"kept by spines: {(taken & (lab > 0)).sum() * px ** 3:.2f} µm³")
        shaft = shaft | (taken & (lab == 0))
    if a.labels_only:
        save_stack(os.path.join(out, "isotropic", f"{stem}_spine_labels_iso.tif"), lab.astype(np.uint16), px, px)
        print(f"labels only: {lab.max()} spines on {axis_len:.1f} µm; local spine floor {floor:.1f}")
        return
    dt_fg = ndi.distance_transform_edt(fg)
    near = ndi.binary_dilation(shaft, CUBE)

    head = np.zeros(fg.shape, bool)
    neck = np.zeros(fg.shape, bool)
    rows = []
    nz = th.shape[0]
    for r in measure.regionprops(lab):
        sl = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in r.slice)
        S = lab[sl] == r.label
        b = S & near[sl]
        h, nk, meas = split_head_neck(S, b, dt_fg[sl], px, a)
        head[sl] |= h
        neck[sl] |= nk
        zz, yy, xx = np.nonzero(S)
        zz = zz + sl[0].start
        yy = yy + sl[1].start
        xx = xx + sl[2].start
        ax_i = C["ax"][zz, yy, xx]
        # direction of the tip relative to the axis frame
        far = np.argmax(d_sh[zz, yy, xx])
        sv, wv = C["s"][zz[far], yy[far], xx[far]], C["w"][zz[far], yy[far], xx[far]]
        ang = math.degrees(math.atan2(wv, abs(sv)))
        direction = "up (+z)" if ang > 45 else "down (-z)" if ang < -45 else "in-plane"
        rows.append(dict(
            spine_id=r.label, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()},
            volume_um3=round(r.area * px ** 3, 4),
            head_volume_um3=round(float(h.sum()) * px ** 3, 4),
            neck_volume_um3=round(float(nk.sum()) * px ** 3, 4),
            height_above_shaft_um=round(float(d_sh[zz, yy, xx].max()) * px, 3),
            tip_elevation_deg=round(ang, 1), direction=direction,
            along_axis_um=round(float(np.median(ax_i)) * px, 2),
            centroid_x_px=round(float(xx.mean()), 1), centroid_y_px=round(float(yy.mean()), 1),
            centroid_z_native=round(float(zz.mean()) / zf, 2),
            touches_stack_top_or_bottom=bool(zz.min() == 0 or zz.max() == nz - 1),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(base + "_spines_3d.csv", index=False, lineterminator="\n")

    # ---- masks: isotropic grid and native planes
    def native(v):
        idx = np.round(np.arange(raw.shape[0]) * zf).astype(int)
        return v[idx]
    lab16 = lab.astype(np.uint16)
    hd16 = (lab * head).astype(np.uint16)
    nk16 = (lab * neck).astype(np.uint16)
    for nm, v in (("spine_labels", lab16), ("head_labels", hd16), ("neck_labels", nk16),
                  ("detached_head_candidates", det.astype(np.uint16)),
                  ("shaft_mask", shaft.astype(np.uint8) * 255),
                  ("foreground_mask", fg.astype(np.uint8) * 255)):
        save_stack(f"{base}_{nm}.tif", native(v), px, dz)
        save_stack(os.path.join(out, "isotropic", f"{stem}_{nm}_iso.tif"), v, px, px)
    # pieces the tests turned down, one id each, so they can be added back by hand (SpinePSD 3D review)
    td = kept.get("turned_down", np.zeros(fg.shape, np.int32))
    td[lab > 0] = 0
    save_stack(os.path.join(out, "isotropic", f"{stem}_turned_down_iso.tif"), td.astype(np.uint16), px, px)
    td_rows = []
    for r in measure.regionprops(td):
        zz, yy, xx = (r.coords[:, 0], r.coords[:, 1], r.coords[:, 2])
        td_rows.append(dict(piece=r.label, reason=kept["turned_down_reason"][r.label],
                            volume_um3=round(r.area * px ** 3, 4),
                            height_above_shaft_um=round(float(d_sh[zz, yy, xx].max()) * px, 3),
                            z_iso=round(float(zz.mean()), 1), y_px=round(float(yy.mean()), 1),
                            x_px=round(float(xx.mean()), 1)))
    pd.DataFrame(td_rows, columns=["piece", "reason", "volume_um3", "height_above_shaft_um", "z_iso", "y_px",
                                   "x_px"]).to_csv(base + "_turned_down.csv", index=False, lineterminator="\n")
    save_stack(os.path.join(out, "isotropic", f"{stem}_{chname}_bgsub_iso.tif"),
               th.astype(np.float32), px, px)
    save_stack(f"{base}_{chname}_raw.tif", raw.astype(np.uint16), px, dz)

    write_figures(P, base, th, shaft, lab, head, neck, rows, C, P, px, chname, why, code, det)

    counts = df["class"].value_counts().to_dict() if len(df) else {}
    dirs = df["direction"].value_counts().to_dict() if len(df) else {}
    summary = (f"{int(det.max())} detached-head candidates (not counted); "
               f"{len(df)} spines on {axis_len:.1f} µm of dendrite "
               f"({len(df) / axis_len:.2f} per µm); classes {counts}; directions {dirs}; "
               f"split {n_before} -> {len(df)}; rejected {reasons}")
    print(summary)
    print(f"shaft width in-plane {widths['width_inplane_um']:.2f} µm, in z {widths['width_z_um']:.2f} µm")

    with open(os.path.join(out, "PROCESSING_PARAMETERS.txt"), "w", encoding="utf-8") as f:
        f.write(f"3D spine segmentation  {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"script: {os.path.abspath(__file__)}\nsource: {a.stack}\n")
        f.write(f"channel {a.channel} = {chname}; native stack {raw.shape} (Z,Y,X); "
                f"xy {px:.5f} µm/px, z step {dz:.3f} µm\n")
        f.write(f"z resampled x{zf:.3f} (linear) to isotropic {px:.5f} µm voxels -> {th.shape}\n")
        f.write(f"thresholds (bg-subtracted units): {thr}; local spine floor {floor:.1f}\n")
        f.write(f"dendrite axis ({a.axis_mode}): opening tried {a.axis_tried}; used "
                f"{a.axis_open_used_um} µm\n")
        f.write(f"dendrite axis: {axis_len:.2f} µm; shaft median width in-plane "
                f"{widths['width_inplane_um']:.3f} µm, in z {widths['width_z_um']:.3f} µm\n")
        f.write(summary + "\n\nparameters:\n")
        for k, v in sorted(vars(a).items()):
            f.write(f"  {k} = {v}\n")
        f.write("\nfiles:\n"
                "  *_spine_labels / _head_labels / _neck_labels.tif : 16-bit, one id per spine, "
                "on the NATIVE z planes (overlay directly on the raw stack)\n"
                "  isotropic/*_iso.tif : same masks on the isotropic grid used for all measurements\n"
                "  *_detached_head_candidates.tif : round pieces near the shaft with no detectable neck, NOT counted\n"
                "  isotropic/*_turned_down_iso.tif + *_turned_down.csv : attached pieces a test turned down "
                "(one id each, with the reason), NOT counted; can be added back by hand\n"
                "  *_spines_3d.csv : one row per spine; lengths/widths in µm, volumes in µm³\n"
                "  direction: tip elevation from the image plane, >45° = up (+z index), <-45° = down\n"
                "  touches_stack_top_or_bottom: spine reaches the first or last plane -> may be cut off\n"
                "\ncaveats: axial blur makes every object taller than it is (PSF z ~3-4x xy); "
                "widths are inscribed-sphere diameters so they follow the in-plane extent; "
                "necks running along z are not resolvable; not validated against manual annotation.\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
