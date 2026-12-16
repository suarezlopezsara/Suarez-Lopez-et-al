#!/usr/bin/env python3
"""Is a GFP-tagged protein enriched at the postsynaptic density (Shank2), in 3D?

Runs on a stack already segmented by segment_spines.py, using the same
isotropic grid and masks.

Pipeline
  1. Read the GFP and PSD-marker channels; resample z to the segmentation's isotropic grid.
     Background per channel = median of the voxels further than --bg-gap-um from any
     GFP foreground; subtracted before every intensity ratio.
  2. Channel registration CHECK: 3D phase correlation of the two channels (smoothed).
     Reported only; apply a shift with --shift z,y,x (µm) if it is real.
  3. PSD puncta = 3D hysteresis on the marker (per-plane top-hat, Otsu seeds, half-Otsu
     floor), split by h-maxima watershed, then each punctum trimmed to its own half
     maximum (--psd-trim-rel; makes the mask size independent of the background floor,
     which differs between Shank2 secondaries), >= --min-psd-um3.
  4. Each punctum is assigned to the dendrite compartment it overlaps most (a segmented
     spine, the shaft, a detached head) if >= --min-overlap of its voxels lie in the
     dendrite; otherwise it belongs to another neurite and is excluded (counted).
  5. Per assigned PSD, GFP is measured inside PSD AND inside the GFP structure:
       vs_rest    = GFP(PSD) / GFP(rest of the same spine, PSD excluded)
                    (shaft PSDs: rest = shaft within --local-um of the PSD)
       vs_shaft   = GFP(PSD) / median GFP of the shaft core (whole dendrite)
       vs_whole_spine = GFP(PSD) / GFP(the WHOLE host spine, PSD included); same as
                    (share of the spine's GFP that sits in the PSD) / (share of its volume).
                    expected_vs_whole = random-placement mean / whole spine = what geometry
                    alone predicts for that ratio, so compare the two, not the ratio to 1.
       vs_random  = GFP(PSD) / mean GFP of the SAME-SHAPED mask placed at random positions
                    entirely inside the same host compartment (--n-random placements).
     vs_random is the fair one: a cytosolic fill is brighter wherever the compartment is
     thicker, and the random placements carry that geometry with them. Random masks must
     fit fully inside the host, which favours the brighter interior, so this null is
     conservative (makes enrichment harder to show).
     Without a separate volume marker, none of these can fully separate binding from
     volume; see the caveats written into the outputs.
  6. Fixed-size PSD (sphere_*): the same ratios with the PSD replaced by a sphere of radius
     --sphere-um centred on the Shank2 intensity-weighted centre of the punctum (kept only
     where >= --sphere-min-in of the sphere lies inside the host spine). A thresholded PSD
     mask grows with the marker's brightness and blur, which differ between secondary
     antibodies; the sphere does not, so it is the one to compare ACROSS stainings.
     dz_psd_minus_spine_um = PSD centre z minus host spine centre z (chromatic-offset check).

Usage
  python measure_psd.py stack.czi --gfp-channel 2 --psd-channel 3 --psd-name Shank2
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation
from skimage.morphology import disk
from skimage.registration import phase_cross_correlation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_spines import read_stack, iso_planes, to_iso, save_stack, CUBE  # noqa: E402


def load_iso(seg, stem, key):
    return tifffile.imread(os.path.join(seg, "isotropic", f"{stem}_{key}_iso.tif"))


def tophat_planes(raw, px, sigma, radius_um):
    r = max(1, int(round(radius_um / px)))
    out = np.empty_like(raw)
    for k, p in enumerate(raw):
        s = ndi.gaussian_filter(p, sigma)
        out[k] = np.clip(s - ndi.grey_opening(s, footprint=disk(r)), 0, None)
    return out


def segment_psd(th, px, a):
    vals = th[th > 0]
    high = float(filters.threshold_otsu(vals)) * a.psd_high_scale
    low = a.psd_low_rel * high
    lab, _ = ndi.label(th > low, structure=CUBE)
    seeds = np.unique(lab[th > high])
    m = np.isin(lab, seeds[seeds > 0])
    lab = np.zeros(th.shape, np.int32)
    nid = 0
    minvol = max(1, int(a.min_psd_um3 / px ** 3))
    for r in measure.regionprops(measure.label(m, connectivity=3)):
        sl = r.slice
        mm = r.image
        I = np.where(mm, th[sl], 0)
        h = a.split_h * (high if a.split_ref == "otsu" else I.max())
        mk, nm = ndi.label(morphology.h_maxima(I, h) & mm, structure=CUBE)
        ws = segmentation.watershed(-I, mk, mask=mm, connectivity=3) if nm > 1 else mm.astype(int)
        for i in np.unique(ws):
            if not i:
                continue
            R = ws == i
            if a.psd_trim_rel > 0:
                # trim to this punctum's own half-maximum (connected to its peak), so its
                # size follows its own profile, not the floor set by the channel's background
                pk = np.unravel_index(np.argmax(np.where(R, I, -1)), R.shape)
                cut, _ = ndi.label(R & (I >= a.psd_trim_rel * I[pk]), structure=CUBE)
                R = cut == cut[pk]
            if R.sum() >= minvol:
                nid += 1
                lab[sl][R] = nid
    return lab, dict(psd_high=high, psd_low=low)


def random_null(M, H, gfp, n, rng, max_shift, min_in):
    """Mean GFP over (M + t) ∩ H for random translations t whose overlap with the host H
    is at least min_in voxels (the real PSD's own overlap x 0.8). Same measurement as the
    observed value, so the comparison carries the host's geometry with it."""
    pts = np.argwhere(M)
    shp = np.array(H.shape)
    out = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        t = rng.integers(-max_shift, max_shift + 1, 3)
        if (t == 0).all():
            continue
        q = pts + t
        q = q[((q >= 0) & (q < shp)).all(1)]
        if not len(q):
            continue
        ins = H[q[:, 0], q[:, 1], q[:, 2]]
        if ins.sum() < min_in:
            continue
        qi = q[ins]
        out.append(gfp[qi[:, 0], qi[:, 1], qi[:, 2]].mean())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack")
    ap.add_argument("--seg", default=None, help="segment_spines.py output folder")
    ap.add_argument("--gfp-channel", type=int, default=2)
    ap.add_argument("--psd-channel", type=int, default=3)
    ap.add_argument("--gfp-name", default="GFP")
    ap.add_argument("--psd-name", default="Shank2")
    ap.add_argument("--out-name", default="PSD_enrichment",
                    help="output sub-folder of --seg (one per measured channel)")
    ap.add_argument("--shift", default="0,0,0", help="z,y,x µm shift applied to the PSD channel")
    ap.add_argument("--bg-gap-um", type=float, default=1.0)
    ap.add_argument("--psd-sigma-px", type=float, default=1.0)
    ap.add_argument("--psd-tophat-um", type=float, default=0.6)
    ap.add_argument("--psd-high-scale", type=float, default=1.0)
    ap.add_argument("--psd-low-rel", type=float, default=0.5)
    ap.add_argument("--split-h", type=float, default=0.2)
    ap.add_argument("--split-ref", choices=("otsu", "region"), default="otsu",
                    help="h for the split = --split-h x the Otsu level (otsu) or x the region's own "
                         "maximum (region = old behaviour; one bright peak then stops dim ones splitting)")
    ap.add_argument("--psd-trim-rel", type=float, default=0.5,
                    help="trim each punctum to >= this fraction of its own peak (0 = off)")
    ap.add_argument("--min-psd-um3", type=float, default=0.005)
    ap.add_argument("--min-overlap", type=float, default=0.25)
    ap.add_argument("--local-um", type=float, default=1.5)
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--max-shift-um", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sphere-um", type=float, default=0.25, help="radius of the fixed-size PSD")
    ap.add_argument("--sphere-min-in", type=float, default=0.3,
                    help="minimum fraction of the sphere inside the host spine")
    a = ap.parse_args()

    stem = os.path.splitext(os.path.basename(a.stack))[0]
    seg = a.seg or os.path.join(os.path.dirname(a.stack), "Spine_Segmentation_3D", stem)
    out = os.path.join(seg, a.out_name)
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, stem)

    g_raw, px, dz, gname = read_stack(a.stack, a.gfp_channel)
    p_raw, _, _, pname = read_stack(a.stack, a.psd_channel)
    n_iso, zf = iso_planes(g_raw.shape[0], px, dz)
    gfp = to_iso(ndi.gaussian_filter(g_raw, (0, 0.7, 0.7)), n_iso)
    psd = to_iso(p_raw, n_iso)
    psd_th = to_iso(tophat_planes(p_raw, px, a.psd_sigma_px, a.psd_tophat_um), n_iso)

    spine = load_iso(seg, stem, "spine_labels")
    head = load_iso(seg, stem, "head_labels") > 0
    shaft = load_iso(seg, stem, "shaft_mask") > 0
    det = load_iso(seg, stem, "detached_head_candidates")
    fg = load_iso(seg, stem, "foreground_mask") > 0
    assert spine.shape == gfp.shape, (spine.shape, gfp.shape)

    # registration check
    sh_um = np.array([float(v) for v in a.shift.split(",")])
    if np.any(sh_um):
        psd = ndi.shift(psd, sh_um / px, order=1)
        psd_th = ndi.shift(psd_th, sh_um / px, order=1)
    reg, err, _ = phase_cross_correlation(ndi.gaussian_filter(gfp, 2), ndi.gaussian_filter(psd, 2),
                                          upsample_factor=10)
    reg_um = reg * px

    # background (far from any GFP structure)
    far = ~ndi.binary_dilation(fg, iterations=max(1, int(a.bg_gap_um / px)))
    g_bg = float(np.median(gfp[far]))
    p_bg = float(np.median(psd[far]))
    G = gfp - g_bg

    plab, thr = segment_psd(psd_th, px, a)

    dend = (spine > 0) | shaft | (det > 0)
    dend_d = ndi.binary_dilation(dend, CUBE)
    core = ndi.binary_erosion(shaft, iterations=2)
    shaft_ref = float(np.median(G[core]))
    rng = np.random.default_rng(a.seed)
    rng_s = np.random.default_rng(a.seed + 1)   # separate stream: sphere draws leave the PSD draws unchanged
    ms = int(round(a.max_shift_um / px))
    rows = []
    status = np.zeros(plab.max() + 1, np.uint8)   # 1 spine, 2 shaft, 3 detached, 4 off
    for r in measure.regionprops(plab):
        sl = r.slice
        m = plab[sl] == r.label
        ov = (m & dend_d[sl]).sum() / m.sum()
        zz, yy, xx = np.nonzero(m)
        cz, cy, cx = zz.mean() + sl[0].start, yy.mean() + sl[1].start, xx.mean() + sl[2].start
        row = dict(psd_id=r.label, volume_um3=round(r.area * px ** 3, 4),
                   psd_mean_bgsub=round(float(psd[sl][m].mean() - p_bg), 1),
                   overlap_with_dendrite=round(float(ov), 3),
                   x_px=round(cx, 1), y_px=round(cy, 1), z_native=round(cz / zf, 2))
        if ov < a.min_overlap:
            row["compartment"] = "other neurite / not on this dendrite"
            status[r.label] = 4
            rows.append(row)
            continue
        # host: the compartment with the largest overlap (dilated by 1 voxel)
        pad = 2 + ms
        bs = tuple(slice(max(0, s.start - pad), min(n_, s.stop + pad)) for s, n_ in zip(sl, plab.shape))
        M = plab[bs] == r.label
        sp, sh_, dt = spine[bs], shaft[bs], det[bs]
        Md = ndi.binary_dilation(M, CUBE)
        votes = {}
        ids, cnt = np.unique(sp[Md & (sp > 0)], return_counts=True)
        for i, c in zip(ids, cnt):
            votes[("spine", int(i))] = c
        votes[("shaft", 0)] = int((Md & sh_).sum())
        ids, cnt = np.unique(dt[Md & (dt > 0)], return_counts=True)
        for i, c in zip(ids, cnt):
            votes[("detached", int(i))] = c
        kind, hid = max(votes, key=votes.get)
        if kind == "spine":
            H = (sp == hid)
            status[r.label] = 1
        elif kind == "detached":
            H = (dt == hid)
            status[r.label] = 3
        else:
            zc = np.arange(bs[0].start, bs[0].stop)[:, None, None]
            yc = np.arange(bs[1].start, bs[1].stop)[None, :, None]
            xc = np.arange(bs[2].start, bs[2].stop)[None, None, :]
            near = ((zc - cz) ** 2 + (yc - cy) ** 2 + (xc - cx) ** 2) <= (a.local_um / px) ** 2
            H = sh_ & near
            status[r.label] = 2
        Gb = G[bs]
        Mh = M & H                                # PSD voxels inside the host compartment
        g_psd = float(Gb[Mh].mean()) if Mh.sum() >= 5 else np.nan
        rest = H & ~Md
        g_rest = float(Gb[rest].mean()) if rest.sum() >= 5 else np.nan
        null = random_null(M, H, Gb, a.n_random, rng, ms, 0.8 * Mh.sum()) \
            if Mh.sum() >= 5 else np.array([])
        # whole host (full array, not the crop around the PSD): spine or detached head
        if kind in ("spine", "detached") and Mh.sum() >= 5:
            W = (spine == hid) if kind == "spine" else (det == hid)
            # fixed-size PSD: sphere at the marker-weighted centre of the punctum
            Pw = np.where(M, np.clip(psd[bs] - p_bg, 0, None), 0)
            wz, wy, wx = (ndi.center_of_mass(Pw) if Pw.sum() > 0 else ndi.center_of_mass(M))
            rr = a.sphere_um / px
            gz = np.arange(M.shape[0])[:, None, None]
            gy = np.arange(M.shape[1])[None, :, None]
            gx = np.arange(M.shape[2])[None, None, :]
            Sph = ((gz - wz) ** 2 + (gy - wy) ** 2 + (gx - wx) ** 2) <= rr ** 2
            Hb = W[bs]
            Sh = Sph & Hb
            zW = np.nonzero(W)[0].mean()
            sph = dict(dz_psd_minus_spine_um=round(float((wz + bs[0].start - zW) * px), 3),
                       sphere_frac_in_spine=round(float(Sh.sum() / max(1, Sph.sum())), 3))
            if Sph.sum() and Sh.sum() / Sph.sum() >= a.sphere_min_in:
                g_s = float(Gb[Sh].mean())
                nul_s = random_null(Sph, Hb, Gb, a.n_random, rng_s, ms, 0.8 * Sh.sum())
                sph.update(gfp_sphere=round(g_s, 1),
                           sphere_vs_whole=round(g_s / float(G[W].mean()), 3),
                           sphere_expected_vs_whole=round(float(nul_s.mean()) / float(G[W].mean()), 3)
                           if len(nul_s) >= 20 else np.nan,
                           sphere_vs_random=round(g_s / float(nul_s.mean()), 3) if len(nul_s) >= 20 else np.nan)
            g_whole = float(G[W].mean())
            n_w = int(W.sum())
            whole = dict(gfp_whole_spine=round(g_whole, 1),
                         spine_volume_um3=round(n_w * px ** 3, 4),
                         frac_spine_vol_in_psd=round(float(Mh.sum() / n_w), 3),
                         frac_spine_gfp_in_psd=round(float(Gb[Mh].sum() / G[W].sum()), 3),
                         vs_whole_spine=round(g_psd / g_whole, 3),
                         expected_vs_whole=round(float(null.mean()) / g_whole, 3) if len(null) >= 20 else np.nan,
                         **sph)
        else:
            whole = {}
        row.update(compartment=kind, host_id=hid,
                   host_is_head=bool(kind == "spine" and (head[bs] & M).any()),
                   frac_psd_in_host=round(float(Mh.sum() / M.sum()), 3),
                   gfp_psd=round(g_psd, 1), gfp_rest=round(g_rest, 1),
                   gfp_shaft_core=round(shaft_ref, 1),
                   vs_rest=round(g_psd / g_rest, 3) if g_rest and g_rest > 0 else np.nan,
                   vs_shaft=round(g_psd / shaft_ref, 3),
                   n_random=int(len(null)),
                   gfp_random_mean=round(float(null.mean()), 1) if len(null) else np.nan,
                   vs_random=round(g_psd / null.mean(), 3) if len(null) >= 20 else np.nan,
                   random_percentile=round(float((null < g_psd).mean() * 100), 1) if len(null) >= 20 else np.nan,
                   **whole)
        rows.append(row)

    df = pd.DataFrame(rows)
    # a stack can have no PSD on a spine (or none at all); keep every column so the
    # summary and any pooling script see the same table shape
    for c in ("vs_random", "vs_whole_spine", "expected_vs_whole", "vs_rest", "vs_shaft",
              "sphere_vs_whole", "sphere_expected_vs_whole", "sphere_vs_random", "host_id"):
        if c not in df:
            df[c] = np.nan
    df.to_csv(base + "_psd_rin1_enrichment.csv", index=False, lineterminator="\n")
    on = df[df["compartment"].isin(["spine", "shaft", "detached"])] if len(df) else df

    # dendrite-wide colocalisation (inside the GFP dendrite only)
    msk = dend & fg
    pear = float(np.corrcoef(G[msk], psd[msk] - p_bg)[0, 1])

    # masks
    idx = np.round(np.arange(g_raw.shape[0]) * zf).astype(int)
    on_ids = on["psd_id"].to_numpy() if len(on) else np.array([], int)
    plab_on = np.where(np.isin(plab, on_ids), plab, 0).astype(np.uint16)
    save_stack(base + "_psd_labels_all.tif", plab[idx].astype(np.uint16), px, dz)
    save_stack(base + "_psd_labels_on_dendrite.tif", plab_on[idx], px, dz)
    save_stack(os.path.join(out, f"{stem}_psd_labels_on_dendrite_iso.tif"), plab_on, px, px)

    figures(base, G, psd - p_bg, plab, status, df, dend, shaft, spine, px, a)

    def med(col, sub):
        v = sub[col].dropna()
        return (float(v.median()), len(v)) if len(v) else (np.nan, 0)
    sp_ = on[on["compartment"] == "spine"] if len(on) else on
    lines = [
        f"{len(df)} {a.psd_name} puncta in the stack; {len(on)} on this dendrite "
        f"(spine {int((on['compartment'] == 'spine').sum()) if len(on) else 0}, "
        f"shaft {int((on['compartment'] == 'shaft').sum()) if len(on) else 0}, "
        f"detached head {int((on['compartment'] == 'detached').sum()) if len(on) else 0}); "
        f"{len(df) - len(on)} belong to other neurites",
        f"spines with >=1 {a.psd_name} punctum: {sp_['host_id'].nunique() if len(sp_) else 0} of {int(spine.max())}",
    ]
    for col in ("vs_random", "vs_whole_spine", "expected_vs_whole", "vs_rest", "vs_shaft"):
        for nm, sub in (("spine PSDs", sp_), ("all on-dendrite PSDs", on)):
            v, n = med(col, sub) if len(sub) else (np.nan, 0)
            lines.append(f"median {col} ({nm}): {v:.2f}  (n = {n})")
    if len(sp_) and sp_["vs_whole_spine"].notna().sum() >= 3:
        from scipy.stats import wilcoxon
        w = sp_["vs_whole_spine"].dropna()
        lines.append(f"spine PSDs vs whole spine: {(w > 1).sum()} of {len(w)} above 1; Wilcoxon on log ratio "
                     f"p = {wilcoxon(np.log(w)).pvalue:.3g} (n = PSDs on ONE dendrite)")
        pr = sp_[["vs_whole_spine", "expected_vs_whole"]].dropna()
        if len(pr) >= 3:
            lines.append(f"observed vs geometry-expected (paired, n = {len(pr)}): {(pr.iloc[:, 0] > pr.iloc[:, 1]).sum()} "
                         f"above expectation; Wilcoxon p = {wilcoxon(np.log(pr.iloc[:, 0] / pr.iloc[:, 1])).pvalue:.3g}")
    if len(sp_) and sp_["random_percentile"].notna().any():
        rp = sp_["random_percentile"].dropna()
        lines.append(f"spine PSDs brighter than >= 95% of their random placements: {(rp >= 95).sum()} of {len(rp)}")
    lines.append(f"Pearson r ({a.gfp_name} vs {a.psd_name}) inside the dendrite: {pear:.3f}")
    lines.append(f"channel registration check (phase correlation, PSD -> GFP): "
                 f"z {reg_um[0]:+.3f}, y {reg_um[1]:+.3f}, x {reg_um[2]:+.3f} µm (not applied)")
    print("\n".join(lines))
    with open(os.path.join(out, "PROCESSING_PARAMETERS.txt"), "w", encoding="utf-8") as f:
        f.write(f"{a.gfp_name} enrichment at the {a.psd_name} PSD, 3D  {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"script: {os.path.abspath(__file__)}\nsource: {a.stack}\nsegmentation: {seg}\n")
        f.write(f"GFP = channel {a.gfp_channel} ({gname}) labelled '{a.gfp_name}'; "
                f"PSD = channel {a.psd_channel} ({pname}) labelled '{a.psd_name}'\n")
        f.write(f"grid: isotropic {px:.5f} µm, {n_iso} planes (native {g_raw.shape[0]} x {dz:.3f} µm)\n")
        f.write(f"background (median > {a.bg_gap_um} µm from GFP): GFP {g_bg:.1f}, PSD {p_bg:.1f}\n")
        f.write(f"PSD thresholds (top-hat units): {thr}; shaft core GFP (bg-sub) {shaft_ref:.1f}\n")
        f.write(f"shift applied to PSD channel: {a.shift} µm\n\nRESULTS\n" + "\n".join(lines) + "\n\nparameters:\n")
        for k, v in sorted(vars(a).items()):
            f.write(f"  {k} = {v}\n")
        f.write("\nfiles:\n"
                "  *_psd_rin1_enrichment.csv : one row per punctum; columns explained in the script docstring\n"
                "  *_psd_labels_all.tif / _on_dendrite.tif : 16-bit, native planes; isotropic copy alongside\n"
                "  *_overview.png, *_enrichment.png, *_gallery.png, *_psd_vs_whole_spine.png\n"
                "\ncaveats:\n"
                "  - if the GFP protein is also the volume fill: a brighter PSD can mean binding OR a thicker spot.\n"
                "    vs_random controls for geometry within the same compartment; a soluble fill (or\n"
                "    free-GFP neurons imaged identically) is the proper control.\n"
                "  - axial chromatic offset between the 405-excited PSD channel and GFP shifts z;\n"
                "    see the registration check above.\n"
                "  - one dendrite, one image: n here is puncta, not cells or animals.\n")
    print("wrote", out)


def figures(base, G, P, plab, status, df, dend, shaft, spine, px, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    def n01(x, hi=99.8):
        l, h = np.percentile(x, [0.5, hi])
        return np.clip((x - l) / (h - l + 1e-9), 0, 1)
    g2, p2 = n01(G.max(0)), n01(P.max(0))
    rgb = np.dstack([p2, g2, p2])                      # GFP green, PSD magenta
    ys, xs = np.nonzero(dend.any(0))
    y0, y1 = max(0, ys.min() - 40), min(G.shape[1], ys.max() + 40)
    x0, x1 = max(0, xs.min() - 40), min(G.shape[2], xs.max() + 40)
    cols = {1: (1, 1, 1), 2: (0.3, 0.6, 1), 3: (0.5, 1, 0.5), 4: (0.45, 0.45, 0.45)}
    names = {1: "PSD on a spine", 2: "PSD on the shaft", 3: "PSD on a detached head",
             4: "other neurite (excluded)"}
    ov = rgb.copy()
    pm = plab.max(0)
    for k, c in cols.items():
        b = find_boundaries(np.isin(pm, np.flatnonzero(status == k)) & (pm > 0))
        ov[b] = c
    fig, ax = plt.subplots(1, 2, figsize=(11, 10))
    ax[0].imshow(rgb[y0:y1, x0:x1])
    ax[0].set_title(f"{a.gfp_name} (green) · {a.psd_name} (magenta), max over z", fontsize=10)
    ax[1].imshow(ov[y0:y1, x0:x1])
    for _, r in df[df["compartment"] == "spine"].iterrows():
        ax[1].text(r["x_px"] - x0 + 6, r["y_px"] - y0, str(int(r["psd_id"])), color="w", fontsize=7)
    import matplotlib.patches as mp
    ax[1].legend(handles=[mp.Patch(color=c, label=names[k]) for k, c in cols.items()],
                 loc="lower left", fontsize=7, framealpha=0.8)
    ax[1].set_title("PSD puncta outlined by where they sit", fontsize=10)
    for a_ in ax:
        a_.set_axis_off()
    bar = 5 / px
    ax[0].plot([10, 10 + bar], [y1 - y0 - 15] * 2, color="w", lw=3)
    ax[0].text(10, y1 - y0 - 25, "5 µm", color="w", fontsize=8)
    fig.tight_layout()
    fig.savefig(base + "_overview.png", dpi=170)
    plt.close(fig)

    on = df[df["compartment"].isin(["spine", "shaft", "detached"])]
    if len(on):
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), sharey=False)
        rng = np.random.default_rng(1)
        for a_, col, ttl in zip(ax, ("vs_random", "vs_rest", "vs_shaft"),
                                ("vs same-shape random placements\n(same compartment)",
                                 "vs rest of the same spine\n(or local shaft)",
                                 "vs dendritic shaft core")):
            for j, (kind, c) in enumerate((("spine", "#2a78d6"), ("shaft", "#eb6834"), ("detached", "#3aa35b"))):
                v = on.loc[on["compartment"] == kind, col].dropna().to_numpy()
                if not len(v):
                    continue
                a_.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, alpha=0.85, lw=0)
                a_.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color="k", lw=2)
                a_.text(j, np.max(v) * 1.08, f"n={len(v)}", ha="center", fontsize=8)
            a_.axhline(1, color="0.5", ls="--", lw=1)
            a_.set_xticks([0, 1, 2], ["spine", "shaft", "detached"])
            a_.set_title(ttl, fontsize=9)
            a_.set_yscale("log")
            a_.spines[["top", "right"]].set_visible(False)
        ax[0].set_ylabel(f"{a.gfp_name} in PSD ÷ reference (log)")
        fig.suptitle(f"{a.gfp_name} enrichment at {a.psd_name} puncta; 1 = no enrichment; bar = median",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(base + "_enrichment.png", dpi=170)
        plt.close(fig)

    sp = on[on["compartment"] == "spine"]
    if len(sp) and "vs_whole_spine" in sp and sp["vs_whole_spine"].notna().any():
        d = sp.dropna(subset=["vs_whole_spine"]).sort_values("host_id", kind="stable")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.4]))
        for _, r in d.iterrows():
            ax[0].plot([0, 1], [r["gfp_whole_spine"], r["gfp_psd"]], color="0.6", lw=1, zorder=1)
        ax[0].scatter(np.zeros(len(d)), d["gfp_whole_spine"], s=30, color="#7f7f7f", zorder=2)
        ax[0].scatter(np.ones(len(d)), d["gfp_psd"], s=30, color="#2a78d6", zorder=2)
        ax[0].set_xticks([0, 1], ["whole spine", f"{a.psd_name} PSD"])
        ax[0].set_xlim(-0.4, 1.4)
        ax[0].set_ylabel(f"mean {a.gfp_name} (background-subtracted)")
        ax[0].set_title("same spine, joined by a line", fontsize=9)
        x = np.arange(len(d))
        ax[1].bar(x - 0.18, d["vs_whole_spine"], 0.36, color="#2a78d6", label="observed: PSD ÷ whole spine")
        ax[1].bar(x + 0.18, d["expected_vs_whole"].fillna(0), 0.36, color="#bdbdbd",
                  label="expected from spine shape alone\n(random PSD-shaped placements ÷ whole spine)")
        for xi, (_, r) in zip(x, d.iterrows()):
            if np.isnan(r["expected_vs_whole"]):
                ax[1].text(xi + 0.18, 0.03, "n/a", ha="center", fontsize=6, rotation=90)
        ax[1].axhline(1, color="0.4", ls="--", lw=1)
        ax[1].set_xticks(x, [f"sp {int(h)}\nPSD {int(p)}" for h, p in zip(d["host_id"], d["psd_id"])], fontsize=7)
        ax[1].set_ylabel("ratio")
        ax[1].legend(fontsize=7, frameon=False, loc="upper left")
        ax[1].set_title("per spine; 1 = PSD as bright as the spine average", fontsize=9)
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{a.gfp_name} in the {a.psd_name} PSD compared with the whole spine "
                     f"(median ratio {d['vs_whole_spine'].median():.2f}, n = {len(d)} PSDs, one dendrite)", fontsize=10)
        fig.tight_layout()
        fig.savefig(base + "_psd_vs_whole_spine.png", dpi=170)
        plt.close(fig)

    if len(sp):
        nc = 6
        nr = int(np.ceil(len(sp) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(nc * 2.6, nr * 3.3))
        axs = np.atleast_2d(axs)
        for a_ in axs.ravel():
            a_.set_axis_off()
        h = int(1.4 / px)
        gl, gh = np.percentile(G[dend], [1, 99.5])
        pl_, ph = np.percentile(P[plab > 0], [1, 99.5]) if (plab > 0).any() else (0, 1)
        for j, (_, r) in enumerate(sp.iterrows()):
            cy, cx = int(r["y_px"]), int(r["x_px"])
            cs = (slice(None), slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
            def rgbv(g, p):
                g = np.clip((g - gl) / (gh - gl), 0, 1)
                p = np.clip((p - pl_) / (ph - pl_), 0, 1)
                return np.dstack([p, g, p])
            top = rgbv(G[cs].max(0), P[cs].max(0))
            side = rgbv(G[cs].max(1)[::-1], P[cs].max(1)[::-1])
            b = find_boundaries(plab[cs].max(0) == r["psd_id"])
            top[b] = 1
            pan = np.vstack([top, np.ones((3, top.shape[1], 3)), side])
            a_ = axs.ravel()[j]
            a_.imshow(pan)
            a_.set_title(f"PSD {int(r['psd_id'])} · spine {int(r['host_id'])}\n"
                         f"vs random {r['vs_random']:.2f}", fontsize=7)
        fig.suptitle(f"spine PSDs: top = max over z (white outline = PSD); below = side view (z up). "
                     f"{a.gfp_name} green, {a.psd_name} magenta, one display range for all", fontsize=8)
        fig.tight_layout()
        fig.savefig(base + "_gallery.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
