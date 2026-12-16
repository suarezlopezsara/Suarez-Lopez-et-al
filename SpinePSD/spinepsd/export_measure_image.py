#!/usr/bin/env python3
"""Write the exact GFP image that measure_psd.py measured, so every MFI in the
CSVs can be re-measured in Fiji with the _iso masks.

  isotropic/<stem>_EGFP_measure_iso.tif   float32, isotropic voxels (same grid as every _iso mask)
     = raw GFP channel, Gaussian sigma 0.7 px in-plane (not in z)
       -> linear z resampling to cubic voxels (to_iso)
       -> minus one background value for the stack: median of the voxels further than
          --bg-gap-um (1.0 um) from the GFP foreground mask
This is G in measure_psd.py (lines 173 and 194-198), rebuilt with the same functions.

Usage
  python export_measure_image.py <SpinePSD output folder> [--bg-gap-um 1.0]
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_spines import iso_planes, read_stack, save_stack, to_iso  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--bg-gap-um", type=float, default=1.0)
    a = ap.parse_args()
    _csv = os.path.join(a.root, "batch_channels.csv")
    ch = pd.read_csv(_csv)
    # each stack's folder sits next to batch_channels.csv (<construct>/<stack>); rebuilt here
    # because the stored "out" paths go stale when the analysis folder is moved
    ch["out"] = [os.path.join(os.path.dirname(os.path.abspath(_csv)), c, s)
                 for c, s in zip(ch["construct"], ch["stack"])]
    ch = ch[ch["status"].astype(str).str.startswith("ok")]
    for _, r in ch.iterrows():
        seg, stem = r["out"], r["stack"]
        g_raw, px, dz, gname = read_stack(r["source"], int(r["gfp_channel"]))
        n_iso, _ = iso_planes(g_raw.shape[0], px, dz)
        gfp = to_iso(ndi.gaussian_filter(g_raw, (0, 0.7, 0.7)), n_iso)
        fg = tifffile.imread(os.path.join(seg, "isotropic", f"{stem}_foreground_mask_iso.tif")) > 0
        far = ~ndi.binary_dilation(fg, iterations=max(1, int(a.bg_gap_um / px)))
        g_bg = float(np.median(gfp[far]))
        logged = float(re.search(r"GFP ([\d.\-]+), PSD",
                                 open(os.path.join(seg, "PSD_enrichment", "PROCESSING_PARAMETERS.txt"), encoding="utf-8").read()).group(1))
        G = (gfp - g_bg).astype(np.float32)
        save_stack(os.path.join(seg, "isotropic", f"{stem}_EGFP_measure_iso.tif"), G, px, px)
        print(f"{r['construct']:12s} {stem:20s} {G.shape}  background {g_bg:.2f} (logged {logged:.1f})"
              f"{'' if abs(g_bg - logged) < 0.051 else '  <-- MISMATCH'}")


if __name__ == "__main__":
    main()
