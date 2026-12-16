#!/usr/bin/env python3
"""Write the Shank2 PSD masks for PSDs on SPINES only, per stack, beside the existing
PSD_enrichment/ outputs of measure_psd.py. Nothing is re-detected: the labels are
taken from <stem>_psd_labels_on_dendrite_iso.tif and kept only where the enrichment CSV says
compartment == "spine".

Two masks, each as 16-bit labels (label = psd_id in the CSV), isotropic + native planes:
  <stem>_psd_labels_on_spine[_iso].tif   whole Shank2 punctum (what the 3D render draws)
  <stem>_psd_in_spine_labels[_iso].tif   punctum ∩ its host spine (the voxels whose GFP
                                          is gfp_psd, i.e. what was measured)
plus <stem>_psd_on_spine_masks.csv (per PSD: host spine, voxel counts, volumes, measured or not).

The punctum ∩ spine mask is checked against the CSV: its voxel count must equal
frac_spine_vol_in_psd × spine voxels for every measured PSD.

Usage
  python export_masks.py <SpinePSD output folder>
"""
import os
import sys

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_spines import save_stack  # noqa: E402


def px_um(path):
    with tifffile.TiffFile(path) as t:
        num, den = t.pages[0].tags["XResolution"].value
        ij = t.imagej_metadata or {}
    return den / num, ij.get("spacing")


def main():
    root = sys.argv[1]
    _csv = os.path.join(root, "batch_channels.csv")
    ch = pd.read_csv(_csv)
    # each stack's folder sits next to batch_channels.csv (<construct>/<stack>); rebuilt here
    # because the stored "out" paths go stale when the analysis folder is moved
    ch["out"] = [os.path.join(os.path.dirname(os.path.abspath(_csv)), c, s)
                 for c, s in zip(ch["construct"], ch["stack"])]
    ch = ch[ch["status"].astype(str).str.startswith("ok")]
    summary = []
    for _, r in ch.iterrows():
        seg, stem = r["out"], r["stack"]
        pe = os.path.join(seg, "PSD_enrichment")
        df = pd.read_csv(os.path.join(pe, f"{stem}_psd_rin1_enrichment.csv"))
        sp = df[df["compartment"] == "spine"].copy()
        plab = tifffile.imread(os.path.join(pe, f"{stem}_psd_labels_on_dendrite_iso.tif"))
        spine = tifffile.imread(os.path.join(seg, "isotropic", f"{stem}_spine_labels_iso.tif"))
        native_ref = os.path.join(pe, f"{stem}_psd_labels_on_dendrite.tif")
        n_nat = tifffile.imread(native_ref).shape[0]
        px, dz = px_um(native_ref)
        zf = (plab.shape[0] - 1) / (n_nat - 1)
        idx = np.round(np.arange(n_nat) * zf).astype(int)       # same sampling as the enrichment script

        whole = np.zeros_like(plab, dtype=np.uint16)
        inner = np.zeros_like(plab, dtype=np.uint16)
        rows, bad = [], 0
        for _, p in sp.iterrows():
            pid, hid = int(p["psd_id"]), int(float(p["host_id"]))
            M = plab == pid
            Mh = M & (spine == hid)
            whole[M] = pid
            inner[Mh] = pid
            n_spine = int((spine == hid).sum())
            measured = pd.notna(p.get("vs_whole_spine"))
            if measured:
                expect = p["frac_spine_vol_in_psd"] * n_spine
                if abs(Mh.sum() - expect) > max(1.0, 0.0006 * n_spine):   # CSV rounds the fraction to 3 dp
                    bad += 1
            rows.append(dict(psd_id=pid, host_spine_id=hid, measured=bool(measured),
                             voxels_punctum=int(M.sum()), voxels_in_spine=int(Mh.sum()),
                             frac_punctum_in_spine=round(float(Mh.sum() / max(1, M.sum())), 3),
                             volume_punctum_um3=round(float(M.sum()) * px ** 3, 4),
                             volume_in_spine_um3=round(float(Mh.sum()) * px ** 3, 4),
                             spine_volume_um3=round(n_spine * px ** 3, 4),
                             vs_whole_spine=p.get("vs_whole_spine")))

        base = os.path.join(pe, stem)
        save_stack(base + "_psd_labels_on_spine_iso.tif", whole, px, px)
        save_stack(base + "_psd_in_spine_labels_iso.tif", inner, px, px)
        save_stack(base + "_psd_labels_on_spine.tif", whole[idx], px, dz)
        save_stack(base + "_psd_in_spine_labels.tif", inner[idx], px, dz)
        pd.DataFrame(rows).to_csv(base + "_psd_on_spine_masks.csv", index=False, lineterminator="\n")

        n_lab = len(np.unique(whole)) - 1
        summary.append(dict(construct=r["construct"], stack=stem, psd_on_spines=len(sp),
                            labels_written=n_lab, measured=int(sum(x["measured"] for x in rows)),
                            check_failures=bad))
        print(f"{r['construct']:12s} {stem:20s} PSDs on spines {len(sp):3d}  labels {n_lab:3d}  "
              f"check failures {bad}")
    s = pd.DataFrame(summary)
    print("total", int(s["psd_on_spines"].sum()), "labels", int(s["labels_written"].sum()),
          "failures", int(s["check_failures"].sum()))


if __name__ == "__main__":
    main()
