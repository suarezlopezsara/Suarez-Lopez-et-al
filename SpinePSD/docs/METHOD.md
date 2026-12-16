# Method

All arrays are (z, y, x); z is resampled to cubic voxels first.

## 1 · Dendrite, shaft and search shell

The fill channel is smoothed (Gaussian σ 1 px), its background removed (grey opening,
1.5 µm disk) and thresholded by hysteresis. The dendrite centre line is the straightest path
through the skeleton of the largest object (or a line drawn by hand). The shaft is an
elliptical tube around it, with its own radius on each side; spines are searched for only in
a shell of 3.5 µm around the shaft.

## 2 · From candidates to spines

Voxels above a local floor (0.4 × the shaft's median brightness) that stick out of the shaft
are grown back from cores at least 0.15 µm high, split by watershed, and kept as spines only
if they touch the shaft and pass five tests: large enough (≥ 0.01 µm³), not a rim of the
shaft, not reaching the edge of the search shell, not spanning > 2.5 µm along the dendrite,
and not a flat crescent (height ≥ 0.4 × base length).

## 3 · PSD puncta and where they belong

PSD puncta are found in 3D (top-hat, hysteresis, watershed, each punctum trimmed to its own
half maximum). Each punctum is given to the spine it overlaps (≥ 25 % of its voxels), else to
the shaft, else to nothing. One PSD per spine is read out: the largest one with at least half
of its voxels inside the spine.

## 4 · The measurement

The measured channel is prepared separately from the fill channel: the raw planes are
smoothed in-plane only (Gaussian σ 0.7 px, no smoothing along z), resampled to the same cubic
voxels by linear interpolation in z, and a single background value per stack is subtracted —
the median of all voxels more than 1 µm (`bg_gap_um`) from the GFP foreground. No grey
opening is applied to it, so intensities stay proportional to the raw signal.

For each spine PSD, the mean of this image inside PSD ∩ spine is divided by its mean in the
whole spine. The exact image measured
and every mask are written out, so the numbers can be re-measured in Fiji.

## 5 · Counting rules and statistics

Spines near the image edge can be left out (`edge_um`), and a stability check re-runs the
segmentation four times with slightly changed settings to flag spines that are not found
reliably. Hand corrections (cut / add outlines, missed-spine points, a left-out piece of
another dendrite, a narrower shaft) are saved as instructions and replayed on the automatic
masks, so every curated result can be rebuilt.

Statistics treat the **neuron** as the unit: each neuron's value is the median of its spine
PSDs (at least `min_psds`). Each condition is shown as the geometric mean of its neurons with
a 95 % CI, and compared with the control by Welch's t-test on ln(neuron values), with Holm
correction across conditions.
