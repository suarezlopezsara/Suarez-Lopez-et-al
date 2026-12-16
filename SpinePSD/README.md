# SpinePSD

3D analysis of dendritic spines and their postsynaptic densities (PSDs) in confocal or
Airyscan z-stacks. SpinePSD finds the dendrite, its spines and the PSD puncta inside them,
and measures how much of a protein sits in the PSD compared with the whole spine.

**Main readout, per spine PSD**

```
enrichment = mean intensity of the measured channel in (PSD ∩ spine)
             ÷ mean intensity of the measured channel in the whole spine
```

1 = no enrichment; > 1 = the protein is concentrated at the PSD.

## Pipeline

| step | what happens | code |
|---|---|---|
| 1 | Channels are picked by **name** (fill, PSD, measured), so files with a different channel order are still read correctly | `pipeline.py` |
| 2 | Fill channel: each plane is smoothed (σ 1 px) and its background removed (opening, 1.5 µm); z is resampled to cubic voxels | `segment_spines.py` |
| 3 | Foreground by hysteresis threshold; the dendrite centre line is traced automatically (or drawn by hand) | `segment_spines.py` |
| 4 | A shaft is built around the centre line; bright pieces that stick out of it are spine candidates | `segment_spines.py` |
| 5 | Candidates are split (watershed) and kept as spines only if they pass size, height, extent and shape tests; each spine is trimmed to 50 % of its own peak | `segment_spines.py` |
| 6 | Each spine is split into head and neck and classed (mushroom, thin, stubby, filopodium) | `segment_spines.py` |
| 7 | PSD puncta are found in 3D (top-hat, hysteresis, watershed, trimmed to half maximum) and given to the spine, the shaft or nothing | `measure_psd.py` |
| 8 | Optional hand correction, saved as instructions and replayed on the automatic masks (cut / add outlines, missed-spine points, a left-out piece of dendrite, narrower shaft) | `curation.py` |
| 9 | Measured channel smoothed in-plane (σ 0.7 px), resampled to the same voxels, minus the stack's background (median > 1 µm from the GFP); enrichment per spine PSD; one PSD per spine (the largest, at least half inside the spine) | `measure_psd.py`, `summarize.py` |
| 10 | Statistics: neuron = unit (median of its PSDs), geometric mean ± 95 % CI per condition, Welch t on ln(neuron values) vs control, Holm correction | `summarize.py` |

Each step in more detail, with its settings: [docs/METHOD.md](docs/METHOD.md).

## Install

Needs an internet connection (Python and the packages are about 1 GB) and ~3 GB of disk space.
No GPU is needed. A setup script does everything; the manual steps are below it.

### macOS

1. Double-click `install_mac.command` in Finder.
   If macOS says it cannot verify the developer, right-click the file, choose **Open**, then **Open**.
2. The script:
   - looks for Python 3.13 (the `python3` that comes with macOS is too old);
   - if Python 3.13 is missing, installs it with Homebrew if Homebrew is installed, otherwise with
     the official python.org installer (asks for your Mac password once);
   - creates the environment folder `env` next to the script;
   - installs the packages in `requirements.txt`;
   - checks that SpinePSD loads and prints **Done**.
3. Start SpinePSD by double-clicking `run_gui.command`.

Optional 3D renders and movies: run `./install_mac.command --render` in Terminal, and install
ffmpeg (`brew install ffmpeg`).

By hand:

```bash
python3.13 -m venv env
env/bin/python -m pip install -r requirements.txt
env/bin/python -m pip install -r requirements-render.txt   # optional, 3D renders and movies
```

### Windows

1. Double-click `install_windows.bat` in Explorer.
   If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.
2. The script:
   - looks for Python 3.13;
   - if it is missing, installs it for your user only (no administrator rights), with `winget` if
     available, otherwise with the official python.org installer;
   - creates the environment folder `env` next to the script;
   - installs the packages in `requirements.txt`;
   - checks that SpinePSD loads and prints **Done**.
3. Start SpinePSD by double-clicking `run_gui.bat`.

Optional 3D renders and movies: run `install_windows.bat -Render` in a Command Prompt in this
folder, and install ffmpeg (`winget install ffmpeg`).

By hand (Python 3.13 64-bit from python.org first):

```bat
py -3.13 -m venv env
env\Scripts\python -m pip install -r requirements.txt
REM optional, 3D renders and movies:
env\Scripts\python -m pip install -r requirements-render.txt
```

On Windows, write `env\Scripts\python` wherever `env/bin/python` appears below.

Reads CZI, TIFF / OME-TIFF, LIF and ND2.

## Use

**GUI** (napari): double-click `run_gui.command` (macOS) or `run_gui.bat` (Windows), or `env/bin/python spinepsd/gui.py`.
Tabs: 1 Data, 2 Channels, 3 Parameters, 4 Check (one stack in 2D/3D, hand correction), 5 Run (all stacks + statistics).
The GUI opens with an empty project; reopen a saved one with tab 3 → **Load settings…** (choose its
`spinepsd_config.json`), or start it with the config: `env/bin/python spinepsd/gui.py <output>/spinepsd_config.json`.

**Command line**

```bash
env/bin/python spinepsd/pipeline.py scan <dataset folder> > config.json   # starter config
env/bin/python spinepsd/pipeline.py run  config.json                       # all stacks + statistics
```

Dataset layout: `<dataset>/<condition>/<image files>`; the neuron is read from the file name
(`neuron_regex`, default `(Neuron\d+)`), so several stacks of one neuron are pooled.
The source folder is never written to.

## Outputs

Per stack, in `<output>/<condition>/<stack>/`:
spine, head, neck, shaft and PSD masks (16-bit label TIFFs, native and isotropic),
`*_spines_3d.csv` (per spine) and `*_psd_rin1_enrichment.csv` (per PSD), plus the exact
image that was measured, so every value can be re-measured in Fiji from the masks.

For the dataset, in `<output>/Results/`: an Excel workbook, per-neuron and per-PSD tables,
statistics, SuperPlots and Prism-ready CSVs.

## Reproducing the paper

`examples/paper_settings.json` holds the settings used in the paper, copied from the config
of the final analysis. Copy its blocks (channel roles, control, `spine`, `psd`, `count`,
`curation`, ...) into a config made with `scan`, then `run`. Hand corrections
are stored per stack as `curation_outlines.json` and are applied automatically.

SpinePSD was used for all spine and PSD measurements in the paper. Every spine segmentation
was checked by eye and corrected by hand where needed, and every PSD intensity was measured
again in Fiji from the exported masks (`export_masks.py`, `export_measure_image.py`): the two
agree within rounding for all 623 spine PSDs. Installation and analysis were tested on macOS
(Apple silicon) and Windows 11.

## Code

```
spinepsd/
  pipeline.py           scan, per-stack run, re-measure after hand correction (GUI and CLI share it)
  gui.py                napari GUI
  segment_spines.py     dendrite, shaft, spines, head/neck
  measure_psd.py        PSD puncta, assignment, intensities
  curation.py           replayable hand correction   (curation_rules.py: helpers)
  marking_sheet.py      mark spines on a printed/drawn sheet and import the marks
  summarize.py          neurons, conditions, statistics, figures, workbook
  export_masks.py, export_measure_image.py   masks + measured image for a Fiji check
  render_3d.py          3D stills and movie (optional)
  stack_io.py           CZI / TIFF / LIF / ND2 reading
```

## Acknowledgements

SpinePSD was developed for the analysis of RIN1 at the postsynaptic density in
Suárez-López et al., *Loss of RIN1 decouples dendritic spine structure from synaptic strength
and impairs hippocampal long-term depression* (preprint, doi:10.21203/rs.3.rs-10675721/v1).

SpinePSD is built on open-source software: NumPy, SciPy, scikit-image, pandas, statsmodels,
matplotlib, skan, napari, tifffile, roifile, aicspylibczi, czifile, readlif, nd2, openpyxl,
Pillow and Qt (PyQt6, QtPy); the optional 3D renders use PyVista and VTK.

Parts of the code and documentation were written with the help of an AI coding assistant
(Claude Code with Opus 5.5, Anthropic). Prabin Bawali designed the analysis, reviewed the code and is
responsible for it.

## Citation and licence

See `CITATION.cff`. Released under the MIT licence (`LICENSE`).
