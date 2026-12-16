#!/usr/bin/env python3
"""SpinePSD pipeline core: dataset scan, channel roles, per-stack analysis, curation re-measure.

Everything the GUI does goes through this module, and the same module runs from the command
line, so a GUI run and a scripted run cannot disagree:

    python spinepsd/pipeline.py run  <config.json>
    python spinepsd/pipeline.py scan <dataset folder>   (prints a starter config)

The analysis itself is done by the scripts in this folder (called as subprocesses):
  segment_spines.py   fill channel  -> shaft, spines, head/neck, isotropic masks
  measure_psd.py   PSD channel   -> PSD puncta, host compartment, and the measured
                             channel's MFI in PSD and whole spine; run once per measured channel
  export_masks.py / export_measure_image.py -> measurement masks + image (Fiji check)
  summarize.py               neurons -> conditions -> statistics, figures, workbook

Dataset layout: <dataset>/<condition>/<image files>. A file may hold several images
(multi-position LIF/ND2/CZI); each becomes its own stack. Outputs: <output>/<condition>/<stack>/.
Source folders are never written to.
"""
import copy
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = HERE                                        # every analysis script sits next to this one
# Every analysis script runs as a child process and writes µ, ÷, ≥ to its log; on Windows the
# default text encoding is not UTF-8, so children are started in UTF-8 mode.
os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, HERE)
import stack_io  # noqa: E402
import curation as CS  # noqa: E402

VERSION = "1.2"

# ----------------------------------------------------------------- parameters
# (key, default, type, label, help, basic?) - key = the script's argparse dest.
# Defaults = the settings used in the paper (tight spine masks, see TIGHT_KEYS). n_random is 0:
# the random-placement null is not part of the readout and is the slowest part of the PSD step.
SPINE_PARAMS = [
    ("local_rel", 0.4, float, "Spine brightness floor (× shaft)",
     "spine voxels must be at least this × the shaft's median brightness; raise in dense neuropil", True),
    ("min_height_um", 0.3, float, "Min. spine height (µm)", "pieces lower than this above the shaft are not spines", True),
    ("max_along_um", 2.5, float, "Max. extent along dendrite (µm)", "longer pieces are shaft bulges, not spines", True),
    ("shell_um", 3.5, float, "Search shell around shaft (µm)", "spines must lie within this distance of the shaft", True),
    ("min_spine_um3", 0.01, float, "Min. spine volume (µm³)", "", True),
    ("trim_rel", 0.5, float, "Trim spine to (× its own peak)",
     "each spine keeps only voxels at least this × the peak brightness at the same distance from the shaft; "
     "this is what stops masks running into haze. 0 = off (original masks)", True),
    ("shaft_reclaim_rel", 1.5, float, "Free bright heads from shaft (× shaft)",
     "voxels in the outer part of the shaft band this much brighter than the local shaft go back to the spine "
     "search, so a bright head is not cut off. 0 = off (original masks)", True),
    ("resplit_h", 0.1, float, "Second split, long pieces (h)",
     "pieces longer than the max. extent along the dendrite are split again at this finer depth, "
     "so two neighbours can be told apart. 0 = off (original masks)", True),
    ("max_spine_um3", 1.0, float, "Max. spine volume (µm³)",
     "larger pieces are rejected as neurite or haze. 0 = off (original masks)", True),
    ("trim_band_um", 0.12, float, "Trim band width (µm)", "distance bands used by the trim", False),
    ("reclaim_outer", 0.5, float, "Outer shaft fraction for head rescue",
     "only this outer fraction of the shaft radius can be given back to spines", False),
    ("axis_mode", "straightest", str, "Dendrite axis rule", "straightest: keep going straight through junctions; branch: longest branch", True),
    ("axis_snap_um", 1.0, float, "Snap drawn dendrite (µm)",
     "a hand-drawn dendrite line is moved onto the brightest ridge within this distance (0 = use it as drawn)", True),
    ("mushroom_um", 0.6, float, "Mushroom head width (µm)", "a distinct head at least this wide = mushroom", True),
    ("sigma_px", 1.0, float, "Gaussian σ (px)", "", False),
    ("bg_radius_um", 1.5, float, "Background radius (µm)", "rolling-ball/top-hat radius per plane", False),
    ("k_low", 4.0, float, "Hysteresis k (low)", "", False),
    ("low_rel", 0.08, float, "Low threshold (× seed)", "", False),
    ("high_scale", 1.0, float, "High threshold scale", "", False),
    ("min_obj_um3", 0.02, float, "Min. object (µm³)", "", False),
    ("axis_open_um", 0.35, float, "Axis opening (µm)", "", False),
    ("prune_um", 3.0, float, "Skeleton prune (µm)", "", False),
    ("axis_max_turn", 50.0, float, "Axis max turn (°)", "", False),
    ("axis_dir_um", 2.0, float, "Axis direction window (µm)", "", False),
    ("centreline_sigma_um", 1.0, float, "Centreline smoothing (µm)", "", False),
    ("radius_window_um", 2.0, float, "Shaft radius window (µm)", "", False),
    ("shaft_pct", 25.0, float, "Shaft width percentile", "", False),
    ("shaft_cap", 1.25, float, "Shaft width cap (× median)", "", False),
    ("shaft_margin_px", 1.0, float, "Shaft margin (px)", "", False),
    ("core_height_um", 0.15, float, "Spine core height (µm)", "", False),
    ("footprint_px", 2.0, float, "Spine footprint (px)", "", False),
    ("crescent_ratio", 0.4, float, "Crescent ratio", "", False),
    ("max_crescent_um", 0.6, float, "Crescent max height (µm)", "", False),
    ("detached_gap_um", 1.0, float, "Detached-head gap (µm)", "", False),
    ("detached_max_um", 1.5, float, "Detached-head max size (µm)", "", False),
    ("split_h", 0.2, float, "Spine split h", "watershed depth that splits touching spines", False),
    ("min_neck_um", 0.15, float, "Min. neck length (µm)", "", False),
    ("min_ratio", 1.2, float, "Head/neck width ratio", "", False),
    ("stubby_lw", 1.0, float, "Stubby length/width", "", False),
    ("filopodium_um", 2.0, float, "Filopodium length (µm)", "", False),
]
PSD_PARAMS = [
    ("psd_tophat_um", 0.6, float, "PSD top-hat radius (µm)", "removes background larger than a PSD", True),
    ("psd_low_rel", 0.5, float, "PSD low threshold (× high)", "", True),
    ("psd_trim_rel", 0.5, float, "Trim punctum to (× its peak)", "0.5 = half maximum; 0 = no trim", True),
    ("min_psd_um3", 0.005, float, "Min. PSD volume (µm³)", "", True),
    ("min_overlap", 0.25, float, "Min. overlap with dendrite", "fraction of the punctum that must touch the dendrite", True),
    ("shift", "0,0,0", str, "PSD channel shift z,y,x (µm)", "chromatic correction, from beads", True),
    ("psd_sigma_px", 1.0, float, "PSD Gaussian σ (px)", "", False),
    ("psd_high_scale", 1.0, float, "PSD high threshold scale", "", False),
    ("split_h", 0.2, float, "PSD split h", "", False),
    ("split_ref", "otsu", str, "PSD split reference", "otsu or region", False),
    ("bg_gap_um", 1.0, float, "Background gap (µm)", "background = voxels this far from the fill", False),
    ("local_um", 1.5, float, "Shaft PSD local radius (µm)", "", False),
    ("sphere_um", 0.25, float, "Fixed sphere radius (µm)", "sensitivity readout", False),
    ("n_random", 0, int, "Random placements (0 = off)", "shape null; slow; not part of the main readout", False),
    ("seed", 0, int, "Random seed", "", False),
]


# Counting rules: not segmentation flags. edge_um is applied in the summary; the stability
# check is a set of extra quick segmentation runs (spine labels only) compared with the main one.
COUNT_PARAMS = [
    ("edge_um", 2.0, float, "Ignore spines near the image edge (µm)",
     "spines whose centre lies within this distance of the image's x/y border are left out of the counts and the "
     "enrichment (and so are their PSDs); the dendrite length is counted only inside the same margin. "
     "0 = off", True),
    ("stability", True, bool, "Stability check (4 extra quick runs per stack)",
     "re-finds the spines with the brightness floor -/+5% and with the dendrite line moved -/+0.1 µm sideways; "
     "a spine not found in most re-runs is flagged 'unstable', and a piece found in most re-runs but not in the "
     "main run is listed as 'possibly missed'. Both are shown in tab 4 to check by hand. Adds ~1.5 min per stack", True),
    ("stable_frac", 0.75, float, "Stable if found in ≥ this fraction of re-runs", "", False),
    ("perturb_floor", 0.05, float, "Re-run brightness-floor change (± fraction)", "", False),
    ("perturb_axis_um", 0.1, float, "Re-run dendrite shift (± µm)", "", False),
    ("one_psd_per_spine", False, bool, "One PSD per spine",
     "a spine with several PSDs counts once: its largest PSD, and only if at least half of that PSD lies inside "
     "the spine. Off = every PSD on a spine counts", True),
]
# Hand curation that is applied after the automatic segmentation (curation.py). The outlines
# themselves are drawn in tab 4 and saved per stack in curation_outlines.json.
CURATION_PARAMS = [
    ("narrow_shaft", "off", str, "Narrow the shaft",
     "off | base_empty | base_to_spine. Cuts the shaft back to where the measured image falls below the edge "
     "level (× its peak on the dendrite axis). base_empty: the freed band belongs to neither spine nor shaft "
     ". base_to_spine: freed voxels beneath a spine's own base join it", True),
    ("shaft_rel", 0.5, float, "Narrow shaft: edge level (× axis peak)",
     "Where the narrowed shaft ends, as a fraction of the GFP peak on the dendrite axis. 0.5 = tight shaft; "
     "0.15 = thicker shaft that most spines touch (used in the paper). Only used when 'Narrow the shaft' is not off.", True),
    ("min_add_um3", 0.005, float, "Smallest added spine (µm³)", "an 'add' outline giving less than this adds nothing", False),
]
# Tight masks. All off = the original (untrimmed) masks, voxel for voxel.
ORIGINAL_MASKS = dict(trim_rel=0.0, shaft_reclaim_rel=0.0, resplit_h=0.0, max_spine_um3=0.0)
TIGHT_KEYS = tuple(ORIGINAL_MASKS) + ("trim_band_um", "reclaim_outer")
STAB_IOU = 0.3            # a re-run spine is 'the same spine' if it overlaps this much (intersection over union)


def defaults(spec):
    return {k: d for k, d, *_ in spec}


PAPER_PRESET = dict(
    fill=dict(match=["EGFP"], name="GFP"),
    psd=dict(match=["DAPI", "AF633", "AF635", "AF6472", "AF647"], name="Shank2"),
    measure=[dict(match=["EGFP"], name="GFP")],
)


def new_config(dataset, output=None):
    return dict(
        version=VERSION, dataset=dataset, output=output or os.path.join(dataset, "Analysis_SpinePSD"),
        roles=copy.deepcopy(PAPER_PRESET), control=None, condition_strip="",
        neuron_regex=r"(Neuron\d+)", min_psds=3, skip_raw_airyscan=True,
        spine=defaults(SPINE_PARAMS), psd=defaults(PSD_PARAMS), count=defaults(COUNT_PARAMS),
        curation=defaults(CURATION_PARAMS), voxel_override={},
        files=[], render=False, require_drawn=False, python=sys.executable)


# ------------------------------------------------------------------ scanning


def condition_label(folder, strip):
    s = re.sub(strip, "", folder).strip() if strip else folder
    return s or folder


def neuron_of(label, regex):
    if regex:
        m = re.search(regex, label)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    return label


def resolve(names, match):
    """First channel whose name starts with (or equals) one of the patterns, in pattern order.
    A pattern 'C2' or '#2' picks channel index 2 directly."""
    for pat in match:
        m = re.fullmatch(r"[C#](\d+)", pat.strip())
        if m and int(m.group(1)) < len(names):
            return int(m.group(1))
        for i, n in enumerate(names):
            if (n or "").lower().startswith(pat.strip().lower()):
                return i
    return None


def scan(cfg):
    """Fill cfg['files'] from the dataset folder, keeping manual edits of known stacks."""
    root, out = cfg["dataset"], os.path.abspath(cfg["output"])
    old = {(f["path"], f["series"]): f for f in cfg.get("files", [])}
    files = []
    # images directly in the dataset folder = one condition (folder "."), named after the dataset
    subdirs = ["."] + [d for d in sorted(os.listdir(root))
                       if os.path.isdir(os.path.join(root, d)) and not d.startswith((".", "_"))
                       and os.path.abspath(os.path.join(root, d)) != out
                       and not d.lower().startswith(("analysis", "output", "spine_segmentation"))]
    for d in subdirs:
        p = os.path.join(root, d)
        for fp in sorted(glob.glob(os.path.join(p, "*"))):
            if not os.path.isfile(fp):
                continue
            b = os.path.basename(fp)
            if b.startswith(("._", ".")) or not b.lower().endswith(stack_io.FORMATS) or b.endswith(".json"):
                continue
            try:
                imgs = stack_io.list_images(fp)
            except Exception as e:  # noqa: BLE001
                files.append(dict(path=fp, series=0, folder=d, stack=stack_io.stem_of(fp), include=False,
                                  note=f"unreadable: {e}"))
                continue
            for im in imgs:
                key = (fp, im["series"])
                if key in old:
                    files.append(old[key])
                    continue
                files.append(dict(path=fp, series=im["series"], folder=d, stack=im["label"], include=True,
                                  note="", channels=None))
    cfg["files"] = files
    refresh(cfg)
    return cfg


def refresh(cfg):
    """(Re)derive condition, neuron, metadata and resolved channels for every file."""
    for f in cfg["files"]:
        folder = os.path.basename(os.path.normpath(cfg["dataset"])) if f["folder"] == "." else f["folder"]
        f["condition"] = condition_label(folder, cfg.get("condition_strip"))
        f["neuron"] = neuron_of(f["stack"], cfg.get("neuron_regex"))
        if f.get("note", "").startswith("unreadable"):
            continue
        try:
            d = stack_io.describe(f["path"], f["series"])
        except Exception as e:  # noqa: BLE001
            f["note"], f["include"] = f"unreadable: {e}", False
            continue
        vo = cfg.get("voxel_override", {}).get(f["path"])
        f["names"] = d["channel_names"]
        f["shape"] = list(d["shape"])
        f["px"] = (vo or {}).get("px", d["px"])
        f["dz"] = (vo or {}).get("dz", d["dz"])
        f["raw_airyscan"] = bool(d["raw_airyscan"])
        auto = dict(fill=resolve(d["channel_names"], cfg["roles"]["fill"]["match"]),
                    psd=resolve(d["channel_names"], cfg["roles"]["psd"]["match"]),
                    measure=[resolve(d["channel_names"], m["match"]) for m in cfg["roles"]["measure"]])
        man = f.get("manual_channels") or {}
        f["channels"] = dict(fill=man.get("fill", auto["fill"]), psd=man.get("psd", auto["psd"]),
                             measure=man.get("measure", auto["measure"]))
        f["problem"] = problem(cfg, f)
    return cfg


def problem(cfg, f):
    ch = f.get("channels") or {}
    if f.get("raw_airyscan") and cfg.get("skip_raw_airyscan", True):
        return "raw Airyscan (not processed)"
    if ch.get("fill") is None:
        return "fill channel not found"
    if ch.get("psd") is None:
        return "PSD channel not found"
    if any(m is None for m in ch.get("measure", [])):
        return "a measured channel not found"
    if ch["psd"] == ch["fill"]:
        return "PSD channel = fill channel"
    if not f.get("px") or not f.get("dz"):
        return "voxel size unknown"
    if f.get("shape") and f["shape"][0] < 3:
        return "not a z-stack"
    if cfg.get("require_drawn") and not f.get("axis_path"):
        return "no dendrite drawn (tab 4)"
    return ""


# ------------------------------------------------------------------ running


def flags(params, spec):
    out = []
    for k, d, typ, *_ in spec:
        v = params.get(k, d)
        out += ["--" + k.replace("_", "-"), str(v)]
    return out


def measure_dirs(cfg):
    """Output sub-folder per measured channel; the first is PSD_enrichment."""
    out = []
    for i, m in enumerate(cfg["roles"]["measure"]):
        out.append("PSD_enrichment" if i == 0 else "PSD_enrichment__" + re.sub(r"[^A-Za-z0-9]+", "_", m["name"]))
    return out


def stack_dir(cfg, f):
    return os.path.join(cfg["output"], f["folder"], f["stack"])


def prepared_input(cfg, f):
    """CZI with one scene is read directly. Everything else is
    exported once to an ImageJ TIFF + sidecar under <output>/_inputs/."""
    if f["path"].lower().endswith(".czi") and stack_io.describe(f["path"])["n_series"] <= 1 \
            and f["path"] not in cfg.get("voxel_override", {}):
        return f["path"]
    t = os.path.join(cfg["output"], "_inputs", f["folder"], f["stack"] + ".tif")
    if not os.path.exists(t):
        stack_io.export_tiff(f["path"], f["series"], t, px=f["px"], dz=f["dz"], names=f["names"])
    return t


def tight_masks_on(spine):
    return any(spine.get(k) for k in ORIGINAL_MASKS)


def params_hash(cfg, f):
    # with tight masks off the hash matches the one written before these settings existed,
    # so an older project's finished stacks are not re-run
    spine = cfg["spine"] if tight_masks_on(cfg["spine"]) else \
        {k: v for k, v in cfg["spine"].items() if k not in TIGHT_KEYS}
    blob = json.dumps(dict(spine=spine, psd=cfg["psd"], ch=f["channels"],
                           m=[m["name"] for m in cfg["roles"]["measure"]], px=f["px"], dz=f["dz"],
                           axis=f.get("axis_path")),
                      sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def labels_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()[:16]


def stability_settings(cfg):
    c = cfg["count"]
    return dict(floor=c["perturb_floor"], axis_um=c["perturb_axis_um"], iou=STAB_IOU,
                spine=hashlib.sha1(json.dumps(cfg["spine"], sort_keys=True).encode()).hexdigest()[:12])


def stability_current(cfg, seg, stem):
    """True if the stability check exists for exactly the current spine labels and settings."""
    j = os.path.join(seg, "stability", "stability.json")
    lab = os.path.join(seg, "isotropic", f"{stem}_spine_labels_iso.tif")
    if not (os.path.exists(j) and os.path.exists(lab)
            and os.path.exists(os.path.join(seg, f"{stem}_spine_stability.csv"))):
        return False
    d = json.load(open(j, encoding="utf-8"))
    return d.get("settings") == stability_settings(cfg) and d.get("labels_sha1") == labels_sha(lab)


def compare_spine_runs(main, runs, iou=STAB_IOU):
    """main, runs: isotropic spine label images. Returns {main spine id: number of runs in which
    a spine overlapping it with IoU >= iou was found} and a voxel count map of re-run pieces that
    match no main spine (and are not mostly inside one, i.e. not just a differently split piece)."""
    import numpy as np
    ids, sa = np.unique(main[main > 0], return_counts=True)
    size_a = dict(zip(ids.tolist(), sa.tolist()))
    found = {int(i): 0 for i in ids}
    cnt = np.zeros(main.shape, np.uint8)
    for lab in runs:
        m = (main > 0) | (lab > 0)
        key, n = np.unique(main[m].astype(np.int64) * 65536 + lab[m].astype(np.int64), return_counts=True)
        ka, kb = (key // 65536).tolist(), (key % 65536).tolist()
        idb, sb = np.unique(lab[lab > 0], return_counts=True)
        size_b = dict(zip(idb.tolist(), sb.tolist()))
        best_a, best_b, in_main = {}, {}, {}
        for x, y, k in zip(ka, kb, n.tolist()):
            if x and y:
                j = k / (size_a[x] + size_b[y] - k)
                best_a[x] = max(best_a.get(x, 0), j)
                best_b[y] = max(best_b.get(y, 0), j)
                in_main[y] = in_main.get(y, 0) + k
        for x in found:
            found[x] += best_a.get(x, 0) >= iou
        new = [y for y in size_b if best_b.get(y, 0) < iou and in_main.get(y, 0) / size_b[y] < 0.25]
        if new:
            cnt += np.isin(lab, new)
    return found, cnt


class Runner:
    """Runs stacks one by one; log(str) and progress(i, n, label) callbacks; cancel() stops
    after killing the current subprocess."""

    def __init__(self, cfg, log=print, progress=None):
        self.cfg, self.log, self.progress = cfg, log, progress or (lambda *a: None)
        self._proc = None
        self._procs = []
        self._stop = False

    def cancel(self):
        self._stop = True
        for p in [self._proc] + self._procs:
            if p and p.poll() is None:
                p.kill()

    def _call(self, cmd, logf):
        self.log("  $ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd[:3]) + " ...")
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(f"\n$ {' '.join(map(str, cmd))}\n")
            fh.flush()
            self._proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=SCRIPTS)
            rc = self._proc.wait()
        self._proc = None
        return rc

    def run_stack(self, f, redo=False, segment=True):
        cfg = self.cfg
        seg = stack_dir(cfg, f)
        os.makedirs(seg, exist_ok=True)
        stem = stack_io.stem_of(prepared_input(cfg, f))
        dirs = measure_dirs(cfg)
        h = params_hash(cfg, f)
        stamp = os.path.join(seg, "spinepsd_run.json")
        logf = os.path.join(seg, "spinepsd_run.log")
        outl = CS.has_edits(CS.load(seg))
        ph = CS.post_hash(cfg, seg)
        stab = bool(cfg.get("count", {}).get("stability")) and not outl \
            and not os.path.exists(os.path.join(seg, "CURATION.txt"))
        done = all(os.path.exists(os.path.join(seg, d, f"{stem}_psd_rin1_enrichment.csv")) for d in dirs)
        if done and not redo and os.path.exists(stamp) and json.load(open(stamp, encoding="utf-8")).get("hash") == h:
            if json.load(open(stamp, encoding="utf-8")).get("post") != ph and segment:
                # only the hand curation (outlines, dendrite piece, narrow shaft) changed:
                # re-apply it to the automatic masks and re-measure, without segmenting again
                return self.reapply_curation(f, seg, stem, h, ph), stem
            if stab and segment and not stability_current(cfg, seg, stem):
                return "ok (already done; " + self.stability_check(f, seg, stem) + ")", stem
            return "ok (already done)", stem
        src = prepared_input(cfg, f)
        py = cfg.get("python") or sys.executable
        t0 = time.time()
        ch = f["channels"]
        if segment:
            old = archive_curation(seg, stem)
            if old:
                self.log(f"    hand corrections of this stack replaced by a new automatic segmentation; "
                         f"the old corrections and their logs were moved to {old}")
                stab = bool(cfg.get("count", {}).get("stability"))
            CS.drop_backup(seg)           # the automatic masks are about to be replaced
            extra = []
            if f.get("axis_path"):
                ap = os.path.join(seg, "drawn_dendrite.csv")
                with open(ap, "w", encoding="utf-8") as fh:
                    fh.write("y,x\n" + "".join(f"{y:.2f},{x:.2f}\n" for y, x in f["axis_path"]))
                extra = ["--axis-path", ap]
            rc = self._call([py, os.path.join(SCRIPTS, "segment_spines.py"), src,
                             "--channel", str(ch["fill"]), "--out", seg] + flags(cfg["spine"], SPINE_PARAMS)
                            + extra, logf)
            if rc != 0 or self._stop:
                return ("cancelled" if self._stop else f"FAILED segmentation (see {logf})"), stem
            try:
                CS.apply(seg, stem, src, ch["measure"][0], cfg, log_fn=self.log)
            except Exception as e:  # noqa: BLE001
                return f"FAILED hand curation: {e}", stem
        for d, m, mi in zip(dirs, cfg["roles"]["measure"], ch["measure"]):
            rc = self._call([py, os.path.join(SCRIPTS, "measure_psd.py"), src, "--seg", seg,
                             "--gfp-channel", str(mi), "--psd-channel", str(ch["psd"]),
                             "--gfp-name", m["name"], "--psd-name", cfg["roles"]["psd"]["name"],
                             "--out-name", d] + flags(cfg["psd"], PSD_PARAMS), logf)
            if rc != 0 or self._stop:
                return ("cancelled" if self._stop else f"FAILED PSD step (see {logf})"), stem
        prev = json.load(open(stamp, encoding="utf-8")) if (not segment and os.path.exists(stamp)) else {}
        json.dump(dict(hash=h, post=ph if segment else prev.get("post", ph), when=f"{datetime.now():%Y-%m-%d %H:%M}",
                       source=f["path"], series=f["series"], input=src, channels=ch, names=f["names"],
                       dendrite="drawn" if f.get("axis_path") else "automatic"), open(stamp, "w", encoding="utf-8"), indent=1)
        msg = f"ok ({time.time() - t0:.0f} s"
        if stab and segment and not self._stop:
            msg += "; " + self.stability_check(f, seg, stem)
        return msg + ")", stem

    def reapply_curation(self, f, seg, stem, h, ph):
        """Outlines or curation settings changed after the stack was analysed."""
        cfg = self.cfg
        old = archive_curation(seg, stem)
        if old:
            self.log(f"    3D-review corrections of this stack were made on the previous curation; moved to {old}")
        src = prepared_input(cfg, f)
        try:
            msg = CS.apply(seg, stem, src, f["channels"]["measure"][0], cfg, log_fn=self.log) or \
                CS.remove(seg, stem, log_fn=self.log)
        except Exception as e:  # noqa: BLE001
            return f"FAILED hand curation: {e}"
        status, _ = self.run_stack(f, redo=True, segment=False)
        st = os.path.join(seg, "spinepsd_run.json")
        d = json.load(open(st, encoding="utf-8"))
        d["post"] = ph
        json.dump(d, open(st, "w", encoding="utf-8"), indent=1)
        return f"{status.split(' (')[0]} (curation re-applied: {msg})"

    def stability_check(self, f, seg, stem):
        """Re-find the spines 4 times with small changes (brightness floor -/+, dendrite line
        moved sideways -/+), 2 runs at a time, and compare each with the main spine labels.
        Writes stability/stability.json, <stem>_spine_stability.csv and, for pieces found in
        most re-runs but not in the main run, <stem>_possibly_missed.csv + an isotropic label
        image. Returns a short status."""
        import numpy as np
        import tifffile
        cfg, c = self.cfg, self.cfg["count"]
        py = cfg.get("python") or sys.executable
        src = prepared_input(cfg, f)
        sd = os.path.join(seg, "stability")
        os.makedirs(sd, exist_ok=True)
        t0 = time.time()
        main_p = os.path.join(seg, "isotropic", f"{stem}_spine_labels_iso.tif")
        base = [py, os.path.join(SCRIPTS, "segment_spines.py"), src, "--channel", str(f["channels"]["fill"]),
                "--labels-only"]
        drawn = ["--axis-path", os.path.join(seg, "drawn_dendrite.csv")] if f.get("axis_path") else []
        runs = []
        for sgn, nm in ((-1, "floor_minus"), (1, "floor_plus")):
            sp = dict(cfg["spine"], local_rel=cfg["spine"]["local_rel"] * (1 + sgn * c["perturb_floor"]))
            runs.append((nm, f"brightness floor {sgn * c['perturb_floor']:+.0%}", flags(sp, SPINE_PARAMS) + drawn))
        axcsv = os.path.join(seg, "isotropic", f"{stem}_dendrite_axis_iso.csv")
        if os.path.exists(axcsv):
            A = np.loadtxt(axcsv, delimiter=",", skiprows=1, ndmin=2)[:, 1:]
            t = np.gradient(A, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
            nrm = np.c_[-t[:, 1], t[:, 0]]
            for sgn, nm in ((-1, "axis_minus"), (1, "axis_plus")):
                q = A + sgn * c["perturb_axis_um"] / f["px"] * nrm
                ap = os.path.join(sd, f"{nm}_dendrite.csv")
                with open(ap, "w", encoding="utf-8") as fh:
                    fh.write("y,x\n" + "".join(f"{y:.2f},{x:.2f}\n" for y, x in q))
                sp = dict(cfg["spine"], axis_snap_um=0)
                runs.append((nm, f"dendrite line moved {sgn * c['perturb_axis_um']:+g} µm sideways",
                             flags(sp, SPINE_PARAMS) + ["--axis-path", ap]))
        self.log(f"    stability check: {len(runs)} quick re-runs")
        for i in range(0, len(runs), 2):                      # 2 at a time (~3.3 GB each)
            self._procs = []
            for nm, _, fl in runs[i:i + 2]:
                lf = open(os.path.join(sd, f"{nm}.log"), "w", encoding="utf-8")
                self._procs.append(subprocess.Popen(base + ["--out", os.path.join(sd, nm)] + fl, stdout=lf,
                                                    stderr=subprocess.STDOUT, cwd=SCRIPTS))
            rcs = [p.wait() for p in self._procs]
            self._procs = []
            if self._stop:
                return "stability check cancelled"
            if any(rcs):
                return f"stability check FAILED (see {sd})"
        main = tifffile.imread(main_p)
        labs = []
        for nm, _, _ in runs:
            lp = os.path.join(sd, nm, "isotropic", f"{stem}_spine_labels_iso.tif")
            labs.append(tifffile.imread(lp))
        found, cnt = compare_spine_runs(main, labs)
        n = len(labs)
        import pandas as pd
        from scipy import ndimage as ndi
        pd.DataFrame(dict(spine_id=list(found), found_in=list(found.values()), n_runs=n)).to_csv(
            os.path.join(seg, f"{stem}_spine_stability.csv"), index=False, lineterminator="\n")
        miss_lab, nmiss = ndi.label(cnt >= math.ceil(n / 2))
        rows, keep = [], np.zeros(miss_lab.shape, np.uint16)
        min_vox = cfg["spine"]["min_spine_um3"] / f["px"] ** 3
        for i, sl in enumerate(ndi.find_objects(miss_lab), 1):
            m = miss_lab[sl] == i
            if m.sum() < min_vox:
                continue
            zz, yy, xx = np.nonzero(m)
            k = len(rows) + 1
            keep[sl][m] = k
            rows.append(dict(piece=k, runs=int(cnt[sl][m].max()), n_runs=n, volume_um3=round(m.sum() * f["px"] ** 3, 4),
                             z_iso=round(zz.mean() + sl[0].start, 1), y_px=round(yy.mean() + sl[1].start, 1),
                             x_px=round(xx.mean() + sl[2].start, 1)))
        pd.DataFrame(rows, columns=["piece", "runs", "n_runs", "volume_um3", "z_iso", "y_px", "x_px"]).to_csv(
            os.path.join(seg, f"{stem}_possibly_missed.csv"), index=False, lineterminator="\n")
        tifffile.imwrite(os.path.join(seg, "isotropic", f"{stem}_possibly_missed_iso.tif"), keep)
        json.dump(dict(settings=stability_settings(cfg), labels_sha1=labels_sha(main_p),
                       when=f"{datetime.now():%Y-%m-%d %H:%M}",
                       runs=[dict(name=nm, change=d, n_spines=int(len(np.unique(l)) - 1)) for (nm, d, _), l in
                             zip(runs, labs)], main_spines=int(len(found)), possibly_missed=len(rows)),
                  open(os.path.join(sd, "stability.json"), "w", encoding="utf-8"), indent=1)
        for nm, _, _ in runs:                                  # keep logs, drop the big label images
            shutil.rmtree(os.path.join(sd, nm), ignore_errors=True)
        unstable = sum(v / n < c["stable_frac"] for v in found.values())
        return (f"stability: {unstable} of {len(found)} spines unstable, {len(rows)} possibly missed "
                f"({time.time() - t0:.0f} s)")

    def preview_axis(self, f):
        """Find only the dendrite axis that 'Analyse' would use (drawn + snapped, or automatic).
        Returns the (z, y, x) csv path, or None."""
        cfg = self.cfg
        out = os.path.join(cfg["output"], "_axis_preview", f"{f['condition']}__{stack_io.stem_of(f['path'])}"
                           f"_s{f['series']}")
        os.makedirs(out, exist_ok=True)
        src = prepared_input(cfg, f)
        extra = []
        if f.get("axis_path"):
            ap = os.path.join(out, "drawn_dendrite.csv")
            with open(ap, "w", encoding="utf-8") as fh:
                fh.write("y,x\n" + "".join(f"{y:.2f},{x:.2f}\n" for y, x in f["axis_path"]))
            extra = ["--axis-path", ap]
        logf = os.path.join(out, "preview.log")
        open(logf, "w", encoding="utf-8").close()
        rc = self._call([cfg.get("python") or sys.executable, os.path.join(SCRIPTS, "segment_spines.py"),
                         src, "--channel", str(f["channels"]["fill"]), "--out", out, "--axis-only"]
                        + flags(cfg["spine"], SPINE_PARAMS) + extra, logf)
        msg = open(logf, encoding="utf-8").read().strip().splitlines()
        self.log("    " + (msg[-1] if msg else f"exit {rc}"))
        p = os.path.join(out, "isotropic", f"{stack_io.stem_of(src)}_dendrite_axis_iso.csv")
        return p if rc == 0 and os.path.exists(p) else None

    def run(self, redo=False, only=None, post=True):
        cfg = self.cfg
        os.makedirs(cfg["output"], exist_ok=True)
        save_config(cfg, os.path.join(cfg["output"], "spinepsd_config.json"))
        todo = [f for f in cfg["files"] if f.get("include") and not f.get("problem")
                and (only is None or (f["path"], f["series"]) in only)]
        rows = registry_rows(cfg)
        for i, f in enumerate(todo):
            if self._stop:
                break
            self.progress(i, len(todo), f"{f['condition']} / {f['stack']}")
            self.log(f"[{i + 1}/{len(todo)}] {f['condition']} / {f['stack']}")
            try:
                status, stem = self.run_stack(f, redo=redo)
            except Exception as e:  # noqa: BLE001
                status, stem = f"FAILED: {e}", f["stack"]
            self.log(f"    -> {status}")
            rows[(f["path"], f["series"])].update(status=status, stem=stem)
            write_registry(cfg, rows)
        self.progress(len(todo), len(todo), "stacks done")
        if post and not self._stop:
            self.postprocess()

    def postprocess(self):
        cfg = self.cfg
        out = cfg["output"]
        py = cfg.get("python") or sys.executable
        logf = os.path.join(out, "spinepsd_post.log")
        reg = os.path.join(out, "batch_channels.csv")
        if not os.path.exists(reg):
            self.log("nothing analysed yet")
            return
        self.log("[measurement masks]")
        self._call([py, os.path.join(SCRIPTS, "export_masks.py"), out], logf)
        self.log("[measured image, isotropic]")
        self._call([py, os.path.join(SCRIPTS, "export_measure_image.py"), out], logf)
        self.log("[summary + statistics]")
        rc = self._call([py, os.path.join(HERE, "summarize.py"), os.path.join(out, "spinepsd_config.json")], logf)
        self.log("    summary " + ("written to " + os.path.join(out, "Results") if rc == 0 else f"FAILED (see {logf})"))
        if cfg.get("render"):
            rp = cfg.get("render_python") or py         # 3D renders need pyvista (requirements-render.txt)
            for f in cfg["files"]:
                seg = stack_dir(cfg, f)
                if self._stop or not os.path.exists(os.path.join(seg, "spinepsd_run.json")):
                    continue
                self.log(f"[render] {f['stack']}")
                self._call([rp, os.path.join(SCRIPTS, "render_3d.py"), seg, "--minimal",
                            "--out", os.path.join(out, "Renders_3D", f["folder"], f["stack"]),
                            "--label", f"{f['condition']}"], logf)
        self.log("finished")


def registry_rows(cfg):
    """batch_channels.csv rows, the format the export/summary scripts already read."""
    rows = {}
    old = {}
    reg = os.path.join(cfg["output"], "batch_channels.csv")
    if os.path.exists(reg):
        import pandas as pd
        for r in pd.read_csv(reg).to_dict("records"):
            old[(r["source_file"], int(r["series"]))] = r
    for f in cfg["files"]:
        if not f.get("include"):
            continue
        ch = f.get("channels") or {}
        key = (f["path"], f["series"])
        prev = old.get(key, {})
        seg = stack_dir(cfg, f)
        st = os.path.join(seg, "spinepsd_run.json")
        src = json.load(open(st, encoding="utf-8"))["input"] if os.path.exists(st) else f["path"]
        rows[key] = dict(construct=f["folder"], stack=f["stack"], source=src, source_file=f["path"],
                         series=f["series"], condition=f["condition"], neuron=f["neuron"],
                         names=" | ".join(f.get("names", [])), raw_airyscan=f.get("raw_airyscan"),
                         gfp_channel=(ch.get("measure") or [None])[0], shank2_channel=ch.get("psd"),
                         fill_channel=ch.get("fill"),
                         measure_channels=",".join(str(x) for x in ch.get("measure", [])),
                         shank2_source=(f.get("names") or ["?"] * 99)[ch["psd"]] if ch.get("psd") is not None else "none",
                         px_um=f.get("px"), dz_um=f.get("dz"), out=seg,
                         dendrite="drawn" if f.get("axis_path") else "automatic",
                         status=f.get("problem") and f"skipped: {f['problem']}" or prev.get("status", "not run"),
                         stem=prev.get("stem", f["stack"]))
    return rows


def write_registry(cfg, rows):
    import pandas as pd
    df = pd.DataFrame(list(rows.values()))
    # the stack folder is <output>/<construct>/<stack>; scripts read stem-named files inside it,
    # so the stack folder name must equal the file stem used by the analysis scripts
    df.to_csv(os.path.join(cfg["output"], "batch_channels.csv"), index=False, lineterminator="\n")


def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1, default=str)


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    base = new_config(cfg["dataset"], cfg.get("output"))
    # a project saved before tight masks existed keeps its original masks; otherwise a stack
    # added to it later would be segmented differently from the ones already done
    if "trim_rel" not in cfg.get("spine", {}):
        base["spine"].update(ORIGINAL_MASKS)
    for k in ("spine", "psd", "count", "curation"):
        base[k].update(cfg.get(k, {}))
        cfg[k] = base[k]
    for k, v in base.items():
        cfg.setdefault(k, v)
    return cfg


# ------------------------------------------------------------ curation re-measure


def curated_paths(seg, stem):
    iso = os.path.join(seg, "isotropic")
    return dict(spine=os.path.join(iso, f"{stem}_spine_labels_iso.tif"),
                shaft=os.path.join(iso, f"{stem}_shaft_mask_iso.tif"),
                fg=os.path.join(iso, f"{stem}_foreground_mask_iso.tif"),
                det=os.path.join(iso, f"{stem}_detached_head_candidates_iso.tif"))


def archive_curation(seg, stem):
    """Before a stack is segmented again: a new automatic segmentation replaces any hand corrections,
    so CURATION.txt (which marks a stack as hand-corrected), the curated masks' *_auto backups and the
    3D review logs are moved to superseded_curation_<time>/ instead of being left to describe masks
    that no longer exist. Returns that folder, or None if the stack was not hand-corrected."""
    cur = os.path.join(seg, "CURATION.txt")
    if not os.path.exists(cur):
        return None
    dst = os.path.join(seg, f"superseded_curation_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(dst, exist_ok=True)
    moving = [cur] + glob.glob(os.path.join(seg, "review_3d_*.csv")) + \
        glob.glob(os.path.join(seg, "isotropic", f"{stem}_*_iso_auto.tif")) + \
        glob.glob(os.path.join(seg, f"{stem}_spines_3d_auto.csv"))
    for q in moving:                                    # keep the hand-corrected masks themselves too
        shutil.move(q, os.path.join(dst, os.path.basename(q)))
    for nm in ("spine_labels", "shaft_mask"):
        q = os.path.join(seg, "isotropic", f"{stem}_{nm}_iso.tif")
        if os.path.exists(q):
            shutil.copy2(q, os.path.join(dst, f"{stem}_{nm}_iso_CURATED.tif"))
    return dst


def save_curation(cfg, f, spine_iso, shaft_iso=None, log=print):
    """Store hand-corrected isotropic masks (auto versions kept as *_auto.tif), re-measure
    spine morphology, rewrite the native-plane masks, then re-run only the PSD step."""
    import numpy as np
    import pandas as pd
    import tifffile
    from scipy import ndimage as ndi
    from skimage import measure
    import segment_spines as S3

    seg = stack_dir(cfg, f)
    st = json.load(open(os.path.join(seg, "spinepsd_run.json"), encoding="utf-8"))
    stem = stack_io.stem_of(st["input"])
    P = curated_paths(seg, stem)
    for k in ("spine", "shaft"):
        a = P[k].replace("_iso.tif", "_iso_auto.tif")
        if not os.path.exists(a):
            shutil.copy2(P[k], a)
    px, dz = f["px"], f["dz"]
    spine = measure.label(spine_iso > 0, connectivity=1) if spine_iso.max() == 1 else spine_iso.astype(np.int32)
    spine, _, _ = __import__("skimage.segmentation", fromlist=["relabel_sequential"]).relabel_sequential(spine)
    shaft = (shaft_iso > 0) if shaft_iso is not None else tifffile.imread(P["shaft"]) > 0
    # a voxel marked as spine by hand wins over the shaft (before, the shaft won and a
    # spine painted over a head the shaft had swallowed was silently erased). Automatic masks never overlap.
    n_taken = int((shaft & (spine > 0)).sum())
    shaft = shaft & ~(spine > 0)
    fg = (tifffile.imread(P["fg"]) > 0) | (spine > 0) | shaft
    dt_fg = ndi.distance_transform_edt(fg)
    near = ndi.binary_dilation(shaft, S3.CUBE)
    d_sh = ndi.distance_transform_edt(~shaft)
    a = SimpleNamespace(**{k: cfg["spine"].get(k, d) for k, d, *_ in SPINE_PARAMS})
    head = np.zeros(spine.shape, bool)
    neck = np.zeros(spine.shape, bool)
    rows = []
    nz = spine.shape[0]
    zf_iso = (nz - 1) / max(1, f["shape"][0] - 1)
    for r in measure.regionprops(spine):
        sl = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in r.slice)
        Sm = spine[sl] == r.label
        b = Sm & near[sl]
        if not b.any():           # a hand-drawn spine not touching the shaft: use its lowest voxels
            b = Sm & (d_sh[sl] <= d_sh[sl][Sm].min() + 1)
        h, nk, meas = S3.split_head_neck(Sm, b, dt_fg[sl], px, a)
        head[sl] |= h
        neck[sl] |= nk
        zz, yy, xx = np.nonzero(Sm)
        zz, yy, xx = zz + sl[0].start, yy + sl[1].start, xx + sl[2].start
        rows.append(dict(spine_id=r.label, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()},
                         volume_um3=round(r.area * px ** 3, 4),
                         head_volume_um3=round(float(h.sum()) * px ** 3, 4),
                         neck_volume_um3=round(float(nk.sum()) * px ** 3, 4),
                         height_above_shaft_um=round(float(d_sh[zz, yy, xx].max()) * px, 3),
                         tip_elevation_deg=math.nan, direction="n/a (curated)", along_axis_um=math.nan,
                         centroid_x_px=round(float(xx.mean()), 1), centroid_y_px=round(float(yy.mean()), 1),
                         centroid_z_native=round(float(zz.mean()) / zf_iso, 2),
                         touches_stack_top_or_bottom=bool(zz.min() == 0 or zz.max() == nz - 1)))
    sp_csv = os.path.join(seg, f"{stem}_spines_3d.csv")
    if os.path.exists(sp_csv) and not os.path.exists(sp_csv.replace(".csv", "_auto.csv")):
        shutil.copy2(sp_csv, sp_csv.replace(".csv", "_auto.csv"))
    pd.DataFrame(rows).to_csv(sp_csv, index=False, lineterminator="\n")
    n_nat = f["shape"][0]
    n_iso = spine.shape[0]
    zf = (n_iso - 1) / max(1, n_nat - 1)
    idx = np.round(np.arange(n_nat) * zf).astype(int)
    lab16 = spine.astype(np.uint16)
    for nm, v in (("spine_labels", lab16), ("head_labels", (lab16 * head).astype(np.uint16)),
                  ("neck_labels", (lab16 * neck).astype(np.uint16)),
                  ("shaft_mask", shaft.astype(np.uint8) * 255)):
        S3.save_stack(os.path.join(seg, "isotropic", f"{stem}_{nm}_iso.tif"), v, px, px)
        S3.save_stack(os.path.join(seg, f"{stem}_{nm}.tif"), v[idx], px, dz)
    with open(os.path.join(seg, "CURATION.txt"), "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now():%Y-%m-%d %H:%M}  hand-corrected spine/shaft masks saved: {len(rows)} spines "
                 f"(auto masks kept as *_iso_auto.tif, auto table as *_spines_3d_auto.csv). "
                 "tip_elevation/direction/along_axis are not re-measured for curated spines.\n")
    for q in (os.path.join(seg, f"{stem}_spine_stability.csv"), os.path.join(seg, f"{stem}_possibly_missed.csv"),
              os.path.join(seg, "isotropic", f"{stem}_possibly_missed_iso.tif"),
              os.path.join(seg, "stability", "stability.json")):
        if os.path.exists(q):                 # a checked-by-hand stack needs no stability flags
            os.remove(q)
    log(f"curated masks saved ({len(rows)} spines; {n_taken * px ** 3:.3f} µm³ moved from shaft to spine); "
        "re-running the PSD step")
    status, _ = Runner(cfg, log=log).run_stack(f, redo=True, segment=False)
    log(f"    -> {status}")
    return status


# ------------------------------------------------------------ 3D click review (GUI tab 4)


def review_info(seg, stem, edge_ids=()):
    """Per-spine facts shown when a spine is clicked in the 3D review: size, class, head width,
    PSDs on it, stability (re-runs that found it), and whether it is at the image edge."""
    import pandas as pd
    info = {}
    sc = os.path.join(seg, f"{stem}_spines_3d.csv")
    if os.path.exists(sc):
        for r in pd.read_csv(sc).to_dict("records"):
            info[int(r["spine_id"])] = dict(volume_um3=r.get("volume_um3"), cls=r.get("class"),
                                            head_width_um=r.get("head_width_um"), length_um=r.get("length_um"))
    # PSDs per spine from the PSD step's own table: it is rewritten by every re-measure, whereas
    # *_psd_on_spine_masks.csv is only rewritten by the post-processing step and can be stale
    pc = os.path.join(seg, "PSD_enrichment", f"{stem}_psd_rin1_enrichment.csv")
    if os.path.exists(pc):
        e = pd.read_csv(pc)
        e = e[e["compartment"].astype(str) == "spine"]
        for i, n in e["host_id"].dropna().astype(int).value_counts().items():
            info.setdefault(int(i), {})["n_psd"] = int(n)
    st = os.path.join(seg, f"{stem}_spine_stability.csv")
    if os.path.exists(st):
        for r in pd.read_csv(st).to_dict("records"):
            info.setdefault(int(r["spine_id"]), {})["stability"] = f"{int(r['found_in'])}/{int(r['n_runs'])}"
    for i in edge_ids:
        info.setdefault(int(i), {})["near_edge"] = True
    return info


REASON_TEXT = dict(rim="too low on the shaft (rim)", neurite_reaches_shell="runs out of the analysed region",
                   along_dendrite="too long along the dendrite", crescent="crescent along the shaft",
                   too_big="too big", detached="detached head (no neck seen)",
                   possibly_missed="found by most quick re-runs, not the main run")


def review_candidates(seg, stem, spine_iso, shaft_iso, px, min_um3=0.01):
    """Pieces the 3D review can add back with one click, on the isotropic grid:
       turned-down pieces   isotropic/<stem>_turned_down_iso.tif + <stem>_turned_down.csv
                            (attached pieces a test rejected)
       detached heads       isotropic/<stem>_detached_head_candidates_iso.tif
       possibly missed      isotropic/<stem>_possibly_missed_iso.tif (stability check)
    Voxels already in a spine or the shaft are left out (the save would clear them anyway), and a
    piece with less than min_um3 left is dropped. Returns (labels int32, {id: facts}, notes)."""
    import numpy as np
    import pandas as pd
    import tifffile
    from scipy import ndimage as ndi
    iso = os.path.join(seg, "isotropic")
    free = (np.asarray(spine_iso) == 0) & ~(np.asarray(shaft_iso) > 0)
    cand = np.zeros(free.shape, np.int32)
    info, notes = {}, []
    min_vox = max(1, int(min_um3 / px ** 3))

    def take(lab, src, reason_of, extra_of=lambda i: {}):
        n = 0
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            m = (lab[sl] == i) & free[sl] & (cand[sl] == 0)
            if m.sum() < min_vox:
                continue
            k = len(info) + 1
            cand[sl][m] = k
            info[k] = dict(source=src, source_id=i, reason=reason_of(i), volume_um3=round(float(m.sum()) * px ** 3, 4),
                           **extra_of(i))
            n += 1
        return n
    tp, tc = os.path.join(iso, f"{stem}_turned_down_iso.tif"), os.path.join(seg, f"{stem}_turned_down.csv")
    if os.path.exists(tp) and os.path.exists(tc):
        r = pd.read_csv(tc).set_index("piece")
        n = take(tifffile.imread(tp).astype(np.int32), "turned_down", lambda i: r["reason"].get(i, "?"),
                 lambda i: dict(height_above_shaft_um=r["height_above_shaft_um"].get(i)))
        notes.append(f"{n} turned down by a test")
    else:
        notes.append("turned-down pieces not saved for this stack (analysed with an older version; "
                     "'Analyse this stack' again to get them)")
    dp = os.path.join(iso, f"{stem}_detached_head_candidates_iso.tif")
    if os.path.exists(dp):
        notes.append(f"{take(tifffile.imread(dp).astype(np.int32), 'detached_head', lambda i: 'detached')} "
                     "detached heads")
    mp, mc = os.path.join(iso, f"{stem}_possibly_missed_iso.tif"), os.path.join(seg, f"{stem}_possibly_missed.csv")
    if os.path.exists(mp) and os.path.exists(mc):
        r = pd.read_csv(mc).set_index("piece")
        n = take(tifffile.imread(mp).astype(np.int32), "possibly_missed", lambda i: "possibly_missed",
                 lambda i: dict(stability=f"{int(r['runs'].get(i, 0))}/{int(r['n_runs'].get(i, 0))}"))
        notes.append(f"{n} possibly missed")
    return cand, info, notes


def candidate_describe(c):
    t = [REASON_TEXT.get(c.get("reason"), str(c.get("reason"))), f"{c['volume_um3']:.2f} µm³"]
    h = c.get("height_above_shaft_um")
    if h is not None and not (isinstance(h, float) and math.isnan(h)):
        t.append(f"rises {h:.2f} µm above the shaft")
    if c.get("stability"):
        t.append(f"found in {c['stability']} re-runs")
    return ", ".join(t)


def review_describe(s):
    def num(k, fmt):
        v = s.get(k)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)
    parts = [num("volume_um3", "{:.2f} µm³"), s.get("cls") if isinstance(s.get("cls"), str) else None,
             num("head_width_um", "head {:.2f} µm"), f"{s.get('n_psd', 0)} PSD(s) on it"]
    if s.get("stability"):
        parts.append(f"found in {s['stability']} re-runs")
    if s.get("near_edge"):
        parts.append("near image edge (not counted anyway)")
    return ", ".join(p for p in parts if p)


def review_write_logs(R, spine_iso, shaft_iso=None, final_iso=None):
    """Append the 3D review to two CSVs in the stack folder and a line to CURATION.txt:
       review_3d_clicks.csv     every click (delete / restore / add / remove / restore_all), with time
       review_3d_decisions.csv  one row per spine: kept or deleted, and one row per piece ADDED, with the
                                id it gets after the save (save_curation renumbers 1..n in order) and the
                                facts shown on screen.
    spine_iso = the labels as reviewed; final_iso = what is saved (deleted removed, added pieces in, with
    the ids in R['added_as']). Returns a one-line summary."""
    import time
    from datetime import datetime
    import numpy as np
    import pandas as pd
    seg, stem = R["seg"], R["stem"]
    saved = datetime.now().isoformat(timespec="seconds")
    secs = round(time.time() - R["t0"], 1)
    present = [int(i) for i in np.unique(spine_iso) if i]
    dele = set(R["deleted"])
    added = dict(R.get("added_as", {}))                 # candidate id -> label id before the save
    changed = bool(dele or added)
    if final_iso is None:
        final_iso = spine_iso.copy()
        final_iso[np.isin(final_iso, sorted(dele))] = 0
    rest = np.asarray(final_iso)                        # save_curation renumbers 1..n in order (spine wins over shaft)
    after = {int(i): k + 1 for k, i in enumerate(i for i in np.unique(rest) if i)} if changed else \
        {i: i for i in present}
    rows = []
    for i in present:
        s = R["info"].get(i, {})
        rows.append(dict(review_started=R["started"], saved_at=saved, condition=R["condition"], stack=R["stack"],
                         spine_id_at_review=i, decision="deleted" if i in dele else "kept",
                         spine_id_after_save=after.get(i, ""), volume_um3=s.get("volume_um3"), cls=s.get("cls"),
                         head_width_um=s.get("head_width_um"), n_psd_on_spine=s.get("n_psd", 0),
                         stability=s.get("stability", ""), near_image_edge=bool(s.get("near_edge")),
                         review_seconds=secs, masks_changed=changed, added_from="", added_piece_id="",
                         added_reason=""))
    for c, j in sorted(added.items()):
        s = R["cand_info"].get(c, {})
        rows.append(dict(review_started=R["started"], saved_at=saved, condition=R["condition"], stack=R["stack"],
                         spine_id_at_review="", decision="added", spine_id_after_save=after.get(j, ""),
                         volume_um3=s.get("volume_um3"), cls="", head_width_um="", n_psd_on_spine="",
                         stability=s.get("stability", ""), near_image_edge="", review_seconds=secs,
                         masks_changed=changed, added_from=s.get("source"), added_piece_id=int(s.get("source_id", 0)),
                         added_reason=s.get("reason")))

    def append(path, df):                               # columns may grow between versions: merge by name
        if os.path.exists(path):
            df = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False), df.astype(object).where(df.notna(), "").astype(str)], ignore_index=True)
        df.to_csv(path, index=False, lineterminator="\n")
    append(os.path.join(seg, "review_3d_decisions.csv"), pd.DataFrame(rows))
    ev = pd.DataFrame([dict(dict(piece="", piece_source="", piece_reason=""), **e) for e in R["events"]]
                      or [dict(time=saved, seconds_into_review=secs, spine_id="", action="none", piece="",
                               piece_source="", piece_reason="")], dtype=object)
    ev.insert(0, "stack", R["stack"])
    ev.insert(0, "review_started", R["started"])
    append(os.path.join(seg, "review_3d_clicks.csv"), ev)
    msg = (f"3D review saved: {len(dele)} of {len(present)} spines deleted"
           + (f" ({', '.join(map(str, sorted(dele)))})" if dele else "")
           + f", {len(added)} added" + ("" if changed else "; masks unchanged")
           + f", {len(R['events'])} clicks, {secs:.0f} s.")
    if changed:                                            # CURATION.txt marks a stack as hand-corrected
        with open(os.path.join(seg, "CURATION.txt"), "a", encoding="utf-8") as fh:
            fh.write(f"{saved[:16].replace('T', ' ')}  {msg} Log: review_3d_decisions.csv, review_3d_clicks.csv\n")
    return msg


# ------------------------------------------------------------------- CLI


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "scan", "post"):
        sys.exit(__doc__)
    if sys.argv[1] == "scan":
        cfg = scan(new_config(sys.argv[2]))
        print(json.dumps(cfg, indent=1, default=str))
        return
    cfg = load_config(sys.argv[2])
    refresh(cfg)
    r = Runner(cfg)
    if sys.argv[1] == "post":
        r.postprocess()
    else:
        r.run(redo="--redo" in sys.argv)


if __name__ == "__main__":
    main()
