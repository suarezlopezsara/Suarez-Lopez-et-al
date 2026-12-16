#!/usr/bin/env python3
"""SpinePSD summary: stacks -> spines / spine PSDs -> neurons -> conditions -> statistics.

Usage
    python spinepsd/summarize.py <output>/spinepsd_config.json

Unit of analysis = the NEURON (all stacks whose name gives the same neuron id, within one
condition, are pooled). Spines and PSDs are nested in a neuron, so every test runs on one
value per neuron:
  ratio-type metrics (enrichment, MFI, volumes, density): neuron MEDIAN (density: total spines /
      total dendrite length), condition = GEOMETRIC mean of neurons ± 95% CI, each condition vs
      the control by Welch t on ln(values), Holm-corrected across the conditions per metric
  fractions (spines with a PSD, morphology classes): neuron fraction, condition = mean ± 95% CI,
      Welch t on the raw fractions vs control, Holm-corrected
A neuron gets an enrichment/MFI median only with >= min_psds measured spine PSDs.

Main readout per measured channel:
  enrichment = MFI(measured channel in the PSD ∩ its spine) / MFI(measured channel in the whole spine)
Outputs: <output>/Results/ (xlsx workbook, CSVs, Prism-ready CSVs, figures, README.txt)
"""
import json
import os
import re
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pipeline import condition_label, measure_dirs, neuron_of, load_config  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1a9e77", "#c03f8f", "#8a6d1e", "#5b5bd6", "#c9302c", "#3c8d99"]
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK})
CLASSES = ["mushroom", "thin", "thin_nohead", "stubby", "filopodium"]


# ------------------------------------------------------------------ statistics


def welch_log(ctrl, x):
    la, lb = np.log(ctrl), np.log(x)
    t = stats.ttest_ind(lb, la, equal_var=False)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    d = lb.mean() - la.mean()
    q = stats.t.ppf(0.975, df)
    return np.exp(d), np.exp(d - q * se), np.exp(d + q * se), t.pvalue, df


def welch_lin(ctrl, x):
    t = stats.ttest_ind(x, ctrl, equal_var=False)
    va, vb = ctrl.var(ddof=1) / len(ctrl), x.var(ddof=1) / len(x)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(ctrl) - 1) + vb ** 2 / (len(x) - 1)) if se > 0 else np.nan
    d = x.mean() - ctrl.mean()
    q = stats.t.ppf(0.975, df) if np.isfinite(df) else np.nan
    return d, d - q * se, d + q * se, t.pvalue, df


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def summary_stat(v, log):
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]
    n = len(v)
    if n == 0:
        return dict(n_neurons=0, value=np.nan, ci95_lo=np.nan, ci95_hi=np.nan)
    if log:
        lv = np.log(v)
        m = lv.mean()
        if n < 2:
            return dict(n_neurons=n, value=np.exp(m), ci95_lo=np.nan, ci95_hi=np.nan)
        h = stats.t.ppf(0.975, n - 1) * lv.std(ddof=1) / np.sqrt(n)
        return dict(n_neurons=n, value=np.exp(m), ci95_lo=np.exp(m - h), ci95_hi=np.exp(m + h))
    m = v.mean()
    if n < 2:
        return dict(n_neurons=n, value=m, ci95_lo=np.nan, ci95_hi=np.nan)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(n_neurons=n, value=m, ci95_lo=m - h, ci95_hi=m + h)


# ------------------------------------------------------------------ loading


def hand_checked(seg, stem):
    """True if a person has corrected this stack: 3D review / painting (CURATION.txt) or any hand mark
    (outline, point, dendrite piece) in the curation log. Narrowing the shaft alone is an automatic step,
    not a hand check, so its stability flags are kept."""
    if os.path.exists(os.path.join(seg, "CURATION.txt")):
        return True
    q = os.path.join(seg, f"{stem}_hand_curation.csv")
    if os.path.exists(q) and os.path.getsize(q) > 1:
        kinds = pd.read_csv(q).get("kind", pd.Series(dtype=str)).dropna().astype(str)
        return bool((~kinds.str.startswith("narrow shaft")).any())
    return False


def edge_and_stability(seg, stem, px, cfg):
    """Counting rules for one stack. Returns dict(edge_px, shape_yx, inside_frac of the dendrite
    axis, edge_applied, found {spine_id: (found_in, n_runs)} or None, missed DataFrame or None)."""
    import tifffile
    c = cfg.get("count", {})
    edge_um = float(c.get("edge_um", 0) or 0)
    out = dict(edge_px=0.0, shape_yx=None, inside_frac=1.0, edge_applied=False, edge_note="off (edge_um = 0)",
               found=None, missed=None)
    lab = os.path.join(seg, "isotropic", f"{stem}_spine_labels_iso.tif")
    axc = os.path.join(seg, "isotropic", f"{stem}_dendrite_axis_iso.csv")
    if edge_um > 0:
        if not (os.path.exists(lab) and os.path.exists(axc) and px and np.isfinite(px)):
            out["edge_note"] = "NOT applied: no dendrite-axis file (stack analysed before it existed; re-run it)"
        else:
            with tifffile.TiffFile(lab) as t:
                shp = t.series[0].shape
            H, W = shp[-2], shp[-1]
            e = edge_um / px
            A = pd.read_csv(axc).to_numpy(float)[:, 1:]               # y, x in image pixels
            ins = (A[:, 0] >= e) & (A[:, 0] <= H - 1 - e) & (A[:, 1] >= e) & (A[:, 1] <= W - 1 - e)
            seg_len = np.linalg.norm(np.diff(A, axis=0), axis=1)
            tot = seg_len.sum()
            out.update(edge_px=e, shape_yx=(H, W), edge_applied=True, edge_note=f"applied ({edge_um:g} µm)",
                       inside_frac=float(seg_len[ins[1:] & ins[:-1]].sum() / tot) if tot > 0 else 1.0)
    st = os.path.join(seg, f"{stem}_spine_stability.csv")
    if os.path.exists(st):
        d = pd.read_csv(st)
        out["found"] = {int(a): (int(b), int(n)) for a, b, n in zip(d["spine_id"], d["found_in"], d["n_runs"])}
    pm = os.path.join(seg, f"{stem}_possibly_missed.csv")
    if os.path.exists(pm) and os.path.getsize(pm) > 1:
        out["missed"] = pd.read_csv(pm)
    return out


def near_edge(y, x, r):
    if not r["edge_applied"]:
        return np.zeros(len(np.atleast_1d(y)), bool)
    H, W = r["shape_yx"]
    e = r["edge_px"]
    y, x = np.asarray(y, float), np.asarray(x, float)
    return (y < e) | (y > H - 1 - e) | (x < e) | (x > W - 1 - e)


def axis_length(seg):
    pp = os.path.join(seg, "PROCESSING_PARAMETERS.txt")
    if os.path.exists(pp):
        m = re.search(r"dendrite axis: ([\d.]+) µm", open(pp, encoding="utf-8").read())
        if m:
            return float(m.group(1))
    return np.nan


def load(cfg):
    out = cfg["output"]
    reg = pd.read_csv(os.path.join(out, "batch_channels.csv"))
    reg["out"] = [os.path.join(out, c, s) for c, s in zip(reg["construct"], reg["stack"])]
    if "condition" not in reg:
        reg["condition"] = [condition_label(c, cfg.get("condition_strip")) for c in reg["construct"]]
    if "neuron" not in reg:
        reg["neuron"] = [neuron_of(s, cfg.get("neuron_regex")) for s in reg["stack"]]
    reg["neuron_key"] = reg["condition"].astype(str) + " " + reg["neuron"].astype(str)
    ok = reg["status"].astype(str).str.startswith(("ok", "already"))
    mnames = [m["name"] for m in cfg["roles"]["measure"]]
    mdirs = measure_dirs(cfg)
    spines, psds = [], {n: [] for n in mnames}
    stable_frac = float(cfg.get("count", {}).get("stable_frac", 0.75))
    one_psd = bool(cfg.get("count", {}).get("one_psd_per_spine", False))
    stacks = []
    for _, r in reg.iterrows():
        base = dict(condition=r["condition"], neuron=r["neuron_key"], stack=r["stack"])
        if not ok[_]:
            stacks.append(dict(base, included=False, status=r["status"]))
            continue
        seg, stem = r["out"], r["stack"]
        sp_csv = os.path.join(seg, f"{stem}_spines_3d.csv")
        sp = pd.read_csv(sp_csv) if os.path.exists(sp_csv) and os.path.getsize(sp_csv) > 1 else pd.DataFrame()
        curated = hand_checked(seg, stem)
        rule = edge_and_stability(seg, stem, float(r["px_um"]) if "px_um" in r and pd.notna(r["px_um"]) else None, cfg)
        if len(sp):
            sp["near_image_edge"] = near_edge(sp["centroid_y_px"], sp["centroid_x_px"], rule)
            if curated:
                sp["found_in_reruns"], sp["stability"], sp["stable"] = np.nan, "curated", True
            elif rule["found"] is not None:
                fr = [rule["found"].get(int(i), (np.nan, np.nan)) for i in sp["spine_id"]]
                sp["found_in_reruns"] = [f"{a}/{n}" if np.isfinite(a) else "" for a, n in fr]
                sp["stability"] = [a / n if np.isfinite(a) else np.nan for a, n in fr]
                sp["stable"] = sp["stability"] >= stable_frac
            else:
                sp["found_in_reruns"], sp["stability"], sp["stable"] = np.nan, "not checked", np.nan
        flag = {int(a): (e, st) for a, e, st in zip(sp["spine_id"], sp["near_image_edge"], sp["stable"])} if len(sp) else {}
        miss = rule["missed"]
        n_miss = np.nan if (curated or rule["found"] is None) else (
            0 if miss is None else int((~near_edge(miss["y_px"], miss["x_px"], rule)).sum()))
        hosts = set()
        for n, d in zip(mnames, mdirs):
            pc = os.path.join(seg, d, f"{stem}_psd_rin1_enrichment.csv")
            if not os.path.exists(pc):
                continue
            p = pd.read_csv(pc)
            p = p[p["compartment"] == "spine"] if "compartment" in p else p.iloc[0:0]
            if n == mnames[0]:
                hosts = set(p["host_id"].dropna().astype(int))
            if one_psd and len(p):
                # one PSD per spine: the largest inside the spine, at least half of it inside
                p = p[p["frac_psd_in_host"] >= 0.5].copy()
                p["_in"] = p["volume_um3"] * p["frac_psd_in_host"]
                p = p.sort_values("_in", ascending=False, kind="stable").drop_duplicates("host_id").drop(columns="_in")
            for _, x in p.iterrows():
                e_s = flag.get(int(float(x["host_id"])), (False, np.nan))
                psds[n].append(dict(base, psd_id=int(x["psd_id"]), spine_id=int(float(x["host_id"])),
                                    near_image_edge=bool(e_s[0]), spine_stable=e_s[1],
                                    psd_volume_um3=x["volume_um3"],
                                    psd_volume_in_spine_um3=x.get("frac_spine_vol_in_psd", np.nan) * x.get("spine_volume_um3", np.nan),
                                    frac_psd_in_spine=x.get("frac_psd_in_host", np.nan),
                                    spine_volume_um3=x.get("spine_volume_um3", np.nan),
                                    psd_marker_bgsub=x.get("psd_mean_bgsub", np.nan),
                                    host_is_head=x.get("host_is_head", np.nan),
                                    MFI_PSD=x.get("gfp_psd", np.nan), MFI_spine_whole=x.get("gfp_whole_spine", np.nan),
                                    MFI_shaft_core=x.get("gfp_shaft_core", np.nan),
                                    enrichment=x.get("vs_whole_spine", np.nan),
                                    enrichment_sphere=x.get("sphere_vs_whole", np.nan),
                                    dz_psd_minus_spine_um=x.get("dz_psd_minus_spine_um", np.nan)))
        for _, s in sp.iterrows():
            spines.append(dict(base, **s.to_dict(), has_psd=int(s["spine_id"]) in hosts))
        ax_full = axis_length(seg)
        kept = sp[~sp["near_image_edge"]] if len(sp) else sp
        stacks.append(dict(base, included=True, status=r["status"], axis_um_full=ax_full,
                           axis_um=ax_full * rule["inside_frac"], n_spines=len(kept),
                           n_spines_near_edge_excluded=len(sp) - len(kept), edge_rule=rule["edge_note"],
                           stability_checked=bool(curated or rule["found"] is not None),
                           n_spines_unstable=int((kept["stable"] == False).sum()) if len(kept) else 0,  # noqa: E712
                           n_spines_stable=int((kept["stable"] == True).sum()) if len(kept) else 0,  # noqa: E712
                           n_possibly_missed=n_miss, curated=curated))
    return reg, pd.DataFrame(stacks), pd.DataFrame(spines), {n: pd.DataFrame(v) for n, v in psds.items()}


def per_neuron(stk, sp, psds, min_n):
    s = stk[stk["included"] == True]  # noqa: E712
    g = s.groupby("neuron")
    nt = pd.DataFrame(dict(condition=g["condition"].first(),
                           stacks=g["stack"].apply(lambda v: ", ".join(sorted(v))), n_stacks=g.size(),
                           any_curated=g["curated"].any(), dendrite_um=g["axis_um"].sum(),
                           n_spines=g["n_spines"].sum())).reset_index()
    nt["spine_density_per_um"] = nt["n_spines"] / nt["dendrite_um"]
    if "n_spines_near_edge_excluded" in s:
        allchk = g["stability_checked"].all()
        nt["n_spines_near_edge_excluded"] = nt["neuron"].map(g["n_spines_near_edge_excluded"].sum())
        nt["stability_checked"] = nt["neuron"].map(allchk)
        nt["n_spines_unstable"] = nt["neuron"].map(g["n_spines_unstable"].sum()).where(nt["stability_checked"])
        nt["n_possibly_missed"] = nt["neuron"].map(g["n_possibly_missed"].sum(min_count=1)).where(nt["stability_checked"])
        nt["spine_density_stable_only_per_um"] = (nt["neuron"].map(g["n_spines_stable"].sum()) / nt["dendrite_um"]
                                                  ).where(nt["stability_checked"])
        nt["spine_density_upper_per_um"] = ((nt["n_spines"] + nt["n_possibly_missed"].fillna(0)) / nt["dendrite_um"]
                                            ).where(nt["stability_checked"])
    if len(sp) and "near_image_edge" in sp:
        sp = sp[~sp["near_image_edge"].astype(bool)]
    if len(sp):
        gs = sp.groupby("neuron")
        nt["frac_spines_with_PSD"] = nt["neuron"].map(gs["has_psd"].mean())
        nt["median_spine_volume_um3"] = nt["neuron"].map(gs["volume_um3"].median())
        if "head_width_um" in sp:
            nt["median_head_width_um"] = nt["neuron"].map(gs["head_width_um"].median())
        for c in CLASSES:
            nt[f"frac_{c}"] = nt["neuron"].map(gs["class"].apply(lambda v, c=c: (v == c).mean()))
    for n, p in psds.items():
        sfx = f" [{n}]"
        if not len(p):
            continue
        q = p.dropna(subset=["enrichment"])
        if "near_image_edge" in q:
            q = q[~q["near_image_edge"].astype(bool)]
        gq = q.groupby("neuron")
        cnt = gq.size()
        nt["n_spine_PSDs_measured" + sfx] = nt["neuron"].map(cnt).fillna(0).astype(int)
        for col, key in (("enrichment", "enrichment"), ("MFI_PSD", "MFI_PSD"),
                         ("MFI_spine_whole", "MFI_spine_whole"), ("psd_volume_um3", "PSD_volume_um3")):
            nt[f"median_{key}{sfx}"] = nt["neuron"].map(gq[col].median().where(cnt >= min_n))
        if "spine_stable" in q and "stability_checked" in nt:
            qs = q[q["spine_stable"] == True]  # noqa: E712
            cs = qs.groupby("neuron").size()
            nt["n_spine_PSDs_stable_only" + sfx] = nt["neuron"].map(cs).fillna(0).astype(int).where(nt["stability_checked"])
            nt["median_enrichment_stable_only" + sfx] = nt["neuron"].map(
                qs.groupby("neuron")["enrichment"].median().where(cs >= min_n)).where(nt["stability_checked"])
    return nt


def metric_table(nt, mnames):
    """(column, label, log?) for every neuron metric present."""
    out = []
    for n in mnames:
        sfx = f" [{n}]"
        out += [(f"median_enrichment{sfx}", f"{n} enrichment at PSD (PSD ÷ whole spine)", True),
                (f"median_MFI_PSD{sfx}", f"{n} MFI in PSD (bg-sub)", True),
                (f"median_MFI_spine_whole{sfx}", f"{n} MFI in whole spine (bg-sub)", True)]
    out.append((f"median_PSD_volume_um3 [{mnames[0]}]", "PSD volume in spine (µm³)", True))
    out += [(f"median_enrichment_stable_only [{n}]", f"{n} enrichment, stable spines only (check)", True)
            for n in mnames]
    out += [("spine_density_per_um", "spine density (per µm)", True),
            ("spine_density_stable_only_per_um", "spine density, stable spines only (check)", True),
            ("median_spine_volume_um3", "spine volume (µm³)", True),
            ("median_head_width_um", "spine head width (µm)", True),
            ("frac_spines_with_PSD", "fraction of spines with a PSD", False)]
    out += [(f"frac_{c}", f"fraction {c}", False) for c in CLASSES]
    return [m for m in out if m[0] in nt and nt[m[0]].notna().any()]


def statistics(nt, metrics, order, control):
    rows, desc = [], []
    for col, label, log in metrics:
        vals = {c: nt.loc[(nt["condition"] == c), col].to_numpy(float) for c in order}
        for c in order:
            desc.append(dict(metric=label, column=col, condition=c,
                             summary="geometric mean" if log else "mean", **summary_stat(vals[c], log)))
        ctrl = vals[control]
        ctrl = ctrl[np.isfinite(ctrl) & ((ctrl > 0) if log else True)]
        block = []
        for c in order:
            if c == control:
                continue
            x = vals[c]
            x = x[np.isfinite(x) & ((x > 0) if log else True)]
            row = dict(metric=label, column=col, comparison=f"{c} vs {control}", n_control=len(ctrl), n_condition=len(x),
                       test="Welch t on ln(neuron values)" if log else "Welch t on neuron fractions")
            if len(ctrl) >= 2 and len(x) >= 2 and (np.ptp(ctrl) > 0 or np.ptp(x) > 0):
                e, lo, hi, p, df = (welch_log if log else welch_lin)(ctrl, x)
                row.update({"effect": "ratio of geometric means" if log else "difference of means",
                            "estimate": e, "ci95_lo": lo, "ci95_hi": hi, "welch_df": df, "p": p})
            else:
                row.update(p=np.nan)
            block.append(row)
        ok = [i for i, b in enumerate(block) if np.isfinite(b["p"])]
        adj = holm([block[i]["p"] for i in ok]) if ok else []
        for k, i in enumerate(ok):
            block[i]["p_holm"] = adj[k]
        rows += block
    cols = ["metric", "column", "comparison", "n_control", "n_condition", "test", "effect", "estimate",
            "ci95_lo", "ci95_hi", "welch_df", "p", "p_holm"]
    st = pd.DataFrame(rows)
    return pd.DataFrame(desc), st.reindex(columns=cols + [c for c in st.columns if c not in cols])


# ------------------------------------------------------------------ figures


def pfmt(p):
    return "n.s." if not np.isfinite(p) else (f"p = {p:.2g}" if p >= 0.001 else "p < 0.001")


def superplot(ax, psd_rows, nt, col, psd_col, order, control, st, log, ylabel, colors, rng):
    xs = {c: i for i, c in enumerate(order)}
    for c in order:
        x0 = xs[c]
        if psd_rows is not None and len(psd_rows):
            v = psd_rows.loc[psd_rows["condition"] == c, psd_col].dropna().to_numpy()
            ax.scatter(x0 + rng.uniform(-0.22, 0.22, len(v)), v, s=6, color="#b5b4af", alpha=0.6, lw=0, zorder=1)
        nn = nt.loc[(nt["condition"] == c) & nt[col].notna(), col].to_numpy(float)
        ax.scatter(np.full(len(nn), x0) + rng.uniform(-0.08, 0.08, len(nn)), nn, s=46, color=colors[c],
                   edgecolor="white", lw=0.8, zorder=3)
        s = summary_stat(nn, log)
        if s["n_neurons"]:
            ax.hlines(s["value"], x0 - 0.25, x0 + 0.25, color=INK, lw=2, zorder=4)
            if np.isfinite(s["ci95_lo"]):
                ax.vlines(x0 + 0.3, s["ci95_lo"], s["ci95_hi"], color=INK, lw=1.2, zorder=4)
    for c in order:
        r = st[(st["column"] == col) & (st["comparison"] == f"{c} vs {control}")]
        if len(r) and np.isfinite(r.iloc[0].get("p_holm", np.nan)):
            e = r.iloc[0]["estimate"]
            ax.text(xs[c], 1.01, (f"×{e:.2f}" if log else f"{e:+.2f}") + f"\n{pfmt(r.iloc[0]['p_holm'])}",
                    ha="center", va="bottom", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c}\n(n={int((nt['condition'] == c).sum() and nt.loc[nt['condition'] == c, col].notna().sum())})"
                        for c in order], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figures(nt, psds, stt, metrics, order, control, res, mnames):
    colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(order)}
    rng = np.random.default_rng(0)
    for n in mnames:
        col = f"median_enrichment [{n}]"
        if col not in nt:
            continue
        fig, ax = plt.subplots(figsize=(max(3.2, 1.1 * len(order) + 1.2), 4.2))
        superplot(ax, psds[n], nt, col, "enrichment", order, control, stt, True,
                  f"{n} in PSD ÷ whole spine", colors, rng)
        ax.axhline(1, color=INK2, ls=":", lw=1, zorder=0)
        ax.set_title(f"{n} enrichment at the PSD", fontsize=11, loc="left", pad=30)
        fig.text(0.01, 0.005, "grey = spine PSDs; dots = neuron medians; bar = geometric mean, line = 95% CI;\n"
                 f"Welch t on ln(neuron medians) vs {control}, Holm-corrected", fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        safe = re.sub(r"[^A-Za-z0-9]+", "_", n)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(res, f"Fig1_enrichment_{safe}.{ext}"), dpi=300)
        plt.close(fig)
    k = len(metrics)
    nc = 4
    nr = int(np.ceil(k / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.1 * nc, 3.4 * nr), squeeze=False)
    for ax, (col, label, log) in zip(axs.flat, metrics):
        superplot(ax, None, nt, col, None, order, control, stt, log, "", colors, rng)
        ax.set_title(label, fontsize=9, loc="left", pad=26)
        if log:
            ax.set_yscale("log")
    for ax in list(axs.flat)[k:]:
        ax.axis("off")
    fig.suptitle("All neuron-level metrics (dot = neuron; bar = geometric mean or mean; line = 95% CI)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "Fig2_all_metrics.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main


def main():
    cfg = load_config(sys.argv[1])
    res = os.path.join(cfg["output"], "Results")
    os.makedirs(os.path.join(res, "Prism"), exist_ok=True)
    reg, stk, sp, psds = load(cfg)
    mnames = [m["name"] for m in cfg["roles"]["measure"]]
    nt = per_neuron(stk, sp, psds, cfg.get("min_psds", 3))
    conds = [c for c in dict.fromkeys(stk["condition"]) if c in set(nt["condition"])]
    control = cfg.get("control") or next((c for c in conds if re.search(r"\b(wt|ctrl|control|ntc)\b", c, re.I)),
                                          conds[0] if conds else None)
    order = [control] + sorted(c for c in conds if c != control) if control in conds else sorted(conds)
    if cfg.get("condition_order"):
        order = [c for c in cfg["condition_order"] if c in conds] + [c for c in order if c not in cfg["condition_order"]]
    metrics = metric_table(nt, mnames)
    desc, stt = statistics(nt, metrics, order, control)

    nt.to_csv(os.path.join(res, "per_neuron.csv"), index=False, lineterminator="\n")
    desc.to_csv(os.path.join(res, "per_condition.csv"), index=False, lineterminator="\n")
    stt.to_csv(os.path.join(res, "statistics_vs_control.csv"), index=False, lineterminator="\n")
    sp.to_csv(os.path.join(res, "per_spine.csv"), index=False, lineterminator="\n")
    for n, p in psds.items():
        p.to_csv(os.path.join(res, f"per_spine_PSD__{re.sub(r'[^A-Za-z0-9]+', '_', n)}.csv"), index=False, lineterminator="\n")
    for col, label, _ in metrics:      # Prism: one column per condition, one row per neuron
        w = {c: pd.Series(nt.loc[nt["condition"] == c, col].dropna().to_numpy()) for c in order}
        pd.DataFrame(w).to_csv(os.path.join(res, "Prism", re.sub(r"[^A-Za-z0-9]+", "_", col).strip("_") + ".csv"),
                               index=False, lineterminator="\n")
    figures(nt, psds, stt, metrics, order, control, res, mnames)

    readme = pd.DataFrame([
        ("what", "Spine + PSD analysis (SpinePSD pipeline). Unit = neuron; statistics vs the control condition."),
        ("dataset", cfg["dataset"]), ("control", control), ("conditions", ", ".join(order)),
        ("fill channel (spines)", f"{cfg['roles']['fill']['name']}  match {cfg['roles']['fill']['match']}"),
        ("PSD channel", f"{cfg['roles']['psd']['name']}  match {cfg['roles']['psd']['match']}"),
        ("measured channel(s)", "; ".join(f"{m['name']} match {m['match']}" for m in cfg["roles"]["measure"])),
        ("enrichment", "MFI(measured, PSD ∩ host spine) ÷ MFI(measured, whole host spine); background-subtracted, "
                       "isotropic voxels; one value per spine PSD"),
        ("neuron value", f"median over its spine PSDs (needs >= {cfg.get('min_psds', 3)}); stacks of one neuron pooled "
                         f"(neuron id = regex {cfg.get('neuron_regex')!r} on the stack name)"),
        ("condition value", "geometric mean of neuron values ± 95% CI (fractions: mean ± 95% CI)"),
        ("test", "Welch t on ln(neuron values) vs control (fractions: on the raw fractions), Holm across conditions"),
        ("MFI caveat", "raw MFI depends on expression and acquisition settings; compare MFI only between stacks imaged "
                       "with identical settings. Enrichment is a within-spine ratio and is the primary readout."),
        ("counting rules", f"spines whose centre is within {cfg.get('count', {}).get('edge_um', 0)} µm of the image "
                           "x/y border are left out of counts and enrichment, with their PSDs; the dendrite length "
                           "is counted only inside the same margin (stacks sheet: edge_rule). Stability = in how many of "
                           "4 quick re-runs (brightness floor ±5%, dendrite line ±0.1 µm) the spine was found again; "
                           f"stable = ≥ {cfg.get('count', {}).get('stable_frac', 0.75):g}. The 'stable only' metrics are "
                           "a check that the result does not hang on borderline pieces; the main metrics use all "
                           "spines. spine_density_upper_per_um adds the 'possibly missed' pieces (found in most "
                           "re-runs but not the main run). Curated stacks count every spine as stable."),
        ("PSDs per spine", "one: the largest PSD with >= 50 % inside the spine (one_psd_per_spine on)"
                           if cfg.get("count", {}).get("one_psd_per_spine") else "every PSD on a spine counts"),
        ("hand curation", "outlines (cut / add), a left-out piece of dendrite and the narrow-shaft setting are "
                          f"re-applied from curation_outlines.json; narrow shaft = "
                          f"{(cfg.get('curation') or {}).get('narrow_shaft', 'off')}. Curated stacks: "
                          + (", ".join(stk.loc[stk.get("curated", pd.Series(dtype=bool)).fillna(False).astype(bool), "stack"])
                             or "none")),
        ("edge rule not applied", ", ".join(stk.loc[stk.get("edge_rule", pd.Series(dtype=str)).astype(str)
                                                   .str.startswith("NOT"), "stack"]) or "none"),
        ("curated stacks", ", ".join(stk.loc[stk.get("curated", False) == True, "stack"]) or "none"),  # noqa: E712
        ("made", f"{datetime.now():%Y-%m-%d %H:%M}"),
    ], columns=["item", "description"])
    xl = os.path.join(res, "SpinePSD_results.xlsx")
    with pd.ExcelWriter(xl) as w:
        readme.to_excel(w, sheet_name="READ_ME", index=False)
        desc.to_excel(w, sheet_name="per_condition", index=False)
        stt.to_excel(w, sheet_name="statistics_vs_control", index=False)
        nt.to_excel(w, sheet_name="per_neuron", index=False)
        for n, p in psds.items():
            p.to_excel(w, sheet_name=("spine_PSDs " + n)[:31], index=False)
        sp.to_excel(w, sheet_name="spines", index=False)
        stk.to_excel(w, sheet_name="stacks", index=False)
    with open(os.path.join(res, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(__doc__ + "\n" + readme.to_string(index=False) + "\n\nKEY RESULTS\n")
        for n in mnames:
            col = f"median_enrichment [{n}]"
            fh.write(desc[desc["column"] == col][["condition", "n_neurons", "value", "ci95_lo", "ci95_hi"]]
                     .to_string(index=False) + "\n")
            fh.write(stt[stt["column"] == col][["comparison", "estimate", "ci95_lo", "ci95_hi", "p", "p_holm"]]
                     .to_string(index=False) + "\n")
    print(open(os.path.join(res, "README.txt"), encoding="utf-8").read().split("KEY RESULTS")[1])
    print("wrote", res)


if __name__ == "__main__":
    main()
