#!/usr/bin/env python3
"""SpinePSD - napari GUI for 3D dendritic spine + PSD analysis.

Start:   double-click run_gui.command (macOS) or run_gui.bat (Windows)
   or    python spinepsd/gui.py [existing spinepsd_config.json]

Work through the tabs on the right, left to right:
  1 Data        pick the dataset folder (one sub-folder per condition) and scan it
  2 Channels    say which channel draws the spines (fill), which marks the PSD, and which
                channel(s) to measure; matched by channel NAME, so files whose channel
                order differs are still read correctly (the table shows what was picked)
  3 Parameters  segmentation settings (defaults = the settings used in the paper)
  4 Check       run ONE stack, look at the masks in 2D/3D, correct spines by hand, re-measure
  5 Run         run every stack + the summary/statistics; results open in Finder
"""
import json
import os
import queue
import subprocess
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import napari  # noqa: E402
from napari.qt.threading import thread_worker  # noqa: E402
from qtpy import QtCore, QtWidgets as W  # noqa: E402

import curation as CS  # noqa: E402
import pipeline as P  # noqa: E402
import stack_io  # noqa: E402

COLS = ["use", "condition", "stack", "neuron", "fill", "PSD", "measured", "µm/px", "z step µm", "dendrite",
        "status"]
COLORMAPS = ["green", "magenta", "cyan", "yellow", "red", "blue", "gray"]


# Shown under "Narrow the shaft" in tab 3.
NARROW_HELP = {
    "off": "off = keep the automatic shaft as it is. The automatic shaft is about twice as wide as the "
           "dendrite (it takes in the base of each spine).",
    "base_empty": "base_empty = cut the shaft back to the 'edge level' below (fraction of the GFP peak on the "
                  "dendrite axis). The band that is cut off belongs to NOTHING: not shaft, not spine. Spines keep "
                  "their exact shape. Edge level 0.5 = tight (many spines then no longer touch the shaft); "
                  "0.15 = most spines touch it (used in the paper). Recommended: base_empty with 0.15.",
    "base_to_spine": "base_to_spine = cut the shaft back to the 'edge level' below. Cut-off voxels directly under "
                     "a spine (connected to it, at least half its peak brightness) are added to that spine, so "
                     "spines get longer at the base and pick up more PSDs. The rest belongs to nothing.",
}



def open_path(p):
    """Open a file or folder with the system's default program (macOS, Windows, Linux)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(p)
        elif sys.platform == "darwin":
            subprocess.run(["open", p])
        else:
            subprocess.run(["xdg-open", p])
    except Exception as e:  # nothing to open is not worth stopping the GUI for
        print(f"could not open {p}: {e}")

def label(text, tip=None, bold=False):
    w = W.QLabel(text)
    w.setWordWrap(True)
    if bold:
        w.setStyleSheet("font-weight: bold")
    if tip:
        w.setToolTip(tip)
    return w


def hint(text):
    w = W.QLabel(text)
    w.setWordWrap(True)
    w.setStyleSheet("color: #8a8a8a; font-size: 11px")
    return w


def scrolled(page):
    """Put a tab page in a vertical scroll area, so a short panel scrolls instead of squeezing its widgets."""
    sc = W.QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(W.QFrame.NoFrame)
    sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    sc.setWidget(page)
    return sc


class RoleRow(W.QWidget):
    """name + channel-name patterns + a picker that appends a known channel name."""

    def __init__(self, title, role, known, removable=False, on_remove=None):
        super().__init__()
        g = W.QGridLayout(self)
        g.setContentsMargins(0, 2, 0 if not removable else 0, 2)
        self.name = W.QLineEdit(role.get("name", ""))
        self.name.setPlaceholderText("display name, e.g. Shank2")
        self.match = W.QLineEdit(", ".join(role.get("match", [])))
        self.match.setPlaceholderText("channel name(s), first match wins")
        self.match.setToolTip("Comma-separated, in priority order. A channel is picked if its name STARTS "
                              "with one of these (case-insensitive). 'C2' picks channel index 2 directly.")
        self.pick = W.QComboBox()
        self.set_known(known)
        self.pick.activated.connect(self._add)
        g.addWidget(label(title, bold=True), 0, 0, 1, 2)
        g.addWidget(W.QLabel("name"), 1, 0)
        g.addWidget(self.name, 1, 1)
        g.addWidget(W.QLabel("channel"), 2, 0)
        g.addWidget(self.match, 2, 1)
        g.addWidget(self.pick, 3, 1)
        if removable:
            b = W.QPushButton("remove")
            b.clicked.connect(lambda: on_remove(self))
            g.addWidget(b, 0, 2)

    def set_known(self, known):
        self.pick.clear()
        self.pick.addItem("+ add a channel name from the files ...")
        for k in known:
            self.pick.addItem(k)

    def _add(self, i):
        if i <= 0:
            return
        cur = [x.strip() for x in self.match.text().split(",") if x.strip()]
        n = self.pick.itemText(i)
        if n not in cur:
            cur.append(n)
        self.match.setText(", ".join(cur))
        self.pick.setCurrentIndex(0)

    def value(self):
        return dict(name=self.name.text().strip() or "channel",
                    match=[x.strip() for x in self.match.text().split(",") if x.strip()])


class SpinePSD(W.QWidget):
    def __init__(self, viewer, cfg=None):
        super().__init__()
        self.v = viewer
        self.cfg = cfg or P.new_config(os.path.expanduser("~"))
        self.runner = None
        self.worker = None
        self.current = None              # file dict shown in tab 4
        self.walk = None                 # draw-every-stack walkthrough: {"order": [file idx], "pos": int, "blind": bool}
        self.rev = None                  # 3D click review of one stack (see review_start)
        self.mark = None                 # outline marking of one stack (see mark_start)
        lay = W.QVBoxLayout(self)
        self.tabs = W.QTabWidget()
        lay.addWidget(self.tabs)
        self.tabs.addTab(scrolled(self._tab_data()), "1 Data")
        self.tabs.addTab(self._tab_channels(), "2 Channels")
        self.tabs.addTab(self._tab_params(), "3 Parameters")
        self.tabs.addTab(scrolled(self._tab_check()), "4 Check")
        self.tabs.addTab(scrolled(self._tab_run()), "5 Run")
        self.status = hint("")
        lay.addWidget(self.status)
        self._to_ui()
        if self.cfg.get("files"):
            self._fill_table()

    # ------------------------------------------------------------ tab 1
    def _tab_data(self):
        w = W.QWidget()
        l = W.QVBoxLayout(w)
        l.addWidget(hint("Dataset folder = one sub-folder per condition (e.g. 'WT', 'Mutant1'), "
                         "image files inside (CZI, TIFF/OME-TIFF, LIF, ND2). Nothing is written to it."))
        f = W.QFormLayout()
        f.setRowWrapPolicy(W.QFormLayout.WrapLongRows)   # label above its field when the panel is narrow
        self.ds = W.QLineEdit()
        self.out = W.QLineEdit()
        f.addRow("Dataset", self._with_browse(self.ds, self._browse_ds))
        f.addRow("Output", self._with_browse(self.out, lambda: self._browse(self.out)))
        self.strip = W.QLineEdit()
        self.strip.setToolTip("regular expression removed from the folder name to give the condition name "
                              "(e.g. '^GFP\\s*' turns 'GFP WT' into 'WT'); empty = folder name")
        self.nre = W.QLineEdit()
        self.nre.setToolTip("regular expression that finds the NEURON id in the stack name; stacks of one neuron "
                            "are pooled (the neuron is the unit of statistics). '(Neuron\\d+)' pools "
                            "Neuron5_segment1 and Neuron5_segment2.")
        self.control = W.QComboBox()
        self.minp = W.QSpinBox()
        self.minp.setRange(1, 50)
        self.skipraw = W.QCheckBox("skip raw (unprocessed) Airyscan files")
        self.reqdraw = W.QCheckBox("require a hand-drawn dendrite")
        self.reqdraw.setToolTip("Use this for crowded fields: the automatic mode follows the brightest dendrite, "
                                "which may not be the one you want. Every stack then needs a dendrite drawn in "
                                "tab 4 before it can run; stacks without one are marked 'cannot run'.")
        f.addRow("Condition = folder minus", self.strip)
        f.addRow("Neuron id pattern", self.nre)
        f.addRow("Control condition", self.control)
        f.addRow("Min. PSDs per neuron", self.minp)
        f.addRow("", self.skipraw)
        f.addRow("", self.reqdraw)
        l.addLayout(f)
        b = W.QPushButton("Scan dataset")
        b.clicked.connect(self.scan)
        l.addWidget(b)
        self.table = W.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(lambda r, c: self.select_stack(r))
        l.addWidget(self.table, 1)
        l.addWidget(hint("Double-click a row to open that stack in tab 4. Channel cells can be changed per file; "
                         "µm/px and z step can be typed when a file has no calibration. Red = cannot run (reason in "
                         "status)."))
        return w

    def _with_browse(self, edit, fn):
        h = W.QHBoxLayout()
        h.addWidget(edit)
        b = W.QPushButton("…")
        b.setFixedWidth(32)
        b.clicked.connect(fn)
        h.addWidget(b)
        c = W.QWidget()
        c.setLayout(h)
        h.setContentsMargins(0, 0, 0, 0)
        return c

    def _browse(self, edit):
        d = W.QFileDialog.getExistingDirectory(self, "Choose folder", edit.text() or os.path.expanduser("~"))
        if d:
            edit.setText(d)

    def _browse_ds(self):
        self._browse(self.ds)
        if self.ds.text() and not self.out.text():
            self.out.setText(os.path.join(self.ds.text(), "Analysis_SpinePSD"))

    def scan(self):
        self._from_ui()
        if not os.path.isdir(self.cfg["dataset"]):
            return self.say("choose a dataset folder first")
        self.say("scanning …")
        W.QApplication.processEvents()
        P.scan(self.cfg)
        conds = sorted({f["condition"] for f in self.cfg["files"]})
        if self.cfg.get("control") not in conds:
            self.cfg["control"] = next((c for c in conds if c.upper() in ("WT", "CTRL", "CONTROL", "NTC")),
                                       conds[0] if conds else None)
        self._to_ui()
        self._fill_table()
        n = sum(1 for f in self.cfg["files"] if f.get("include") and not f.get("problem"))
        if not self.cfg["files"]:
            return self.say("no image files found (CZI, TIF, LIF, ND2) in this folder or its sub-folders")
        self.say(f"{len(self.cfg['files'])} stacks found, {n} ready to run")

    def _known_names(self):
        seen = []
        for f in self.cfg.get("files", []):
            for n in f.get("names", []) or []:
                if n not in seen:
                    seen.append(n)
        return seen

    def _fill_table(self):
        files = self.cfg.get("files", [])
        self.table.blockSignals(True)
        self.table.setRowCount(len(files))
        status = self._registry_status()
        for r, f in enumerate(files):
            chk = W.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.CheckState.Checked if f.get("include") else QtCore.Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, chk)
            for c, k in ((1, "condition"), (2, "stack"), (3, "neuron")):
                it = W.QTableWidgetItem(str(f.get(k, "")))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, it)
            names = f.get("names") or []
            ch = f.get("channels") or {}
            for c, key in ((4, "fill"), (5, "psd"), (6, "measure")):
                cb = W.QComboBox()
                cb.addItem("—", None)
                for i, n in enumerate(names):
                    cb.addItem(f"{i}: {n}", i)
                cur = ch.get(key) if key != "measure" else (ch.get("measure") or [None])[0]
                cb.setCurrentIndex(0 if cur is None else cur + 1)
                cb.currentIndexChanged.connect(lambda _i, row=r, k=key, w=cb: self._chan_edit(row, k, w))
                self.table.setCellWidget(r, c, cb)
            for c, k in ((7, "px"), (8, "dz")):
                self.table.setItem(r, c, W.QTableWidgetItem("" if f.get(k) is None else f"{f[k]:.5g}"))
            it = W.QTableWidgetItem("drawn" if f.get("axis_path") else "automatic")
            it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 9, it)
            st = f.get("problem") or status.get((f["path"], f["series"]), "not run")
            it = W.QTableWidgetItem(("cannot run: " + f["problem"]) if f.get("problem") else st)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            if f.get("problem"):
                it.setForeground(QtCore.Qt.GlobalColor.red)
            self.table.setItem(r, 10, it)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        try:
            self.table.itemChanged.disconnect()
        except TypeError:
            pass
        self.table.itemChanged.connect(self._item_edit)
        conds = list(dict.fromkeys(f["condition"] for f in files))
        self.control.clear()
        self.control.addItems(conds)
        if self.cfg.get("control") in conds:
            self.control.setCurrentText(self.cfg["control"])
        for row in self.role_rows():
            row.set_known(self._known_names())

    def _registry_status(self):
        reg = os.path.join(self.cfg.get("output", ""), "batch_channels.csv")
        if not os.path.exists(reg):
            return {}
        import pandas as pd
        d = pd.read_csv(reg)
        if "source_file" not in d:
            return {}
        return {(r["source_file"], int(r["series"])): str(r["status"]) for r in d.to_dict("records")}

    def _chan_edit(self, row, key, cb):
        f = self.cfg["files"][row]
        man = f.setdefault("manual_channels", {})
        val = cb.currentData()
        if key == "measure":
            m = list((f.get("channels") or {}).get("measure") or [None])
            m[0] = val
            man["measure"] = m
        else:
            man[key] = val
        P.refresh(self.cfg)
        self._fill_table()

    def _item_edit(self, item):
        r, c = item.row(), item.column()
        f = self.cfg["files"][r]
        if c == 0:
            f["include"] = item.checkState() == QtCore.Qt.CheckState.Checked
        elif c in (7, 8):
            try:
                v = float(item.text())
            except ValueError:
                return
            vo = self.cfg.setdefault("voxel_override", {}).setdefault(f["path"], {})
            vo["px" if c == 7 else "dz"] = v
            P.refresh(self.cfg)
            self._fill_table()

    # ------------------------------------------------------------ tab 2
    def _tab_channels(self):
        w = W.QWidget()
        outer = W.QVBoxLayout(w)
        outer.addWidget(hint("Channels are matched by NAME (as stored in the file), so a dataset where the PSD "
                             "marker sits in different channels in different files is still read correctly. "
                             "Pick names from the drop-downs; list several in priority order."))
        sc = W.QScrollArea()
        sc.setWidgetResizable(True)
        inner = W.QWidget()
        self.roles_lay = W.QVBoxLayout(inner)
        sc.setWidget(inner)
        outer.addWidget(sc, 1)
        self.fill_row = RoleRow("Fill channel — draws the dendrite and spines (cell-filling signal)", {}, [])
        self.psd_row = RoleRow("PSD channel — finds the synaptic puncta (e.g. Shank2, PSD-95, Homer)", {}, [])
        self.roles_lay.addWidget(self.fill_row)
        self.roles_lay.addWidget(self.psd_row)
        self.roles_lay.addWidget(label("Measured channel(s) — the protein whose amount in the PSD vs the whole "
                                       "spine you want. May be the fill channel itself (a GFP-tagged protein that also fills the cell).", bold=True))
        self.meas_box = W.QVBoxLayout()
        self.roles_lay.addLayout(self.meas_box)
        self.meas_rows = []
        b = W.QPushButton("+ add a measured channel")
        b.clicked.connect(lambda: self._add_meas(dict(name="", match=[])))
        self.roles_lay.addWidget(b)
        self.roles_lay.addStretch(1)
        h = W.QHBoxLayout()
        b1 = W.QPushButton("Apply to all files")
        b1.clicked.connect(self.apply_roles)
        b2 = W.QPushButton("Paper preset (GFP fill / Shank2 PSD)")
        b2.clicked.connect(self.preset_paper)
        h.addWidget(b1)
        h.addWidget(b2)
        outer.addLayout(h)
        return w

    def _add_meas(self, role):
        row = RoleRow(f"measured #{len(self.meas_rows) + 1}", role, self._known_names(),
                      removable=len(self.meas_rows) > 0, on_remove=self._rm_meas)
        self.meas_rows.append(row)
        self.meas_box.addWidget(row)

    def _rm_meas(self, row):
        self.meas_rows.remove(row)
        row.setParent(None)

    def role_rows(self):
        return [self.fill_row, self.psd_row] + self.meas_rows

    def apply_roles(self):
        self._from_ui()
        for f in self.cfg.get("files", []):
            f.pop("manual_channels", None)
        P.refresh(self.cfg)
        self._fill_table()
        bad = [f["stack"] for f in self.cfg["files"] if f.get("problem")]
        self.say("channels applied" + (f"; {len(bad)} stack(s) cannot run - see tab 1" if bad else ""))

    def preset_paper(self):
        self.cfg["roles"] = json.loads(json.dumps(P.PAPER_PRESET))
        self._roles_to_ui()
        self.apply_roles()

    def _roles_to_ui(self):
        r = self.cfg["roles"]
        for row, role in ((self.fill_row, r["fill"]), (self.psd_row, r["psd"])):
            row.name.setText(role["name"])
            row.match.setText(", ".join(role["match"]))
        for row in list(self.meas_rows):
            row.setParent(None)
        self.meas_rows = []
        for m in r["measure"]:
            self._add_meas(m)

    # ------------------------------------------------------------ tab 3
    def _tab_params(self):
        w = W.QWidget()
        outer = W.QVBoxLayout(w)
        outer.addWidget(hint("Defaults = the settings used in the paper (tight spine masks). Change one thing at a time and check it in tab 4 before "
                             "running everything. Hover for an explanation."))
        self.adv = W.QCheckBox("show advanced settings")
        self.adv.toggled.connect(self._show_adv)
        outer.addWidget(self.adv)
        sc = W.QScrollArea()
        sc.setWidgetResizable(True)
        inner = W.QWidget()
        f = W.QFormLayout(inner)
        sc.setWidget(inner)
        outer.addWidget(sc, 1)
        self.pw = {}
        self.adv_rows = []
        titles = dict(spine="Spine segmentation (fill channel)", psd="PSD detection + measurement",
                      count="Counting rules (which spines count, and how sure the count is)",
                      curation="Hand curation (outlines drawn in tab 4, section 5)")
        for grp, spec in (("spine", P.SPINE_PARAMS), ("psd", P.PSD_PARAMS), ("count", P.COUNT_PARAMS),
                          ("curation", P.CURATION_PARAMS)):
            f.addRow(label(titles[grp], bold=True))
            for k, d, typ, lab, tip, basic in spec:
                if typ is bool:
                    e = W.QCheckBox()
                elif typ is str and k == "axis_mode":
                    e = W.QComboBox()
                    e.addItems(["straightest", "branch"])
                elif typ is str and k == "split_ref":
                    e = W.QComboBox()
                    e.addItems(["otsu", "region"])
                elif typ is str and k == "narrow_shaft":
                    e = W.QComboBox()
                    e.addItems(list(P.CS.NARROW_MODES))
                elif typ is str:
                    e = W.QLineEdit()
                elif typ is int:
                    e = W.QSpinBox()
                    e.setRange(0, 100000)
                else:
                    e = W.QDoubleSpinBox()
                    e.setDecimals(4)
                    e.setRange(-1e6, 1e6)
                    e.setSingleStep(0.05)
                e.setToolTip(f"{tip}\n(default {d})".strip() if grp in ("count", "curation") else
                             f"{tip}\n(default {d}; script option --{k.replace('_', '-')})".strip())
                lw = W.QLabel(lab)
                lw.setToolTip(e.toolTip())
                f.addRow(lw, e)
                self.pw[(grp, k)] = e
                if not basic:
                    self.adv_rows.append((lw, e))
                if k == "narrow_shaft":          # a visible explanation under the choice, not only a tooltip
                    for i, m in enumerate(P.CS.NARROW_MODES):
                        e.setItemData(i, NARROW_HELP[m], QtCore.Qt.ToolTipRole)
                    self.narrow_help = hint("")
                    f.addRow(self.narrow_help)
                    e.currentTextChanged.connect(lambda m: self.narrow_help.setText(NARROW_HELP.get(m, "")))
                    self.narrow_help.setText(NARROW_HELP[e.currentText()])
        h = W.QHBoxLayout()
        for txt, fn in (("Reset to defaults", self.reset_params), ("Use original (untrimmed) masks", self.original_masks),
                        ("Save settings…", self.save_cfg), ("Load settings…", self.load_cfg)):
            b = W.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        outer.addLayout(h)
        self._show_adv(False)
        return w

    def _show_adv(self, on):
        for lw, e in self.adv_rows:
            lw.setVisible(on)
            e.setVisible(on)

    def reset_params(self):
        self.cfg["spine"] = P.defaults(P.SPINE_PARAMS)
        self.cfg["psd"] = P.defaults(P.PSD_PARAMS)
        self.cfg["count"] = P.defaults(P.COUNT_PARAMS)
        self.cfg["curation"] = P.defaults(P.CURATION_PARAMS)
        self._to_ui()

    def original_masks(self):
        self._from_ui()
        self.cfg["spine"].update(P.ORIGINAL_MASKS)
        self._to_ui()
        self.say("tight masks off: spine masks are the original untrimmed ones")

    def save_cfg(self):
        self._from_ui()
        p, _ = W.QFileDialog.getSaveFileName(self, "Save settings", os.path.join(self.cfg["output"], "spinepsd_config.json"),
                                             "JSON (*.json)")
        if p:
            P.save_config(self.cfg, p)
            self.say(f"saved {p}")

    def load_cfg(self):
        p, _ = W.QFileDialog.getOpenFileName(self, "Load settings", self.cfg.get("output", ""), "JSON (*.json)")
        if p:
            self.cfg = P.load_config(p)
            P.refresh(self.cfg)
            self._to_ui()
            self._fill_table()
            self.say(f"loaded {p}")

    # ------------------------------------------------------------ tab 4
    def _tab_check(self):
        w = W.QWidget()
        l = W.QVBoxLayout(w)
        self.cur_lab = label("no stack selected - double-click a row in tab 1", bold=True)
        l.addWidget(self.cur_lab)
        l.addWidget(label("1 · Choose the dendrite to analyse", bold=True))
        l.addWidget(hint("Without a drawing the dendrite is found automatically: the fill channel is projected "
                         "(max over z), thresholded, and the connected object with the most signal is kept; its "
                         "skeleton is followed along the straightest path, and the depth of each point is taken "
                         "from the z profile. In a crowded field that may be the wrong neurite - draw it instead."))
        self.axis_lab = hint("")
        l.addWidget(self.axis_lab)
        for txt, fn, tip in (
                ("Draw the dendrite", self.draw_dendrite,
                 "opens a 2D projection of the fill channel with a drawing layer: click along the dendrite you "
                 "want (one click per bend), double-click to finish"),
                ("Use this drawing", self.use_drawing, "stores the line for this stack; the next analysis follows it"),
                ("Preview the dendrite that will be used", self.preview_axis,
                 "finds only the axis (automatic, or your line snapped onto the dendrite centre) and draws it "
                 "in cyan - takes a few seconds, no spines yet"),
                ("Clear drawing (back to automatic)", self.clear_drawing, "")):
            b = W.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            l.addWidget(b)
        box = W.QGroupBox("Draw every stack in turn")
        bl = W.QVBoxLayout(box)
        bl.addWidget(hint("Opens the ticked stacks one after another, each ready to draw on. Draw, then press "
                          "'Use this drawing → next'. Every drawing is saved at once, so you can stop and come "
                          "back later."))
        self.walk_missing = W.QCheckBox("only stacks without a drawing yet")
        self.walk_missing.setChecked(True)
        self.walk_blind = W.QCheckBox("blind: random order, condition and stack name hidden")
        self.walk_blind.setChecked(True)
        self.walk_blind.setToolTip("Recommended: which dendrite you pick should not depend on knowing the condition")
        bl.addWidget(self.walk_missing)
        bl.addWidget(self.walk_blind)
        self.walk_lab = hint("")
        bl.addWidget(self.walk_lab)
        row = W.QGridLayout()            # 2 x 2, so the labels are not cut off in a narrow panel
        for i, (txt, fn, tip) in enumerate((
                ("Start", self.walk_start, "start (or restart) the walkthrough"),
                ("← Back", self.walk_back, "previous stack"),
                ("Skip (automatic) →", self.walk_skip, "leave this stack on the automatic dendrite and go on"),
                ("Use this drawing → next", self.walk_next, "store the line for this stack and open the next one"))):
            b = W.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        bl.addLayout(row)
        l.addWidget(box)
        l.addWidget(label("2 · Analyse and check", bold=True))
        for txt, fn, tip in (
                ("Show raw channels", self.show_raw, "all channels of the stack on its native planes"),
                ("Analyse this stack", self.run_one, "segmentation + PSD measurement for this stack only, with the "
                                                     "current settings; results then shown"),
                ("Show results", self.show_results, "fill image + spine, shaft and PSD masks on the isotropic grid "
                                                    "(the grid every number is measured on)"),
                ("2D / 3D view", self.toggle_3d, "")):
            b = W.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            l.addWidget(b)
        l.addWidget(label("Pieces to look at", bold=True))
        l.addWidget(hint("'Show results' also shows (if the stability check ran) spines found in fewer than 3 of 4 "
                         "quick re-runs ('unstable spines (check)', orange), pieces the re-runs found but the main run "
                         "did not ('possibly missed (check)', yellow), and spines left out because they lie at the "
                         "image edge (grey). Step through the unstable and possibly-missed ones and correct by hand "
                         "where needed; the rest needs no checking."))
        self.flag_lab = hint("")
        l.addWidget(self.flag_lab)
        b = W.QPushButton("Next piece to look at →")
        b.setToolTip("centres the view on the next unstable spine or possibly-missed piece")
        b.clicked.connect(self.next_flag)
        l.addWidget(b)
        l.addWidget(label("3 · Mark outlines (replayable hand curation)", bold=True))
        l.addWidget(hint("Marks are saved as instructions (curation_outlines.json) and applied to the automatic "
                         "result with fixed rules, so they can be rebuilt and re-run. RED outline = not spine: "
                         "spine voxels inside are cut (a spine keeps a remaining piece only if it still passes the "
                         "spine rules). TURQUOISE outline = missed spine: the brightest connected piece inside "
                         "becomes a spine. GREEN point = a missed spine without an outline (like a reviewer's "
                         "arrow): one click on it; a small round outline is placed on the brightest signal there "
                         "and it may never take a shaft voxel. Draw on the projection (click the corners, "
                         "double-click to close); "
                         "delete an outline with the select tool + Delete. Another neuron's dendrite: put 1 or 2 "
                         "points on the dendrite line in 'dendrite ends' - the part between 2 points is kept; with "
                         "1 point the longer side is kept ('Keep the other side' flips it). Painting or 3D-review "
                         "edits are NOT replayed and are replaced when outlines are applied again."))
        self.mark_lab = hint("")
        l.addWidget(self.mark_lab)
        row = W.QGridLayout()
        for i, (txt, fn, tip) in enumerate((
                ("Mark outlines on this stack", self.mark_start,
                 "projection of the fill channel + the AUTOMATIC spines and shaft, with the saved outlines"),
                ("Show kept dendrite", self.mark_preview_dendrite, "kept part cyan, left-out part grey"),
                ("Keep the other side", self.mark_flip, "with one point on the dendrite: keep the other side"),
                ("Save outlines (apply later)", self.mark_save, "writes curation_outlines.json; 'Run' in tab 5 "
                                                                 "or 'Save outlines and apply' applies them"),
                ("Save outlines and apply", self.mark_apply,
                 "writes the outlines and re-measures this stack (no new segmentation)"))):
            b = W.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        l.addLayout(row)
        mbox = W.QGroupBox("Mark every analysed stack in turn")
        mb = W.QVBoxLayout(mbox)
        self.mark_blind = W.QCheckBox("blind: random order, condition and stack name hidden")
        self.mark_blind.setChecked(True)
        mb.addWidget(self.mark_blind)
        self.mark_walk_lab = hint("")
        mb.addWidget(self.mark_walk_lab)
        row = W.QGridLayout()
        for i, (txt, fn) in enumerate((("Start", self.mark_walk_start), ("← Back", self.walk_back),
                                       ("Skip (no change) →", self.walk_skip),
                                       ("Save outlines → next", self.mark_walk_next))):
            b = W.QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        mb.addLayout(row)
        mb.addWidget(hint("Outlines saved here are applied when you press 'Run' in tab 5 (only the curation "
                          "step is redone, not the segmentation)."))
        l.addWidget(mbox)
        l.addWidget(label("Review spines in 3D (click)", bold=True))
        l.addWidget(hint("Press Start: the view turns 3D and shows the spines as surfaces. Drag to rotate, scroll to "
                         "zoom. A single click on a spine DELETES it (it turns grey); click it again to bring it back. "
                         "Pieces the program found but turned down are shown faint YELLOW: a click ADDS one (it turns "
                         "white); click again to take it out. Every click is logged. Then press Save; the stack is "
                         "re-measured. A spine the program never found at all: paint it in 2D (below)."))
        row = W.QGridLayout()
        for i, (txt, fn, tip) in enumerate((
                ("Start 3D review", self.review_start, "show the results in 3D and make spines clickable"),
                ("Bring all back", self.review_restore_all, "undo every deletion in this review"),
                ("Save 3D review and re-measure", self.review_save,
                 "remove the deleted spines, write the review log, re-run the measurement"),
                ("Stop review (no save)", self.review_stop, "leave the review without changing anything"),
                ("Show / hide pieces you can add", self.review_toggle_cand,
                 "the faint yellow pieces the program turned down; hidden pieces cannot be clicked"))):
            b = W.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        l.addLayout(row)
        self.rev_lab = label("")
        l.addWidget(self.rev_lab)
        l.addWidget(label("Correct the spines by hand", bold=True))
        l.addWidget(hint("Select the 'spines' layer. Erase (eraser, or paint with label 0) to remove a false spine; "
                         "fill bucket on a spine + another label to merge. To ADD a spine the program never found, "
                         "press 'Paint a new spine': the view goes 2D and the brush gets a new spine number. Paint "
                         "the spine on every z plane it appears in (z slider); press the button again for the next "
                         "spine. Painted voxels count as spine even where they lie on the shaft. Then press:"))
        b = W.QPushButton("Paint a new spine (2D)")
        b.setToolTip("2D view, paint mode, a new spine number, brush ~0.25 µm, one plane at a time")
        b.clicked.connect(self.paint_new_spine)
        l.addWidget(b)
        b = W.QPushButton("Save corrections and re-measure")
        b.clicked.connect(self.save_curation)
        l.addWidget(b)
        l.addWidget(hint("The automatic masks are kept (*_iso_auto.tif); a CURATION.txt is written in the stack "
                         "folder and the summary lists curated stacks. Do the corrections BLIND to condition."))
        l.addStretch(1)
        return w

    def select_stack(self, row):
        self._review_end()
        self.mark = None
        self.walk = None
        self.walk_lab.setText("")
        self.current = self.cfg["files"][row]
        f = self.current
        self.cur_lab.setText(f"{f['condition']} / {f['stack']}  ({f.get('problem') or 'ready'})")
        self._axis_text()
        self.tabs.setCurrentIndex(3)
        self.show_raw()

    def _axis_text(self):
        f = self.current
        if not f:
            return self.axis_lab.setText("")
        if f.get("axis_path"):
            pts = np.asarray(f["axis_path"])
            L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) * (f.get("px") or 0)
            self.axis_lab.setText(f"Dendrite for this stack: DRAWN ({len(pts)} points, {L:.1f} µm).")
        else:
            self.axis_lab.setText("Dendrite for this stack: automatic.")

    # ---- draw every stack in turn
    def _drawable(self, f):
        return f.get("include") and (not f.get("problem") or "no dendrite drawn" in f["problem"])

    def walk_start(self):
        if not self.cfg.get("files"):
            return self.say("scan a dataset in tab 1 first")
        self._from_ui()
        P.refresh(self.cfg)
        idx = [i for i, f in enumerate(self.cfg["files"]) if self._drawable(f)
               and not (self.walk_missing.isChecked() and f.get("axis_path"))]
        if not idx:
            return self.say("nothing to draw: every ticked stack that can run already has a drawing "
                            "(untick 'only stacks without a drawing yet' to redo them)")
        blind = self.walk_blind.isChecked()
        if blind:
            np.random.default_rng().shuffle(idx)
        self.walk = dict(order=idx, pos=0, blind=blind, mode="draw")
        self._walk_open()

    def _walk_open(self):
        w = self.walk
        if w["pos"] >= len(w["order"]):
            return self._walk_done()
        f = self.cfg["files"][w["order"][w["pos"]]]
        self.current = f
        n = len(w["order"])
        name = f"stack {w['pos'] + 1} of {n}" if w["blind"] else \
            f"stack {w['pos'] + 1} of {n}: {f['condition']} / {f['stack']}"
        self.cur_lab.setText(name)
        self._axis_text()
        self.tabs.setCurrentIndex(3)
        self._walk_text()
        if w.get("mode") == "mark":
            self.mark_start()
        else:
            self.draw_dendrite()

    def _walk_text(self):
        w = self.walk
        if w.get("mode") == "mark":
            k = sum(CS.has_edits(CS.load(P.stack_dir(self.cfg, self.cfg["files"][i]))) for i in w["order"])
            return self.mark_walk_lab.setText(f"Stack {w['pos'] + 1} of {len(w['order'])} · {k} with outlines")
        files = [self.cfg["files"][i] for i in w["order"]]
        k = sum(bool(f.get("axis_path")) for f in files)
        self.walk_lab.setText(f"Stack {w['pos'] + 1} of {len(files)} · {k} drawn so far in this round")

    def _walk_done(self):
        if self.walk.get("mode") == "mark":
            k = sum(CS.has_edits(CS.load(P.stack_dir(self.cfg, self.cfg["files"][i]))) for i in self.walk["order"])
            n = len(self.walk["order"])
            self.walk = None
            self.current = None
            self.mark = None
            self.v.layers.clear()
            self.cur_lab.setText("no stack selected - double-click a row in tab 1")
            self.mark_walk_lab.setText(f"Done: {k} of {n} stacks have outlines. Press 'Run' in tab 5 to apply them.")
            return self.say("marking round finished")
        files = [self.cfg["files"][i] for i in self.walk["order"]]
        k = sum(bool(f.get("axis_path")) for f in files)
        self.walk = None
        self.current = None
        self.v.layers.clear()
        self.cur_lab.setText("no stack selected - double-click a row in tab 1")
        self.axis_lab.setText("")
        self.walk_lab.setText(f"Done: {k} of {len(files)} stacks drawn, {len(files) - k} on the automatic dendrite.")
        self.say("walkthrough finished - the 'dendrite' column in tab 1 shows drawn/automatic for every stack")

    def _walk_need(self):
        if not self.walk:
            self.say("press 'Start' first")
            return False
        return True

    def walk_next(self):
        if not self._walk_need():
            return
        paths = [d for d in self.v.layers["dendrite (draw)"].data if len(d) >= 2] \
            if "dendrite (draw)" in self.v.layers else []
        if not paths:
            return self.say("no line drawn yet - draw it (double-click to finish), or press 'Skip'")
        self.use_drawing()
        self.walk["pos"] += 1
        self._walk_open()

    def walk_skip(self):
        if not self._walk_need():
            return
        self.walk["pos"] += 1
        self._walk_open()

    def walk_back(self):
        if not self._walk_need():
            return
        self.walk["pos"] = max(0, self.walk["pos"] - 1)
        self._walk_open()

    def _mip_layers(self):
        """2D max projections of fill (+ faint PSD) in µm, for drawing on."""
        f = self.current
        ch = f.get("channels") or {}
        self.v.layers.clear()
        self.v.dims.ndisplay = 2
        px = f["px"]
        for i, nm, cm, vis in ((ch.get("psd"), "PSD", "magenta", False), (ch.get("fill"), "fill", "gray", True)):
            if i is None:
                continue
            a, px, _, n = stack_io.read_channel(f["path"], i, f["series"])
            m = a.max(0)
            blind = bool(self.walk and self.walk["blind"])     # channel names can give the condition away
            self.v.add_image(m, name=f"{nm} projection" if blind else f"{nm} projection: {n}", scale=(px, px), blending="additive", colormap=cm,
                             visible=vis, opacity=1.0 if nm == "fill" else 0.5,
                             contrast_limits=(float(np.percentile(m, 0.5)), float(np.percentile(m, 99.8)) + 1e-6))
        return px

    def draw_dendrite(self):
        if not self._need():
            return
        f = self.current
        if f.get("problem") and "no dendrite drawn" not in f["problem"]:
            return self.say("cannot open: " + f["problem"])
        px = self._mip_layers()
        data = [np.asarray(f["axis_path"], float)] if f.get("axis_path") else []
        lay = self.v.add_shapes(data, shape_type="path", name="dendrite (draw)", scale=(px, px),
                                edge_color="yellow", edge_width=max(2.0, 0.25 / px))
        lay.mode = "add_path"
        self.v.layers.selection.active = lay
        self.v.reset_view()
        self.say("click along the dendrite you want (one click per bend), DOUBLE-click to finish, "
                 "then press 'Use this drawing'")

    def use_drawing(self):
        if not self._need():
            return
        if "dendrite (draw)" not in self.v.layers:
            return self.say("press 'Draw the dendrite' first")
        paths = [np.asarray(d)[:, -2:] for d in self.v.layers["dendrite (draw)"].data if len(d) >= 2]
        if not paths:
            return self.say("no line drawn yet (click along the dendrite, double-click to finish)")
        p = paths[-1]                    # the line drawn last (a redraw replaces the earlier line)
        self.current["axis_path"] = [[round(float(y), 2), round(float(x), 2)] for y, x in p]
        self._after_axis_change()
        if len(paths) > 1:
            self.say(f"{len(paths)} lines on the layer - the one drawn LAST is used (one dendrite per stack)")
        else:
            self.say("dendrite stored; press 'Preview' to check it, or 'Analyse this stack'")

    def clear_drawing(self):
        if not self._need():
            return
        self.current.pop("axis_path", None)
        if "dendrite (draw)" in self.v.layers:
            self.v.layers.remove("dendrite (draw)")
        self._after_axis_change()
        self.say("drawing removed - this stack uses the automatic dendrite")

    def _after_axis_change(self):
        P.refresh(self.cfg)
        self._fill_table()
        self._axis_text()
        if self.cfg.get("output"):
            os.makedirs(self.cfg["output"], exist_ok=True)
            P.save_config(self.cfg, os.path.join(self.cfg["output"], "spinepsd_config.json"))

    def _show_axis(self, csv, name, color):
        if not csv or not os.path.exists(csv):
            return
        A = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
        px = self.current["px"]
        if name in self.v.layers:
            self.v.layers.remove(name)
        if self.v.layers and self.v.layers[0].ndim == 3:     # results view: iso grid, 3D axis as dots
            step = max(1, int(round(0.3 / px)))
            self.v.add_points(A[::step], name=name, scale=(px,) * 3, size=max(2.0, 0.12 / px), face_color=color,
                              border_width=0, out_of_slice_display=True)
        else:
            self.v.add_shapes([A[:, 1:]], shape_type="path", name=name, scale=(px, px), edge_color=color,
                              edge_width=max(2.0, 0.15 / px))

    def preview_axis(self):
        if not self._need():
            return
        self._from_ui()
        P.refresh(self.cfg)
        f = self.current
        if f.get("problem") and "no dendrite drawn" not in f["problem"]:
            return self.say("cannot run: " + f["problem"])
        if "dendrite (draw)" not in self.v.layers:
            self._mip_layers()
        box = {}

        def job(r):
            box["csv"] = r.preview_axis(f)

        def done():
            if not box.get("csv"):
                return self.say("no dendrite found - see the log in tab 5; try drawing it")
            self._show_axis(box["csv"], "dendrite that will be used", "cyan")
            self.say(("your line, snapped onto the dendrite centre (cyan)" if f.get("axis_path")
                      else "automatic dendrite (cyan) - if it is the wrong neurite, draw the right one"))

        os.makedirs(self.cfg["output"], exist_ok=True)
        self._start(job, done=done, what="finding the dendrite")

    def _need(self):
        if not self.current:
            self.say("double-click a stack in tab 1 first")
            return False
        return True

    def show_raw(self):
        if not self._need():
            return
        f = self.current
        self.v.layers.clear()
        ch = f.get("channels") or {}
        role = {ch.get("fill"): "fill", ch.get("psd"): "PSD"}
        for i, n in enumerate(f.get("names") or []):
            try:
                a, px, dz, _ = stack_io.read_channel(f["path"], i, f["series"])
            except Exception as e:  # noqa: BLE001
                return self.say(f"cannot read: {e}")
            tag = f" [{role[i]}]" if i in role else ""
            self.v.add_image(a, name=f"C{i} {n}{tag}", scale=(dz, px, px), blending="additive",
                             colormap=COLORMAPS[i % len(COLORMAPS)], visible=i in role,
                             contrast_limits=(float(np.percentile(a, 0.5)), float(np.percentile(a, 99.8)) + 1e-6))
        self.v.reset_view()

    def run_one(self):
        if not self._need():
            return
        self._from_ui()
        P.refresh(self.cfg)
        if self.current.get("problem"):
            return self.say("cannot run: " + self.current["problem"])
        os.makedirs(self.cfg["output"], exist_ok=True)
        P.save_config(self.cfg, os.path.join(self.cfg["output"], "spinepsd_config.json"))
        f = self.current
        p = self._paths()
        if p and os.path.exists(os.path.join(p[0], "CURATION.txt")):
            ok = W.QMessageBox.question(
                self, "Replace hand corrections?",
                f"{f['stack']} has been corrected by hand. Analysing it again makes NEW automatic masks and "
                "replaces your corrections in the results. The corrected masks and their logs are kept in a "
                "'superseded_curation_<time>' folder inside the stack folder.\n\nAnalyse again?")
            if ok != W.QMessageBox.StandardButton.Yes:
                return self.say("not analysed; hand corrections kept")
        self._start(lambda r: [r.run_stack(f, redo=True)], done=self.show_results,
                    what=f"analysing {f['stack']} (a few minutes)")

    def _paths(self):
        f = self.current
        seg = P.stack_dir(self.cfg, f)
        st = os.path.join(seg, "spinepsd_run.json")
        if not os.path.exists(st):
            return None
        stem = stack_io.stem_of(json.load(open(st, encoding="utf-8"))["input"])
        return seg, stem

    def show_results(self):
        if not self._need():
            return
        p = self._paths()
        if not p:
            return self.say("this stack has not been analysed yet - press 'Analyse this stack'")
        import tifffile
        from segment_spines import iso_planes, to_iso
        seg, stem = p
        f = self.current
        px = f["px"]
        self._review_end()
        self.v.layers.clear()
        iso = os.path.join(seg, "isotropic")
        for i, nm in ((f["channels"]["fill"], "fill"), (f["channels"]["psd"], "PSD")):
            a, px, dz, n = stack_io.read_channel(f["path"], i, f["series"])
            a = to_iso(a, iso_planes(a.shape[0], px, dz)[0])
            self.v.add_image(a, name=f"{nm}: {n}", scale=(px,) * 3, blending="additive",
                             colormap="green" if nm == "fill" else "magenta",
                             contrast_limits=(float(np.percentile(a, 0.5)), float(np.percentile(a, 99.8)) + 1e-6))
        sh = tifffile.imread(os.path.join(iso, f"{stem}_shaft_mask_iso.tif")) > 0
        self.v.add_labels(sh.astype(np.uint8), name="shaft", scale=(px,) * 3, opacity=0.25)
        pl = os.path.join(seg, "PSD_enrichment", f"{stem}_psd_labels_on_dendrite_iso.tif")
        if os.path.exists(pl):
            self.v.add_labels(tifffile.imread(pl), name="PSD puncta (on dendrite)", scale=(px,) * 3, opacity=0.6,
                              visible=False)
        sp = tifffile.imread(os.path.join(iso, f"{stem}_spine_labels_iso.tif"))
        self.v.add_labels(sp.astype(np.int32), name="spines", scale=(px,) * 3, opacity=0.55)
        self._add_flags(seg, stem, sp, px)
        how = json.load(open(os.path.join(seg, "spinepsd_run.json"), encoding="utf-8")).get("dendrite", "automatic")
        self._show_axis(os.path.join(iso, f"{stem}_dendrite_axis_iso.csv"), f"dendrite analysed ({how})", "cyan")
        self.v.layers.selection.active = self.v.layers["spines"]
        self.v.reset_view()
        n = len(np.unique(sp)) - 1
        cur = " (hand-corrected)" if os.path.exists(os.path.join(seg, "CURATION.txt")) else ""
        self.say(f"{f['stack']}: {n} spines{cur}; {self.flag_lab.text()}")

    def _add_flags(self, seg, stem, sp, px):
        """Overlay the counting-rule flags: spines at the image edge (not counted), unstable spines and
        possibly-missed pieces from the stability check. Builds the list 'Next piece' steps through."""
        import pandas as pd
        import tifffile
        from scipy import ndimage as ndi
        c = self.cfg.get("count", {})
        self.flags, self.flag_i = [], -1
        objs = ndi.find_objects(sp)
        ctr = {i + 1: tuple((s.start + s.stop - 1) / 2 for s in o) for i, o in enumerate(objs) if o is not None}
        notes = []
        e_um = float(c.get("edge_um", 0) or 0)
        axc = os.path.join(seg, "isotropic", f"{stem}_dendrite_axis_iso.csv")
        H, W_ = sp.shape[1:]
        e = e_um / px if e_um > 0 and os.path.exists(axc) else 0.0

        def at_edge(y, x):
            return e > 0 and (y < e or y > H - 1 - e or x < e or x > W_ - 1 - e)
        if e > 0:
            edge = [i for i, (z, y, x) in ctr.items() if at_edge(y, x)]
            if edge:
                self.v.add_labels((np.isin(sp, edge) * 1).astype(np.uint8), name="near image edge (not counted)",
                                  scale=(px,) * 3, opacity=0.6, colormap={1: "#9a9a9a", None: "transparent"})
            notes.append(f"{len(edge)} at the image edge (not counted)")
        else:
            edge = []
        self.flag_edge = set(int(i) for i in edge)
        st = os.path.join(seg, f"{stem}_spine_stability.csv")
        if os.path.exists(st):
            d = pd.read_csv(st)
            bad = [int(i) for i, a, n in zip(d["spine_id"], d["found_in"], d["n_runs"])
                   if a / n < float(c.get("stable_frac", 0.75)) and int(i) not in edge]
            if bad:
                self.v.add_labels((np.isin(sp, bad) * 1).astype(np.uint8), name="unstable spines (check)",
                                  scale=(px,) * 3, opacity=0.8, colormap={1: "#eb6834", None: "transparent"})
            fd = dict(zip(d["spine_id"].astype(int), d["found_in"].astype(int)))
            self.flags += [(f"spine {i}: found in {fd[i]} of {int(d['n_runs'].iloc[0])} re-runs", ctr[i])
                           for i in bad if i in ctr]
            notes.append(f"{len(bad)} unstable")
            mp = os.path.join(seg, "isotropic", f"{stem}_possibly_missed_iso.tif")
            mc = os.path.join(seg, f"{stem}_possibly_missed.csv")
            if os.path.exists(mp) and os.path.exists(mc):
                m = pd.read_csv(mc)
                m = m[[not at_edge(y, x) for y, x in zip(m["y_px"], m["x_px"])]]
                if len(m):
                    ml = tifffile.imread(mp)
                    self.v.add_labels(np.isin(ml, m["piece"].to_numpy()).astype(np.uint8), name="possibly missed (check)",
                                      scale=(px,) * 3, opacity=0.8, colormap={1: "#e8c21a", None: "transparent"})
                self.flags += [(f"possibly missed piece {int(r.piece)}: found in {int(r.runs)} of {int(r.n_runs)} "
                                f"re-runs, {r.volume_um3:.2f} µm³", (r.z_iso, r.y_px, r.x_px)) for r in m.itertuples()]
                notes.append(f"{len(m)} possibly missed")
        elif os.path.exists(os.path.join(seg, "CURATION.txt")):
            notes.append("hand-corrected: no stability flags")
        else:
            notes.append("no stability check yet")
        for nm in ("unstable spines (check)", "possibly missed (check)"):
            if nm in self.v.layers:
                self.v.layers.move(self.v.layers.index(nm), len(self.v.layers) - 1)
        self.flag_lab.setText("; ".join(notes) + (f" - {len(self.flags)} to look at" if self.flags else ""))

    def next_flag(self):
        fl = getattr(self, "flags", [])
        if not fl:
            return self.say("nothing flagged here (or press 'Show results' first)")
        self.flag_i = (self.flag_i + 1) % len(fl)
        txt, (z, y, x) = fl[self.flag_i]
        px = self.current["px"]
        self.v.dims.set_point(0, z * px)
        self.v.camera.center = (z * px, y * px, x * px)
        self.v.camera.zoom = max(self.v.camera.zoom, 40.0)        # ~15 µm across the canvas
        self.say(f"{self.flag_i + 1}/{len(fl)}  {txt}")

    def toggle_3d(self):
        self.v.dims.ndisplay = 3 if self.v.dims.ndisplay == 2 else 2

    # ---- replayable outlines (curation.py)
    MCUT, MADD, MEND = "cut outlines (red)", "add outlines (turquoise)", "dendrite ends (points)"
    MPT = "missed spines (green points)"

    def _auto_iso(self, seg, stem, key):
        """the AUTOMATIC mask (outlines are applied to it), from the backup when the stack is curated"""
        import tifffile
        bk = os.path.join(seg, "isotropic", CS.AUTO)
        src = bk if os.path.exists(os.path.join(bk, "DONE")) else os.path.join(seg, "isotropic")
        if key == "axis":
            return np.loadtxt(os.path.join(src, f"{stem}_dendrite_axis_iso.csv"), delimiter=",", skiprows=1, ndmin=2)
        return tifffile.imread(os.path.join(src, f"{stem}_{key}_iso.tif"))

    @staticmethod
    def _contour(m):
        from skimage import measure
        cs = measure.find_contours(np.pad(m, 1).astype(float), 0.5)
        return (max(cs, key=len) - 1) if cs else np.zeros((0, 2))

    def mark_start(self):
        if not self._need():
            return
        p = self._paths()
        if not p:
            return self.say("analyse this stack first - outlines are drawn on its automatic result")
        self._review_end()
        seg, stem = p
        px = self._mip_layers()
        sp = self._auto_iso(seg, stem, "spine_labels")
        sh = self._auto_iso(seg, stem, "shaft_mask") > 0
        A = self._auto_iso(seg, stem, "axis")
        self.v.add_labels(sh.max(0).astype(np.uint8), name="shaft (automatic)", scale=(px, px), opacity=0.25)
        self.v.add_labels(sp.max(0).astype(np.int32), name="spines (automatic)", scale=(px, px), opacity=0.45)
        d = CS.load(seg) or CS.empty(list(sp.shape[1:]))
        if d.get("image_shape") is None:
            d["image_shape"] = list(sp.shape[1:])
        self.mark = dict(seg=seg, stem=stem, shape=tuple(sp.shape[1:]), axis=A, d=d, flip=False,
                         keep=d["outlines"], shown={})
        for kind, nm, col in (("cut", self.MCUT, "red"), ("add", self.MADD, "turquoise")):
            data, orig = [], []
            for j, o in enumerate(d["outlines"]):
                if o["kind"] != kind:
                    continue
                v = np.asarray(o["polygon"], float) if o.get("polygon") else \
                    self._contour(CS.rle_decode(o["rle"], self.mark["shape"]))
                if len(v) < 3:
                    continue
                data.append(v)
                orig.append(j)
                self.mark["shown"][j] = v.copy()
            lay = self.v.add_shapes(data, shape_type="polygon", name=nm, scale=(px, px), edge_color=col,
                                    face_color="transparent", edge_width=max(1.5, 0.08 / px),
                                    features={"orig": np.asarray(orig, int)})
            lay.feature_defaults["orig"] = -1
        ends = []
        for k in ("keep_from_point", "keep_to_point"):
            q = d["dendrite"].get(k)
            if q is not None:
                ends.append(np.asarray(q, float)[1:])
        self.v.add_points(np.asarray(ends).reshape(-1, 2), name=self.MEND, scale=(px, px), face_color="yellow",
                          size=max(4.0, 0.4 / px))
        self.v.add_shapes([A[:, 1:]], shape_type="path", name="dendrite (automatic)", scale=(px, px),
                          edge_color="cyan", edge_width=max(1.5, 0.1 / px))
        pts = [p["yx"] for p in d.get("points", [])]
        self.mark["pts_keep"] = list(d.get("points", []))
        lay = self.v.add_points(np.asarray(pts, float).reshape(-1, 2), name=self.MPT, scale=(px, px),
                                face_color="lime", border_color="black", size=max(5.0, 0.5 / px),
                                features={"orig": np.arange(len(pts), dtype=int)})
        lay.feature_defaults["orig"] = -1
        kf, kt = (d["dendrite"].get(k) is not None for k in ("keep_from_point", "keep_to_point"))
        if kf != kt:                          # one saved end: set the side so the saved choice is shown
            r = self._mark_range()
            if r is not None and (r[0] > 0) != kf:
                self.mark["flip"] = True
        lay = self.v.layers[self.MCUT]
        self.v.layers.selection.active = lay
        lay.mode = "add_polygon"
        self.v.reset_view()
        n_c = sum(o["kind"] == "cut" for o in d["outlines"])
        self.mark_lab.setText(f"{n_c} cut, {len(d['outlines']) - n_c} add outlines, "
                              f"{len(d.get('points', []))} missed-spine points saved"
                              + ("; part of the dendrite left out" if any(
                                  d["dendrite"].get(k) is not None for k in ("keep_from_point", "keep_to_point")) else ""))
        self.say("draw RED outlines on the 'cut' layer, TURQUOISE on the 'add' layer; click a missed spine on the "
                 "'missed spines (green points)' layer (select the layer first)")

    def _mark_range(self):
        """kept axis index range [lo, hi) from the points, or None"""
        A = self.mark["axis"]
        pts = np.asarray(self.v.layers[self.MEND].data)[:, -2:] if self.MEND in self.v.layers else np.zeros((0, 2))
        if not len(pts):
            return None
        idx = sorted(int(np.argmin(((A[:, 1:] - q) ** 2).sum(1))) for q in pts[-2:])
        if len(idx) == 2:
            return idx[0], idx[1] + 1
        i = idx[0]
        long_lo = (len(A) - i) >= i           # keep the longer side by default
        if self.mark["flip"]:
            long_lo = not long_lo
        return (i, len(A)) if long_lo else (0, i + 1)

    def mark_preview_dendrite(self):
        if not self.mark:
            return self.say("press 'Mark outlines on this stack' first")
        r = self._mark_range()
        A = self.mark["axis"]
        px = self.current["px"]
        for nm in ("dendrite kept", "dendrite left out"):
            if nm in self.v.layers:
                self.v.layers.remove(nm)
        if r is None:
            return self.say("no points on the dendrite: the whole dendrite is kept")
        lo, hi = r
        out = [A[:lo + 1, 1:]] if lo > 0 else []
        out += [A[hi - 1:, 1:]] if hi < len(A) else []
        if out:
            self.v.add_shapes(out, shape_type="path", name="dendrite left out", scale=(px, px), edge_color="gray",
                              edge_width=max(2.0, 0.15 / px))
        self.v.add_shapes([A[lo:hi, 1:]], shape_type="path", name="dendrite kept", scale=(px, px),
                          edge_color="cyan", edge_width=max(2.0, 0.15 / px))
        L = float(np.linalg.norm(np.diff(A[lo:hi], axis=0), axis=1).sum()) * px
        self.say(f"kept: axis points {lo}-{hi - 1} ({L:.1f} µm); grey part is left out")

    def mark_flip(self):
        if not self.mark:
            return self.say("press 'Mark outlines on this stack' first")
        self.mark["flip"] = not self.mark["flip"]
        self.mark_preview_dendrite()

    def _mark_collect(self):
        """outlines from the layers; an imported (raster) outline that was not moved is kept exactly"""
        from skimage.draw import polygon2mask
        m = self.mark
        d = CS.empty(m["shape"])
        d["dendrite"] = dict(keep_from_point=None, keep_to_point=None)
        for kind, nm in (("cut", self.MCUT), ("add", self.MADD)):
            lay = self.v.layers[nm]
            orig = lay.features["orig"].to_numpy() if "orig" in lay.features else [-1] * len(lay.data)
            for v, j in zip(lay.data, orig):
                v = np.asarray(v, float)[:, -2:]
                j = int(j)
                if j >= 0 and j in m["shown"] and v.shape == m["shown"][j].shape and np.allclose(v, m["shown"][j]):
                    d["outlines"].append(m["keep"][j])          # unchanged: keep the stored region exactly
                    continue
                if len(v) < 3:
                    continue
                mask = polygon2mask(m["shape"], v)
                if mask.any():
                    CS.add_outline(d, kind, mask, polygon=[[round(float(y), 2), round(float(x), 2)] for y, x in v],
                                   source="drawn in SpinePSD")
        if self.MPT in self.v.layers:
            lay = self.v.layers[self.MPT]
            orig = lay.features["orig"].to_numpy() if "orig" in lay.features else [-1] * len(lay.data)
            for q, j in zip(np.asarray(lay.data, float).reshape(-1, 2), orig):
                j = int(j)
                keep = m.get("pts_keep") or []
                if 0 <= j < len(keep) and np.allclose(q, keep[j]["yx"], atol=0.01):
                    d["points"].append(keep[j])                 # unchanged: keep it with its source
                else:
                    CS.add_point(d, q[0], q[1], source="clicked in SpinePSD")
        r = self._mark_range()
        if r is not None:
            A = m["axis"]
            lo, hi = r
            if lo > 0:
                d["dendrite"]["keep_from_point"] = [float(x) for x in A[lo]]
            if hi < len(A):
                d["dendrite"]["keep_to_point"] = [float(x) for x in A[hi - 1]]
        return d

    def mark_save(self):
        if not self.mark or self.MCUT not in self.v.layers:
            return self.say("press 'Mark outlines on this stack' first")
        d = self._mark_collect()
        CS.save(self.mark["seg"], d)
        n_c = sum(o["kind"] == "cut" for o in d["outlines"])
        self.mark_lab.setText(f"saved: {n_c} cut, {len(d['outlines']) - n_c} add outlines, "
                              f"{len(d['points'])} missed-spine points")
        self.say("outlines saved; they are applied by 'Save outlines and apply' or by 'Run' in tab 5")
        return d

    def mark_apply(self):
        if not self.mark_save():
            return
        self._from_ui()
        f = self.current
        os.makedirs(self.cfg["output"], exist_ok=True)
        P.save_config(self.cfg, os.path.join(self.cfg["output"], "spinepsd_config.json"))
        self._start(lambda r: [r.run_stack(f)], done=self.show_results,
                    what=f"applying outlines to {f['stack']}, re-measuring")

    def mark_walk_start(self):
        if not self.cfg.get("files"):
            return self.say("scan a dataset in tab 1 first")
        self._from_ui()
        idx = [i for i, f in enumerate(self.cfg["files"]) if f.get("include") and not f.get("problem")
               and os.path.exists(os.path.join(P.stack_dir(self.cfg, f), "spinepsd_run.json"))]
        if not idx:
            return self.say("no analysed stacks yet - run them first (tab 5), then mark")
        blind = self.mark_blind.isChecked()
        if blind:
            np.random.default_rng().shuffle(idx)
        self.walk = dict(order=idx, pos=0, blind=blind, mode="mark")
        self._walk_open()

    def mark_walk_next(self):
        if not self.walk or self.walk.get("mode") != "mark":
            return self.say("press 'Start' in 'Mark every analysed stack in turn' first")
        if self.mark_save() is None:
            return
        self.walk["pos"] += 1
        self._walk_open()

    def save_curation(self):
        if not self._need() or "spines" not in self.v.layers:
            return self.say("show the results first (spines layer)")
        sp = np.asarray(self.v.layers["spines"].data)
        sh = np.asarray(self.v.layers["shaft"].data) if "shaft" in self.v.layers else None
        f, cfg = self.current, self.cfg
        self._start(lambda r: [P.save_curation(cfg, f, sp, sh, log=r.log)], done=self.show_results,
                    what="saving corrections, re-measuring")

    def paint_new_spine(self):
        if not self._need():
            return
        if self.rev is not None:
            return self.say("finish the 3D review first (Save or Stop), then paint")
        if "spines" not in self.v.layers:
            self.show_results()
            if "spines" not in self.v.layers:
                return
        lay = self.v.layers["spines"]
        new = int(np.max(lay.data)) + 1
        self.v.dims.ndisplay = 2
        lay.visible = True
        self.v.layers.selection.active = lay
        lay.n_edit_dimensions = 2
        lay.selected_label = new
        lay.brush_size = max(3, int(round(0.25 / self.current["px"])))
        lay.mode = "paint"
        self.say(f"painting new spine {new}: paint it on every z plane it appears in (move the z slider), "
                 "then 'Save corrections and re-measure'. Press 'Paint a new spine' again for the next one.")

    # ------------------------------------------------------------ 3D click review
    CAND = "pieces you can add (click)"

    def review_start(self):
        """Make the spines clickable in 3D: one click deletes a spine (grey), a second click brings it back.
        Nothing is written until Save; every click is kept for the log."""
        import time
        from datetime import datetime
        if not self._need():
            return
        if self.rev is not None:
            return self.say("the 3D review is already running - click spines, then Save or Stop")
        p = self._paths()
        if not p:
            return self.say("this stack has not been analysed yet - press 'Analyse this stack'")
        if "spines" not in self.v.layers:
            self.show_results()
            if "spines" not in self.v.layers:
                return
        seg, stem = p
        f = self.current
        lay = self.v.layers["spines"]
        sp = np.asarray(lay.data)
        ids = [int(i) for i in np.unique(sp) if i]
        if not ids:
            return self.say("no spines in this stack to review")
        base = {i: [float(c) for c in lay.colormap.map(np.array([i]))[0]] for i in ids}
        self.rev = dict(seg=seg, stem=stem, stack=f["stack"], condition=f["condition"], ids=ids, base=base,
                        deleted=set(), events=[], t0=time.time(), started=datetime.now().isoformat(timespec="seconds"),
                        info=P.review_info(seg, stem, getattr(self, "flag_edge", set())), added=set(), added_as={})
        sh_arr = np.asarray(self.v.layers["shaft"].data) if "shaft" in self.v.layers else np.zeros(sp.shape, np.uint8)
        cand, cinfo, cnotes = P.review_candidates(seg, stem, sp, sh_arr, f["px"],
                                                  float(self.cfg["spine"].get("min_spine_um3", 0.01)))
        self.rev.update(cand_info=cinfo, cand_notes=cnotes)
        if self.CAND in self.v.layers:
            self.v.layers.remove(self.CAND)
        if cinfo:
            cl = self.v.add_labels(cand, name=self.CAND, scale=(f["px"],) * 3, opacity=0.9)
            cl.rendering = "iso_categorical"
            cl.mode = "pan_zoom"
        for ly in self.v.layers:                      # declutter: spines + shaft + faint fill image only
            if ly.name.startswith("PSD") or "(check)" in ly.name or "image edge" in ly.name:
                ly.visible = False
            elif ly.name.startswith("fill"):
                ly.opacity = 0.15                     # faint context; the whole-field MIP otherwise dominates
        if "shaft" in self.v.layers:
            from napari.utils.colormaps import DirectLabelColormap
            shl = self.v.layers["shaft"]
            shl.colormap = DirectLabelColormap(color_dict={None: [0, 0, 0, 0], 0: [0, 0, 0, 0],
                                                           1: [0.62, 0.72, 0.85, 1.0]})
            shl.rendering = "iso_categorical"
            shl.opacity = 0.25
            shl.mode = "pan_zoom"
        lay.mode = "pan_zoom"
        lay.rendering = "iso_categorical"
        lay.opacity = 0.9
        self._review_colors()
        self.v.layers.selection.active = lay
        self.v.dims.ndisplay = 3
        self.v.reset_view()                           # then zoom onto the spines (the dendrite, not the field)
        zz, yy, xx = np.nonzero(sp)
        px = f["px"]
        lo = np.array([zz.min(), yy.min(), xx.min()]) * px
        hi = np.array([zz.max(), yy.max(), xx.max()]) * px
        field = max(sp.shape[1:]) * px
        span = max(float((hi - lo)[1:].max()), 5.0)
        self.v.camera.center = tuple((lo + hi) / 2)
        self.v.camera.zoom = self.v.camera.zoom * field / span * 0.85
        if self._review_mouse not in self.v.mouse_drag_callbacks:
            self.v.mouse_drag_callbacks.append(self._review_mouse)
        self._review_text()
        self.say("3D review: click a spine to delete it, a yellow piece to add it; click again to undo")

    def _review_mouse(self, viewer, event):
        """A click (press + release without moving) picks the first spine along the line of sight.
        A drag is a rotation and is ignored."""
        if self.rev is None or viewer.dims.ndisplay != 3 or getattr(event, "button", 1) != 1 \
                or "spines" not in viewer.layers or event.modifiers:
            return
        pos, vd, dd = event.position, event.view_direction, list(event.dims_displayed)
        p0 = np.asarray(getattr(event, "pos", (0, 0)), float)
        moved = False
        yield
        while event.type == "mouse_move":
            if np.hypot(*(np.asarray(getattr(event, "pos", p0), float) - p0)) > 4:
                moved = True
            yield
        if moved or self.rev is None:
            return
        kind, val = self._review_pick(viewer, pos, vd, dd)
        if kind == "piece":
            self.review_toggle_piece(val)
        else:
            self.review_toggle(val)

    def _review_pick(self, viewer, pos, vd, dd):
        """First spine OR visible addable piece along the line of sight (near to far), in data voxels."""
        lay = viewer.layers["spines"]
        s, e = lay.get_ray_intersections(pos, vd, dd, world=True)
        if s is None or e is None:
            return None, 0
        s, e = np.asarray(s, float), np.asarray(e, float)
        n = int(np.ceil(np.linalg.norm(e - s) / 0.5)) + 2
        pts = np.round(np.linspace(s, e, n)).astype(int)
        pts = np.clip(pts, 0, np.array(lay.data.shape) - 1)
        idx = tuple(pts.T)
        v_sp = np.asarray(lay.data)[idx]
        cl = viewer.layers[self.CAND] if self.CAND in viewer.layers else None
        v_c = np.asarray(cl.data)[idx] if cl is not None and cl.visible else np.zeros_like(v_sp)
        hit = np.nonzero((v_sp > 0) | (v_c > 0))[0]
        if not len(hit):
            return None, 0
        k = hit[0]
        return ("spine", int(v_sp[k])) if v_sp[k] else ("piece", int(v_c[k]))

    def review_toggle(self, i):
        import time
        from datetime import datetime
        R = self.rev
        if R is None:
            return
        if not i:
            return self._review_text(note="nothing under the mouse - rotate so the spine or piece is in front")
        d = R["deleted"]
        act = "restore" if i in d else "delete"
        (d.discard if act == "restore" else d.add)(i)
        R["events"].append(dict(time=datetime.now().isoformat(timespec="seconds"),
                                seconds_into_review=round(time.time() - R["t0"], 1), spine_id=i, action=act))
        self._review_colors()
        self._review_text(i)

    def review_toggle_piece(self, c):
        import time
        from datetime import datetime
        R = self.rev
        if R is None or not c:
            return
        act = "remove_added" if c in R["added"] else "add"
        (R["added"].discard if act == "remove_added" else R["added"].add)(c)
        ci = R["cand_info"].get(c, {})
        R["events"].append(dict(time=datetime.now().isoformat(timespec="seconds"),
                                seconds_into_review=round(time.time() - R["t0"], 1), spine_id="",
                                action=act, piece=c, piece_source=ci.get("source", ""),
                                piece_reason=ci.get("reason", "")))
        self._review_colors()
        self._review_text(piece=c)

    def review_toggle_cand(self):
        if self.rev is None or self.CAND not in self.v.layers:
            return self.say("no pieces to add (start the 3D review; older analyses only offer detached heads "
                            "and possibly-missed pieces)")
        cl = self.v.layers[self.CAND]
        cl.visible = not cl.visible
        self.say("pieces you can add: " + ("shown" if cl.visible else "hidden (not clickable)"))

    def review_restore_all(self):
        import time
        from datetime import datetime
        R = self.rev
        if R is None or not (R["deleted"] or R["added"]):
            return self.say("nothing deleted or added")
        R["events"].append(dict(time=datetime.now().isoformat(timespec="seconds"),
                                seconds_into_review=round(time.time() - R["t0"], 1), spine_id="all",
                                action="restore_all"))
        R["deleted"].clear()
        R["added"].clear()
        self._review_colors()
        self._review_text()

    def _review_colors(self):
        from napari.utils.colormaps import DirectLabelColormap
        R = self.rev
        cd = {None: [0, 0, 0, 0], 0: [0, 0, 0, 0]}
        for i, c in R["base"].items():
            cd[i] = [0.55, 0.55, 0.55, 0.25] if i in R["deleted"] else c
        self.v.layers["spines"].colormap = DirectLabelColormap(color_dict=cd)
        if self.CAND in self.v.layers:
            cc = {None: [0, 0, 0, 0], 0: [0, 0, 0, 0]}
            for c in R["cand_info"]:
                cc[c] = [1.0, 1.0, 1.0, 1.0] if c in R["added"] else [0.98, 0.82, 0.10, 0.55]
            self.v.layers[self.CAND].colormap = DirectLabelColormap(color_dict=cc)

    def _review_text(self, i=None, note="", piece=None):
        R = self.rev
        if R is None:
            return self.rev_lab.setText("")
        n = len(R["ids"])
        dl = sorted(R["deleted"])
        t = [f"{R['stack']}: {n - len(dl)} of {n} spines kept, {len(dl)} deleted, {len(R['added'])} added.",
             "Pieces you can add: " + "; ".join(R["cand_notes"]) + "."]
        if i:
            s = R["info"].get(i, {})
            t.append(f"Spine {i} {'DELETED' if i in R['deleted'] else 'kept'}: " + P.review_describe(s))
        if piece:
            t.append(f"Piece {piece} {'ADDED' if piece in R['added'] else 'not added'}: "
                     + P.candidate_describe(R["cand_info"].get(piece, {"volume_um3": 0})))
        if note:
            t.append(note)
        if dl:
            t.append("Deleted: " + ", ".join(map(str, dl)))
        self.rev_lab.setText("\n".join(t))

    def review_save(self):
        R = self.rev
        if R is None:
            return self.say("press 'Start 3D review' first")
        if not self._need() or "spines" not in self.v.layers:
            return self.say("show the results first (spines layer)")
        sp = np.asarray(self.v.layers["spines"].data).copy()
        sh = np.asarray(self.v.layers["shaft"].data) if "shaft" in self.v.layers else None
        fin = sp.copy()
        fin[np.isin(fin, sorted(R["deleted"]))] = 0
        if R["added"]:
            cand = np.asarray(self.v.layers[self.CAND].data)
            nxt = int(sp.max()) + 1
            for c in sorted(R["added"]):
                fin[(cand == c) & (fin == 0)] = nxt
                R["added_as"][c] = nxt
                nxt += 1
        msg = P.review_write_logs(R, sp, sh, fin)
        f, cfg = self.current, self.cfg
        self._review_end()
        self.rev_lab.setText(msg)
        if not (R["deleted"] or R["added"]):
            return self.say(msg)
        self._start(lambda r: [P.save_curation(cfg, f, fin, sh, log=r.log)], done=self.show_results,
                    what="3D review: saving deletions and additions, re-measuring")

    def review_stop(self):
        if self.rev is None:
            return self.say("no 3D review running")
        self._review_end()
        self.show_results()
        self.say("3D review stopped; nothing saved")

    def _review_end(self):
        if self.rev is not None and hasattr(self, "rev_lab"):
            self.rev_lab.setText("")
        self.rev = None
        if hasattr(self, "v") and self.CAND in self.v.layers:
            self.v.layers.remove(self.CAND)

    # ------------------------------------------------------------ tab 5
    def _tab_run(self):
        w = W.QWidget()
        l = W.QVBoxLayout(w)
        self.redo = W.QCheckBox("re-analyse stacks that are already done")
        self.redo.setToolTip("Stacks are re-run automatically when their settings changed; tick to force it.")
        self.render = W.QCheckBox("also make a 3D movie per stack (slow)")
        l.addWidget(self.redo)
        l.addWidget(self.render)
        h = W.QHBoxLayout()
        self.go = W.QPushButton("Run all")
        self.go.clicked.connect(self.run_all)
        stop = W.QPushButton("Stop")
        stop.clicked.connect(self.stop)
        summ = W.QPushButton("Summary only")
        summ.setToolTip("re-make statistics, figures and workbook from what is already analysed")
        summ.clicked.connect(self.summary_only)
        for b in (self.go, stop, summ):
            h.addWidget(b)
        l.addLayout(h)
        self.bar = W.QProgressBar()
        l.addWidget(self.bar)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        l.addWidget(self.log, 1)
        h2 = W.QHBoxLayout()
        for txt, fn in (("Open results folder", self.open_results), ("Show figure", self.show_fig)):
            b = W.QPushButton(txt)
            b.clicked.connect(fn)
            h2.addWidget(b)
        l.addLayout(h2)
        l.addWidget(label("Mark on a sheet instead (paper or any drawing program)", bold=True))
        l.addWidget(hint("Makes one image with every analysed stack (raw | automatic masks). Draw RED around what is "
                         "not a spine, TURQUOISE around a missed spine, save it without cropping or resizing, then "
                         "import it: the marks become outlines (tab 4, section 3), applied by 'Run all'."))
        self.sheet_blind = W.QCheckBox("blind sheet (random order, stacks numbered only)")
        self.sheet_blind.setChecked(True)
        l.addWidget(self.sheet_blind)
        h3 = W.QHBoxLayout()
        for txt, fn in (("Make marking sheet", self.sheet_make), ("Import marked sheet…", self.sheet_import),
                        ("Import missed-spine points (CSV)…", self.points_import)):
            b = W.QPushButton(txt)
            b.clicked.connect(fn)
            h3.addWidget(b)
        l.addLayout(h3)
        return w

    def _cfg_saved(self):
        self._from_ui()
        os.makedirs(self.cfg["output"], exist_ok=True)
        p = os.path.join(self.cfg["output"], "spinepsd_config.json")
        P.save_config(self.cfg, p)
        return p

    def sheet_make(self):
        import marking_sheet
        p, blind = self._cfg_saved(), self.sheet_blind.isChecked()
        box = {}
        self._start(lambda r: box.setdefault("out", marking_sheet.make(p, blind)),
                    done=lambda: self.say(f"marking sheet written to {box.get('out')}"), what="making the marking sheet")

    def sheet_import(self):
        import marking_sheet
        p = self._cfg_saved()
        q, _ = W.QFileDialog.getOpenFileName(self, "Marked sheet", os.path.join(self.cfg["output"], "Marking_Sheet"),
                                             "Images (*.tif *.tiff *.png)")
        if not q:
            return
        ok = W.QMessageBox.question(self, "Replace outlines?", "Importing replaces the saved outlines of every stack "
                                    "on the sheet with the marks on it (the dendrite setting is kept). Continue?")
        if ok != W.QMessageBox.StandardButton.Yes:
            return
        try:
            rows = marking_sheet.import_marks(p, q)
        except SystemExit as e:
            return self.say(str(e))
        self.say(f"{len(rows)} stacks: {sum(r[1] for r in rows)} cut, {sum(r[2] for r in rows)} add outlines saved - "
                 "press 'Run all' to apply them")

    def points_import(self):
        """CSV with x, y (image pixels), stack (+ construct): one row = one missed spine (green point)."""
        p = self._cfg_saved()
        q, _ = W.QFileDialog.getOpenFileName(self, "Missed-spine points", self.cfg["output"], "CSV (*.csv)")
        if not q:
            return
        ok = W.QMessageBox.question(self, "Replace points?", "Importing replaces the saved missed-spine points of "
                                    "every stack named in the file (outlines and dendrite are kept). Continue?")
        if ok != W.QMessageBox.StandardButton.Yes:
            return
        try:
            rows, missing = CS.import_points_to_project(P.load_config(p), q, stack_dir=P.stack_dir)
        except SystemExit as e:
            return self.say(str(e))
        self.say(f"{len(rows)} stacks: {sum(r[1] for r in rows)} points saved"
                 + (f"; NOT matched (stack not analysed or name differs): {missing}" if missing else "")
                 + " - press 'Run all' to apply them")

    def run_all(self):
        self._from_ui()
        P.refresh(self.cfg)
        self._fill_table()
        n = sum(1 for f in self.cfg.get("files", []) if f.get("include") and not f.get("problem"))
        if not n:
            return self.say("nothing to run - scan a dataset and check the channels")
        redo = self.redo.isChecked()
        self._start(lambda r: r.run(redo=redo), done=self._finished, what=f"running {n} stacks")

    def summary_only(self):
        self._from_ui()
        self._start(lambda r: r.postprocess(), done=self._finished, what="summary")

    def stop(self):
        if self.runner:
            self.runner.cancel()
            self.say("stopping after the current step …")

    def _finished(self):
        self._fill_table()
        self.show_fig()

    def open_results(self):
        d = os.path.join(self.cfg["output"], "Results")
        open_path(d if os.path.isdir(d) else self.cfg["output"])

    def show_fig(self):
        import glob
        figs = sorted(glob.glob(os.path.join(self.cfg["output"], "Results", "Fig1_enrichment_*.png")))
        if figs:
            for f in figs:
                open_path(f)

    # ------------------------------------------------------------ worker
    def _start(self, job, done=None, what="working"):
        if self.worker is not None:
            return self.say("already running - wait or press Stop")
        q = queue.Queue()
        cfg = self.cfg

        def prog(i, n, lab):
            q.put(("progress", (i, n, lab)))

        self.runner = P.Runner(cfg, log=lambda s: q.put(("log", s)), progress=prog)
        runner = self.runner

        @thread_worker
        def work():
            box = {}

            def target():
                try:
                    job(runner)
                except Exception as e:  # noqa: BLE001
                    box["err"] = e

            t = threading.Thread(target=target, daemon=True)
            t.start()
            while t.is_alive() or not q.empty():
                try:
                    yield q.get(timeout=0.2)
                except queue.Empty:
                    pass
            if "err" in box:
                yield ("log", f"ERROR: {box['err']}")

        self.say(what + " …")
        self.log.appendPlainText(f"--- {what}")
        wk = work()
        wk.yielded.connect(self._on_msg)

        def fin():
            self.worker = None
            self.runner = None
            self.say("done")
            if done:
                try:
                    done()
                except Exception as e:  # noqa: BLE001
                    self.say(f"could not show results: {e}")

        wk.finished.connect(fin)
        self.worker = wk
        wk.start()

    def _on_msg(self, m):
        kind, val = m
        if kind == "log":
            self.log.appendPlainText(str(val))
        else:
            i, n, lab = val
            self.bar.setMaximum(max(1, n))
            self.bar.setValue(i)
            self.bar.setFormat(f"{i}/{n}  {lab}")

    # ------------------------------------------------------------ config <-> ui
    def _to_ui(self):
        c = self.cfg
        self.ds.setText(c.get("dataset", ""))
        self.out.setText(c.get("output", ""))
        self.strip.setText(c.get("condition_strip") or "")
        self.nre.setText(c.get("neuron_regex") or "")
        self.minp.setValue(int(c.get("min_psds", 3)))
        self.skipraw.setChecked(bool(c.get("skip_raw_airyscan", True)))
        self.reqdraw.setChecked(bool(c.get("require_drawn")))
        self._roles_to_ui()
        for (grp, k), e in self.pw.items():
            v = c[grp].get(k)
            if isinstance(e, W.QCheckBox):
                e.setChecked(bool(v))
            elif isinstance(e, W.QComboBox):
                e.setCurrentText(str(v))
            elif isinstance(e, W.QLineEdit):
                e.setText(str(v))
            else:
                e.setValue(v)
        if hasattr(self, "render"):
            self.render.setChecked(bool(c.get("render")))

    def _from_ui(self):
        c = self.cfg
        c["dataset"] = self.ds.text().strip()
        c["output"] = self.out.text().strip() or os.path.join(c["dataset"], "Analysis_SpinePSD")
        old = (c.get("condition_strip"), c.get("neuron_regex"), c.get("skip_raw_airyscan"), c.get("require_drawn"))
        c["condition_strip"] = self.strip.text()
        c["neuron_regex"] = self.nre.text()
        c["min_psds"] = self.minp.value()
        c["skip_raw_airyscan"] = self.skipraw.isChecked()
        c["require_drawn"] = self.reqdraw.isChecked()
        c["control"] = self.control.currentText() or c.get("control")
        c["roles"] = dict(fill=self.fill_row.value(), psd=self.psd_row.value(),
                          measure=[r.value() for r in self.meas_rows])
        for (grp, k), e in self.pw.items():
            if isinstance(e, W.QCheckBox):
                c[grp][k] = e.isChecked()
            elif isinstance(e, W.QComboBox):
                c[grp][k] = e.currentText()
            elif isinstance(e, W.QLineEdit):
                c[grp][k] = e.text()
            else:
                c[grp][k] = e.value()
        c["render"] = self.render.isChecked()
        if c.get("files") and old != (c["condition_strip"], c["neuron_regex"], c["skip_raw_airyscan"],
                                   c["require_drawn"]):
            P.refresh(c)
            self._fill_table()

    def say(self, s):
        self.status.setText(s)


def main():
    cfg = None
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        cfg = P.load_config(sys.argv[1])
        P.refresh(cfg)
    v = napari.Viewer(title="SpinePSD - 3D spine + PSD analysis")
    w = SpinePSD(v, cfg)
    v.window.add_dock_widget(w, name="SpinePSD", area="right")
    napari.run()


if __name__ == "__main__":
    main()
