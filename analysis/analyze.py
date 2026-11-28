#!/usr/bin/env python
"""Task 10: regenerate every table, figure and the written summary from the saved episode logs.

  python analysis/analyze.py                                    # reads outputs/eval_ensemble, writes outputs/analysis
  python analysis/analyze.py --results PATH --out PATH --boot 2000

Needs only numpy, scipy and matplotlib (all in the `octo` env). Runs with whatever is on disk: a method or
setting that has not been run yet is skipped and listed in the report, so you can run it while the
ensemble is still being evaluated. See analysis/README.md for what every output means.

Planned analyses (from the Task 10 issue): success with Wilson intervals, paired McNemar tests, robustness
plots, H2 failure prediction (AUROC with the max and the mean of the disagreement) and risk-coverage curves,
and the ensemble-size curve. Everything else (camera comparison, difference-in-differences for H1,
windowed scores, member diversity, per-task) is EXPLORATORY and labelled so in the report.

Unit of resampling: the (task, initial state) pair. The same 200 pairs appear in every setting and method,
so bootstrap intervals resample pairs and keep every setting and method together.
"""

import argparse
import csv
import math
import os
import pickle
import re
import sys
import time
from collections import OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_utils as su

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False

CAMERAS = ("main", "wrist", "both")
CORRS = ("gaussian_noise", "motion_blur", "jpeg_compression", "occlusion")
LANGS = ("paraphrase", "typo", "empty")
SCORES = ("dmean", "dmax", "dmean_w", "dmax_w", "gsplit_mean", "length")
SCORE_NOTE = {
    "dmean": "mean disagreement over the whole episode",
    "dmax": "max disagreement over the whole episode",
    "dmean_w": "mean disagreement over the first W steps",
    "dmax_w": "max disagreement over the first W steps",
    "gsplit_mean": "mean gripper vote split over the whole episode",
    "length": "episode length (reference only: failures are timeouts, so this is nearly a perfect label)",
}


# ============================================================================ small helpers
def rnd(x, nd=6):
    if isinstance(x, (float, np.floating)):
        return "" if (math.isnan(x) or math.isinf(x)) else round(float(x), nd)
    return x


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: rnd(r.get(k, "")) for k in fields})


def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}%"


def num(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def pval(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(rows, cols, heads=None):
    heads = heads or cols
    out = ["| " + " | ".join(heads) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def disp(label):
    if label == "single1_mean":
        return "single×1 (member mean)"
    m = re.fullmatch(r"single(\d+)_m(\d+)", label)
    if m:
        return f"single×{m.group(1)} (m{m.group(2)})"
    m = re.fullmatch(r"ensemble(\d+)", label)
    if m:
        return f"ensemble×{m.group(1)}"
    return label


def label_key(label):
    m = re.fullmatch(r"(single1|single5|ensemble)(\d*)(?:_m(\d+))?", label)
    if not m:
        return (9, 0, 0, label)
    order = {"single1": 0, "single5": 1, "ensemble": 2}[m.group(1)]
    return (order, int(m.group(2) or 0), int(m.group(3) or 0), label)


# ============================================================================ loading
class Setting:
    def __init__(self, name, kind, camera, corruption, severity):
        self.name, self.kind, self.camera, self.corruption, self.severity = name, kind, camera, corruption, severity

    def key(self):
        if self.kind == "clean":
            return (0, 0, 0, 0)
        if self.kind == "corruption":
            return (1, CAMERAS.index(self.camera) if self.camera in CAMERAS else 9, CORRS.index(self.corruption) if self.corruption in CORRS else 9, self.severity)
        return (2, LANGS.index(self.name) if self.name in LANGS else 9, 0, 0)


def setting_of(r):
    if r["corruption"] not in (None, "none"):
        return Setting(r["setting"], "corruption", r.get("camera") or "main", r["corruption"], int(r.get("severity") or 0))
    if r.get("instr", "original") != "original":
        return Setting(r["setting"], "language", None, "none", 0)
    return Setting(r["setting"], "clean", None, "none", 0)


def slim(r, label):
    steps = r.get("steps") or []
    return {
        "label": label,
        "setting": r.get("setting"),
        "condition": r.get("condition"),
        "task": int(r["task_id"]),
        "task_name": r.get("task_name", f"task{r['task_id']}"),
        "init": int(r["init_state"]),
        "success": bool(r["success"]),
        "length": int(r["length"]),
        "corruption": r.get("corruption", "none"),
        "camera": r.get("camera"),
        "severity": int(r.get("severity") or 0),
        "instr": r.get("instruction_setting", "original"),
        "ckpt": r.get("checkpoint_id"),
        "step_loaded": r.get("step"),
        "rules": r.get("rules_version"),
        "cver": r.get("corruption_version"),
        "seed": r.get("seed"),
        "dmean": float(r.get("disagreement_mean", np.nan)),
        "dmax": float(r.get("disagreement_max", np.nan)),
        "elapsed": r.get("elapsed_sec"),
        "d": np.array([s["disagreement"] for s in steps], dtype=np.float32),
        "g": np.array([s.get("gripper_split", np.nan) for s in steps], dtype=np.float32),
        "st": np.array([s["step"] for s in steps], dtype=np.int32),
    }


def load_records(root, cache_path, use_cache):
    import json

    files = sorted(root.glob("*/*/task*_init*.json"))
    fp = (len(files), sum(f.stat().st_size for f in files), max((f.stat().st_mtime_ns for f in files), default=0))
    if use_cache and cache_path.exists():
        try:
            with open(cache_path, "rb") as fh:
                cached = pickle.load(fh)
            if cached.get("fingerprint") == fp:
                print(f"using cached episodes ({len(files)} files; --no-cache to reread)")
                return cached["recs"], len(files)
        except Exception:
            pass
    recs = []
    t0 = time.time()
    for i, f in enumerate(files):
        try:
            r = json.loads(f.read_text())
        except Exception as e:
            print(f"  unreadable file skipped: {f} ({e})")
            continue
        r.setdefault("setting", f.parent.parent.name)
        s = slim(r, f.parent.name)
        s["dir_setting"] = f.parent.parent.name
        recs.append(s)
        if (i + 1) % 5000 == 0:
            print(f"  read {i + 1}/{len(files)} files ({time.time() - t0:.0f}s)")
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump({"fingerprint": fp, "recs": recs}, fh)
    return recs, len(files)


def filter_records(recs, step_arg):
    """Drop anything that must not enter the study. Returns (kept, report dict)."""
    rep = {"read": len(recs), "dropped": defaultdict(int), "notes": []}
    kept = []
    for r in recs:
        if r["ckpt"] in (None, ""):
            rep["dropped"]["no checkpoint_id (written before the corrected member 0)"] += 1
        elif r["rules"] != "v1":
            rep["dropped"][f"rules_version {r['rules']!r} (need 'v1')"] += 1
        elif r["cver"] != "v2":
            rep["dropped"][f"corruption_version {r['cver']!r} (need 'v2')"] += 1
        elif r["dir_setting"] != r["setting"]:
            rep["dropped"]["folder name differs from the setting stored in the file"] += 1
        else:
            kept.append(r)
    steps = sorted({r["step_loaded"] for r in kept}, key=lambda x: (x is None, x))
    if step_arg is not None:
        before = len(kept)
        kept = [r for r in kept if r["step_loaded"] == step_arg]
        if before - len(kept):
            rep["dropped"][f"checkpoint step other than {step_arg}"] += before - len(kept)
    elif len(steps) > 1:
        rep["notes"].append(f"WARNING: more than one checkpoint step in the logs {steps}; pass --step to choose.")
    rep["steps"] = steps
    rep["seeds"] = sorted({r["seed"] for r in kept}, key=str)
    if len(rep["seeds"]) > 1:
        rep["notes"].append(f"WARNING: several run seeds in the logs: {rep['seeds']}")
    # checkpoint-id consistency
    ids = defaultdict(set)
    for r in kept:
        ids[r["label"]].add(r["ckpt"])
    rep["ids"] = {k: sorted(v) for k, v in ids.items()}
    for lab, v in ids.items():
        if len(v) > 1:
            rep["notes"].append(f"WARNING: {lab} has episodes from {len(v)} different checkpoints: {sorted(v)}")
    member_id = {}
    for lab, v in ids.items():
        m = re.fullmatch(r"single(?:1|5)_m(\d+)", lab)
        if m and len(v) == 1:
            member_id.setdefault(int(m.group(1)), set()).add(next(iter(v)))
    for k, v in member_id.items():
        if len(v) > 1:
            rep["notes"].append(f"WARNING: member {k} has different checkpoint ids in single×1 and single×5: {sorted(v)}")
    all_member_ids = {next(iter(v)) for v in member_id.values() if len(v) == 1}
    for lab, v in ids.items():
        if lab.startswith("ensemble") and len(v) == 1:
            parts = next(iter(v)).split("+")
            if not set(parts) <= all_member_ids and all_member_ids:
                rep["notes"].append(f"WARNING: {lab} contains checkpoints that are not any evaluated single member: {parts}")
    return kept, rep


# ============================================================================ the data store
class Store:
    def __init__(self, recs, window):
        self.window = window
        self.clusters = sorted({(r["task"], r["init"]) for r in recs})
        self.C = len(self.clusters)
        self.cidx = {k: i for i, k in enumerate(self.clusters)}
        self.task_of = np.array([t for t, _ in self.clusters])
        self.task_names = {}
        self.settings = {}
        self.labels = set()
        self.cells = {}
        for r in recs:
            self.task_names[r["task"]] = r["task_name"]
            s = setting_of(r)
            self.settings.setdefault(s.name, s)
            self.labels.add(r["label"])
            cell = self.cells.get((s.name, r["label"]))
            if cell is None:
                cell = {k: np.full(self.C, np.nan) for k in ("success", "length", "dmean", "dmax", "dmean_w", "dmax_w", "gsplit_mean")}
                cell["n"] = 0
                self.cells[(s.name, r["label"])] = cell
            i = self.cidx[(r["task"], r["init"])]
            cell["success"][i] = float(r["success"])
            cell["length"][i] = r["length"]
            cell["dmean"][i] = r["dmean"]
            cell["dmax"][i] = r["dmax"]
            if len(r["d"]):
                m = r["st"] < window
                if m.any():
                    cell["dmean_w"][i] = float(r["d"][m].mean())
                    cell["dmax_w"][i] = float(r["d"][m].max())
                cell["gsplit_mean"][i] = float(np.nanmean(r["g"])) if np.isfinite(r["g"]).any() else np.nan
            cell["n"] += 1
        self.sorted_settings = sorted(self.settings.values(), key=lambda s: s.key())
        self.members = sorted([l for l in self.labels if re.fullmatch(r"single1_m\d+", l)], key=label_key)

    def complete(self, sname, label):
        if label == "single1_mean":
            return self.success(sname, label) is not None
        c = self.cells.get((sname, label))
        return c is not None and c["n"] == self.C and not np.isnan(c["success"]).any()

    def success(self, sname, label):
        return self.field(sname, label, "success")

    def field(self, sname, label, name):
        if label == "single1_mean":
            if name != "success":
                return None
            arrs = [self.cells[(sname, m)]["success"] for m in self.members if self.complete(sname, m)]
            return np.mean(arrs, axis=0) if len(arrs) >= 3 else None
        if not self.complete(sname, label):
            return None
        return self.cells[(sname, label)][name]

    def members_complete(self, sname):
        return [m for m in self.members if self.complete(sname, m)]

    def n_members_used(self, sname):
        return len(self.members_complete(sname))


def make_groups(store):
    ss = store.sorted_settings
    g = OrderedDict()
    g["clean"] = [s.name for s in ss if s.kind == "clean"]
    co = [s for s in ss if s.kind == "corruption"]
    g["corrupted_all"] = [s.name for s in co]
    for cam in CAMERAS:
        g[f"camera={cam}"] = [s.name for s in co if s.camera == cam]
    for sev in (2, 4):
        g[f"severity={sev}"] = [s.name for s in co if s.severity == sev]
    for c in CORRS:
        g[f"corruption={c}"] = [s.name for s in co if s.corruption == c]
    for cam in CAMERAS:
        for c in CORRS:
            g[f"{cam}/{c}"] = [s.name for s in co if s.camera == cam and s.corruption == c]
    la = [s for s in ss if s.kind == "language"]
    g["language_all"] = [s.name for s in la]
    for s in la:
        g[f"language={s.name}"] = [s.name]
    g["all_settings"] = g["clean"] + g["corrupted_all"] + g["language_all"]
    return OrderedDict((k, v) for k, v in g.items() if v)


# ============================================================================ context shared by the analyses
class Ctx:
    def __init__(self, store, args, outdir, W, roles, rng_seed):
        self.store, self.args, self.out, self.W = store, args, outdir, W
        self.roles = roles  # {"S1": label|None, "S5": ..., "ENS": ...}
        self.main = [l for l in (roles["S1"], roles["S5"], roles["ENS"]) if l]
        if any(store.complete(s, "single1_mean") for s in store.settings):
            self.main.append("single1_mean")
        self.groups = make_groups(store)
        self.R = {}  # results for the report
        self.notes = []
        self.figures = []
        self.fake = (Path(args.results) / "FAKE_DATA.txt").exists()

    def avail(self, label, snames):
        return [s for s in snames if self.store.success(s, label) is not None]

    def common(self, labels, snames):
        return [s for s in snames if all(self.store.success(s, l) is not None for l in labels)]

    def vec(self, label, snames):
        """Per-cluster success averaged over the given settings (settings must be complete for label)."""
        return np.mean([self.store.success(s, label) for s in snames], axis=0)

    def table(self, name, rows, fields=None):
        write_csv(self.out / "tables" / f"{name}.csv", rows, fields)

    def savefig(self, fig, name):
        path = self.out / "figures" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.fake:
            fig.text(0.5, 0.5, "SYNTHETIC DATA", ha="center", va="center", fontsize=40, color="red", alpha=0.18, rotation=25)
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        self.figures.append(name)


COLORS = {"S1": "#4c78a8", "S5": "#f58518", "ENS": "#54a24b", "single1_mean": "#8c8c8c"}


def color_of(ctx, label):
    for role in ("S1", "S5", "ENS"):
        if ctx.roles[role] == label:
            return COLORS[role]
    return COLORS.get(label, "#b279a2")


# ============================================================================ 1. per-setting success and paired comparisons
def analysis_success(ctx):
    st = ctx.store
    rows = []
    labels = sorted(st.labels, key=label_key) + (["single1_mean"] if "single1_mean" in ctx.main else [])
    for s in st.sorted_settings:
        for lab in labels:
            if lab == "single1_mean":
                v = st.success(s.name, lab)
                if v is None:
                    continue
                boot = su.weighted_mean_boot(v, ctx.W)
                lo, hi = su.percentile_ci(boot)
                rows.append(dict(setting=s.name, kind=s.kind, camera=s.camera or "", corruption=s.corruption, severity=s.severity,
                                 method=lab, n=st.C, successes="", rate=v.mean(), ci_lo=lo, ci_hi=hi, ci_type="bootstrap",
                                 complete=True, n_members=st.n_members_used(s.name)))
                continue
            cell = st.cells.get((s.name, lab))
            if cell is None:
                continue
            ok = ~np.isnan(cell["success"])
            n = int(ok.sum())
            k = int(np.nansum(cell["success"]))
            lo, hi = su.wilson(k, n)
            succ = ok & (cell["success"] == 1)
            fail = ok & (cell["success"] == 0)
            rows.append(dict(
                setting=s.name, kind=s.kind, camera=s.camera or "", corruption=s.corruption, severity=s.severity,
                method=lab, n=n, successes=k, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi, ci_type="wilson",
                complete=st.complete(s.name, lab),
                mean_length=np.nanmean(cell["length"]) if n else np.nan,
                mean_length_success=np.nanmean(cell["length"][succ]) if succ.any() else np.nan,
                mean_dmean=np.nanmean(cell["dmean"]) if n else np.nan,
                mean_dmax=np.nanmean(cell["dmax"]) if n else np.nan,
                mean_dmean_success=np.nanmean(cell["dmean"][succ]) if succ.any() else np.nan,
                mean_dmean_fail=np.nanmean(cell["dmean"][fail]) if fail.any() else np.nan,
            ))
    ctx.table("success_by_setting", rows)
    ctx.R["success_rows"] = rows

    # completeness matrix for the report
    comp = []
    for lab in sorted(st.labels, key=label_key):
        row = {"method": disp(lab)}
        for gname in ("clean", "corrupted_all", "language_all"):
            ss = ctx.groups.get(gname, [])
            row[gname] = f"{sum(st.complete(s, lab) for s in ss)}/{len(ss)}"
        comp.append(row)
    ctx.R["completeness"] = comp


def comparisons(ctx):
    r = ctx.roles
    out = []
    if r["S5"] and r["S1"]:
        out.append((r["S5"], r["S1"], "S5 − S1"))
    if r["ENS"] and r["S1"]:
        out.append((r["ENS"], r["S1"], "ENS − S1"))
    if r["ENS"] and r["S5"]:
        out.append((r["ENS"], r["S5"], "ENS − S5"))
    if r["ENS"] and "single1_mean" in ctx.main:
        out.append((r["ENS"], "single1_mean", "ENS − member mean"))
    if r["S5"] and "single1_mean" in ctx.main:
        out.append((r["S5"], "single1_mean", "S5 − member mean"))
    return out


def analysis_paired(ctx):
    st = ctx.store
    rows = []
    for A, B, name in comparisons(ctx):
        block = []
        for s in st.sorted_settings:
            a, b = st.success(s.name, A), st.success(s.name, B)
            if a is None or b is None:
                continue
            n = len(a)
            row = dict(comparison=name, A=A, B=B, setting=s.name, kind=s.kind, camera=s.camera or "", corruption=s.corruption,
                       severity=s.severity, n=n, rate_A=a.mean(), rate_B=b.mean())
            if B == "single1_mean" or A == "single1_mean":
                d = a - b
                boot = su.weighted_mean_boot(d, ctx.W)
                lo, hi = su.percentile_ci(boot)
                row.update(diff=d.mean(), diff_lo=lo, diff_hi=hi, p_value=su.boot_pvalue(boot), p_type="bootstrap",
                           only_A="", only_B="", both="", neither="")
            else:
                oa = int(((a == 1) & (b == 0)).sum())
                ob = int(((a == 0) & (b == 1)).sum())
                both = int(((a == 1) & (b == 1)).sum())
                d, lo, hi = su.paired_diff_wald(oa, ob, n)
                row.update(diff=d, diff_lo=lo, diff_hi=hi, p_value=su.mcnemar_exact(oa, ob), p_type="exact McNemar",
                           only_A=oa, only_B=ob, both=both, neither=n - oa - ob - both)
            block.append(row)
        adj = su.holm([r["p_value"] for r in block]) if block else []
        for r_, p in zip(block, adj):
            r_["p_holm"] = p
        rows += block
    ctx.table("paired_by_setting", rows)
    ctx.R["paired_rows"] = rows


# ============================================================================ 2. pooled success, differences, H1
def analysis_pooled(ctx):
    st = ctx.store
    rows, drows = [], []
    for gname, snames in ctx.groups.items():
        for lab in ctx.main:
            used = ctx.avail(lab, snames)
            if not used:
                continue
            v = ctx.vec(lab, used)
            boot = su.weighted_mean_boot(v, ctx.W)
            lo, hi = su.percentile_ci(boot)
            rows.append(dict(group=gname, method=lab, n_settings=len(used), n_settings_in_group=len(snames), rate=v.mean(), ci_lo=lo, ci_hi=hi))
        for A, B, name in comparisons(ctx):
            used = ctx.common([A, B], snames)
            if not used:
                continue
            d = ctx.vec(A, used) - ctx.vec(B, used)
            boot = su.weighted_mean_boot(d, ctx.W)
            lo, hi = su.percentile_ci(boot)
            drows.append(dict(group=gname, comparison=name, n_settings=len(used), n_settings_in_group=len(snames),
                              diff=d.mean(), ci_lo=lo, ci_hi=hi, p_boot=su.boot_pvalue(boot), ci_excludes_0=(lo > 0 or hi < 0)))
    ctx.table("pooled_success", rows)
    ctx.table("pooled_differences", drows)
    ctx.R["pooled_rows"], ctx.R["pooled_diff_rows"] = rows, drows


def analysis_h1(ctx):
    """Degradation (clean minus perturbed) per method, and the difference-in-differences:
    (A − B) under perturbation minus (A − B) on clean. A positive value means A's advantage over B
    is larger when the inputs are perturbed (H1)."""
    st = ctx.store
    clean = ctx.groups.get("clean", [])
    deg, did = [], []
    if not clean:
        return
    for gname, snames in ctx.groups.items():
        if gname in ("clean", "all_settings"):
            continue
        for lab in ctx.main:
            if not ctx.avail(lab, clean):
                continue
            used = ctx.avail(lab, snames)
            if not used:
                continue
            vc, vg = ctx.vec(lab, clean), ctx.vec(lab, used)
            bd = su.weighted_mean_boot(vc, ctx.W) - su.weighted_mean_boot(vg, ctx.W)
            lo, hi = su.percentile_ci(bd)
            deg.append(dict(group=gname, method=lab, n_settings=len(used), clean_rate=vc.mean(), group_rate=vg.mean(),
                            drop=vc.mean() - vg.mean(), drop_lo=lo, drop_hi=hi,
                            retention=vg.mean() / vc.mean() if vc.mean() > 0 else np.nan))
        for A, B, name in comparisons(ctx):
            if not ctx.common([A, B], clean):
                continue
            used = ctx.common([A, B], snames)
            if not used:
                continue
            dc = ctx.vec(A, clean) - ctx.vec(B, clean)
            dg = ctx.vec(A, used) - ctx.vec(B, used)
            bc, bg = su.weighted_mean_boot(dc, ctx.W), su.weighted_mean_boot(dg, ctx.W)
            b = bg - bc
            lo, hi = su.percentile_ci(b)
            did.append(dict(group=gname, comparison=name, n_settings=len(used), advantage_clean=dc.mean(), advantage_group=dg.mean(),
                            did=dg.mean() - dc.mean(), ci_lo=lo, ci_hi=hi, p_boot=su.boot_pvalue(b), ci_excludes_0=(lo > 0 or hi < 0)))
    ctx.table("h1_degradation", deg)
    ctx.table("h1_difference_in_differences", did)
    ctx.R["deg_rows"], ctx.R["did_rows"] = deg, did


# ============================================================================ 3. language
def analysis_language(ctx):
    st = ctx.store
    clean = ctx.groups.get("clean", [])
    lang = ctx.groups.get("language_all", [])
    if not clean or not lang:
        return
    rows = []
    for lab in ctx.main:
        c = st.success(clean[0], lab)
        if c is None:
            continue
        block = []
        for s in lang:
            v = st.success(s, lab)
            if v is None:
                continue
            row = dict(method=lab, setting=s, rate_clean=c.mean(), rate=v.mean(), drop=c.mean() - v.mean())
            if lab == "single1_mean":
                bd = su.weighted_mean_boot(c - v, ctx.W)
                row.update(drop_lo=su.percentile_ci(bd)[0], drop_hi=su.percentile_ci(bd)[1], p_value=su.boot_pvalue(bd), p_type="bootstrap", ci_lo="", ci_hi="")
            else:
                oc = int(((c == 1) & (v == 0)).sum())
                ov = int(((c == 0) & (v == 1)).sum())
                d, lo, hi = su.paired_diff_wald(oc, ov, len(c))
                wl, wh = su.wilson(int(v.sum()), len(v))
                row.update(drop_lo=lo, drop_hi=hi, p_value=su.mcnemar_exact(oc, ov), p_type="exact McNemar", ci_lo=wl, ci_hi=wh,
                           only_clean=oc, only_perturbed=ov)
            block.append(row)
        adj = su.holm([b["p_value"] for b in block])
        for b, p in zip(block, adj):
            b["p_holm"] = p
        rows += block
    ctx.table("language", rows)
    ctx.R["language_rows"] = rows


# ============================================================================ 4. per-task
def analysis_per_task(ctx):
    st = ctx.store
    rows = []
    tasks = sorted(st.task_names)
    for gname in ("clean", "corrupted_all", "language_all"):
        snames = ctx.groups.get(gname, [])
        for lab in ctx.main:
            used = ctx.avail(lab, snames)
            if not used:
                continue
            arr = np.stack([st.success(s, lab) for s in used])  # (S, C)
            for t in tasks:
                m = st.task_of == t
                k = float(arr[:, m].sum())
                n = int(arr[:, m].size)
                lo, hi = su.wilson(round(k), n) if lab != "single1_mean" else (np.nan, np.nan)
                rows.append(dict(group=gname, task=t, task_name=st.task_names[t], method=lab, n_settings=len(used), n_episodes=n,
                                 rate=k / n, ci_lo=lo, ci_hi=hi))
    ctx.table("per_task", rows)
    ctx.R["per_task_rows"] = rows


# ============================================================================ 5. members and diversity
def analysis_members(ctx):
    st = ctx.store
    rows = []
    for gname in ("clean", "corrupted_all", "language_all"):
        snames = ctx.groups.get(gname, [])
        mem = [m for m in st.members if ctx.avail(m, snames) == snames]
        if len(mem) < 3 or not snames:
            continue
        per = {m: ctx.vec(m, snames) for m in mem}
        rates = np.array([per[m].mean() for m in mem])
        mean_vec = np.mean([per[m] for m in mem], axis=0)
        succ_stack = np.stack([np.stack([st.success(s, m) for s in snames]) for m in mem])  # (M, S, C)
        any_ok = (succ_stack.max(axis=0)).mean()
        maj = (succ_stack.sum(axis=0) > len(mem) / 2).mean()
        phis, kaps = [], []
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                a, b = succ_stack[i].ravel(), succ_stack[j].ravel()
                phis.append(su.phi_coefficient(1 - a, 1 - b))
                kaps.append(su.cohen_kappa(a, b))
        row = dict(group=gname, n_settings=len(snames), n_members=len(mem), member_rates=";".join(f"{m}:{r:.4f}" for m, r in zip(mem, rates)),
                   mean_member=rates.mean(), sd_member=rates.std(ddof=1), worst_member=rates.min(), best_member=rates.max(),
                   oracle_any_member_succeeds=any_ok, majority_of_members_succeeds=maj,
                   mean_failure_phi=np.nanmean(phis), mean_success_kappa=np.nanmean(kaps))
        for role in ("S5", "ENS"):
            lab = ctx.roles[role]
            if lab and ctx.avail(lab, snames) == snames:
                v = ctx.vec(lab, snames)
                row[f"{role}_rate"] = v.mean()
                if role == "ENS":
                    b_mean = su.weighted_mean_boot(v - mean_vec, ctx.W)
                    row["ENS_minus_mean_member"] = (v - mean_vec).mean()
                    row["ENS_minus_mean_member_lo"], row["ENS_minus_mean_member_hi"] = su.percentile_ci(b_mean)
                    row["ENS_minus_best_member_in_sample"] = v.mean() - rates.max()
        rows.append(row)
    ctx.table("members_diversity", rows)
    ctx.R["members_rows"] = rows


# ============================================================================ 6. ensemble size
def analysis_ensemble_size(ctx):
    st = ctx.store
    ens = sorted([l for l in st.labels if re.fullmatch(r"ensemble\d+", l)], key=label_key)
    if len(ens) < 2 and not (ens and "single1_mean" in ctx.main):
        return
    rows = []
    for gname in ("clean", "corrupted_all"):
        snames = ctx.groups.get(gname, [])
        labs = (["single1_mean"] if "single1_mean" in ctx.main else []) + ens
        used = ctx.common(labs, snames)
        if not used:
            continue
        for lab in labs:
            size = 1 if lab == "single1_mean" else int(re.sub(r"\D", "", lab))
            v = ctx.vec(lab, used)
            lo, hi = su.percentile_ci(su.weighted_mean_boot(v, ctx.W))
            rows.append(dict(group=gname, size=size, method=lab, n_settings=len(used), rate=v.mean(), ci_lo=lo, ci_hi=hi))
    ctx.table("ensemble_size", rows)
    ctx.R["size_rows"] = rows


# ============================================================================ 7. H2: failure prediction
def episode_arrays(ctx, label, snames, score, task_z=False):
    """Concatenate one method's episodes over settings: (score, fail, cluster index, setting index)."""
    st = ctx.store
    S, F, CL, SI = [], [], [], []
    for si, s in enumerate(snames):
        succ = st.success(s, label)
        if score == "length":
            sc = st.field(s, label, "length").copy()
        else:
            sc = st.field(s, label, score)
            if sc is None:
                return None
            sc = sc.copy()
        if task_z:
            for t in np.unique(st.task_of):
                m = st.task_of == t
                x = sc[m]
                if np.isfinite(x).sum() < 2:
                    continue
                sd = np.nanstd(x)
                sc[m] = (x - np.nanmean(x)) / sd if sd > 0 else 0.0
        S.append(sc)
        F.append(1.0 - succ)
        CL.append(np.arange(st.C))
        SI.append(np.full(st.C, si))
    S, F, CL, SI = (np.concatenate(a) for a in (S, F, CL, SI))
    ok = ~np.isnan(S)
    if ok.sum() == 0:
        return None
    return S[ok], F[ok], CL[ok], SI[ok]


H2_GROUPS = ("clean", "corrupted_all", "language_all", "all_settings")


def analysis_h2(ctx):
    st = ctx.store
    labs = [l for l in (ctx.roles["S5"], ctx.roles["ENS"]) if l]
    if not labs:
        return
    rows, srows, drows = [], [], []
    boots = {}
    for gname in H2_GROUPS:
        snames = ctx.common(labs, ctx.groups.get(gname, []))
        if not snames:
            continue
        for score in SCORES:
            for variant in ("raw", "taskz"):
                if variant == "taskz" and score == "length":
                    continue
                for lab in labs:
                    ep = episode_arrays(ctx, lab, snames, score, task_z=(variant == "taskz"))
                    if ep is None:
                        continue
                    s_, f_, cl_, si_ = ep
                    if f_.sum() == 0 or f_.sum() == len(f_):
                        continue
                    point, bt = su.auroc_boot(s_, f_, cl_, ctx.W)
                    lo, hi = su.percentile_ci(bt)
                    # macro average over settings
                    per_pt, per_bt = [], []
                    for si, sname in enumerate(snames):
                        m = si_ == si
                        if m.sum() == 0 or f_[m].sum() in (0, m.sum()):
                            continue
                        p1, b1 = su.auroc_boot(s_[m], f_[m], cl_[m], ctx.W)
                        per_pt.append(p1)
                        per_bt.append(b1)
                        if gname == "all_settings" and variant == "raw":
                            srows.append(dict(setting=sname, method=lab, score=score, auroc=p1, n_fail=int(f_[m].sum()), n=int(m.sum())))
                    macro = float(np.mean(per_pt)) if per_pt else np.nan
                    mb = np.nanmean(np.stack(per_bt), axis=0) if per_bt else np.full(ctx.W.shape[0], np.nan)
                    mlo, mhi = su.percentile_ci(mb)
                    boots[(gname, lab, score, variant)] = (bt, mb)
                    rows.append(dict(group=gname, method=lab, score=score, variant=variant, n_settings=len(snames), n_episodes=len(f_),
                                     n_fail=int(f_.sum()), auroc_pooled=point, pooled_lo=lo, pooled_hi=hi,
                                     auroc_macro=macro, macro_lo=mlo, macro_hi=mhi))
        # ENS - S5 difference
        if len(labs) == 2:
            for score in SCORES:
                for variant in ("raw", "taskz"):
                    ka, kb = (gname, ctx.roles["ENS"], score, variant), (gname, ctx.roles["S5"], score, variant)
                    if ka in boots and kb in boots:
                        ra = next(r for r in rows if (r["group"], r["method"], r["score"], r["variant"]) == ka)
                        rb = next(r for r in rows if (r["group"], r["method"], r["score"], r["variant"]) == kb)
                        for kind, ia, ib, pa, pb in (("pooled", 0, 0, ra["auroc_pooled"], rb["auroc_pooled"]),
                                                     ("macro", 1, 1, ra["auroc_macro"], rb["auroc_macro"])):
                            b = boots[ka][ia] - boots[kb][ib]
                            lo, hi = su.percentile_ci(b)
                            drows.append(dict(group=gname, score=score, variant=variant, kind=kind, auroc_ENS=pa, auroc_S5=pb,
                                              diff=pa - pb, ci_lo=lo, ci_hi=hi, p_boot=su.boot_pvalue(b), ci_excludes_0=(lo > 0 or hi < 0)))
    ctx.table("h2_auroc", rows)
    ctx.table("h2_auroc_by_setting", srows)
    ctx.table("h2_auroc_difference_ENS_minus_S5", drows)
    ctx.R["h2_rows"], ctx.R["h2_diff_rows"] = rows, drows

    # ---- risk-coverage
    rc_rows, aurc_rows = [], []
    rc_curves = {}
    for gname in H2_GROUPS:
        snames = ctx.common(labs, ctx.groups.get(gname, []))
        if not snames:
            continue
        aurc_boot = {}
        for score in SCORES[:-1]:  # `length` makes no sense as a confidence score
            for lab in labs:
                ep = episode_arrays(ctx, lab, snames, score)
                if ep is None:
                    continue
                s_, f_, cl_, _ = ep
                rc = su.risk_coverage(s_, 1 - f_, cl_, ctx.W)
                lo = np.percentile(rc["sel_acc_boot"], 2.5, axis=0)
                hi = np.percentile(rc["sel_acc_boot"], 97.5, axis=0)
                for c, a, l_, h_ in zip(rc["grid"], rc["sel_acc"], lo, hi):
                    rc_rows.append(dict(group=gname, method=lab, score=score, coverage=c, selective_success=a, lo=l_, hi=h_))
                alo, ahi = su.percentile_ci(rc["aurc_boot"])
                aurc_rows.append(dict(group=gname, method=lab, score=score, aurc=rc["aurc"], lo=alo, hi=ahi,
                                      overall_error=float(f_.mean()), selective_success_at_50=float(rc["sel_acc"][list(rc["grid"]).index(0.5)])))
                aurc_boot[(lab, score)] = rc["aurc_boot"]
                rc_curves[(gname, lab, score)] = rc
            if len(labs) == 2 and (ctx.roles["ENS"], score) in aurc_boot and (ctx.roles["S5"], score) in aurc_boot:
                b = aurc_boot[(ctx.roles["ENS"], score)] - aurc_boot[(ctx.roles["S5"], score)]
                lo, hi = su.percentile_ci(b)
                pa = next(r["aurc"] for r in aurc_rows if r["group"] == gname and r["method"] == ctx.roles["ENS"] and r["score"] == score)
                pb = next(r["aurc"] for r in aurc_rows if r["group"] == gname and r["method"] == ctx.roles["S5"] and r["score"] == score)
                aurc_rows.append(dict(group=gname, method="ENS − S5 (negative = ENS better)", score=score, aurc=pa - pb, lo=lo, hi=hi,
                                      overall_error="", selective_success_at_50=""))
    ctx.table("h2_risk_coverage_curves", rc_rows)
    ctx.table("h2_aurc", aurc_rows)
    ctx.R["aurc_rows"] = aurc_rows
    ctx.R["rc_curves"] = rc_curves


# ============================================================================ figures
def method_style(ctx, lab):
    return dict(color=color_of(ctx, lab), label=disp(lab), marker="o", ms=4, lw=1.6, capsize=2)


def fig_robustness(ctx):
    st = ctx.store
    co = [s for s in st.sorted_settings if s.kind == "corruption"]
    clean = ctx.groups.get("clean", [])
    if not co or not clean:
        return
    labs = ctx.main
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharey=True)
    for i, cam in enumerate(CAMERAS):
        for j, c in enumerate(CORRS):
            ax = axes[i][j]
            for k, lab in enumerate(labs):
                xs, ys, lo, hi = [], [], [], []
                v0 = st.success(clean[0], lab)
                pts = [(0, v0)] if v0 is not None else []
                for sev in (2, 4):
                    name = next((s.name for s in co if s.camera == cam and s.corruption == c and s.severity == sev), None)
                    v = st.success(name, lab) if name else None
                    if v is not None:
                        pts.append((sev, v))
                if len(pts) < 2:
                    continue
                for x, v in pts:
                    if lab == "single1_mean":
                        l_, h_ = su.percentile_ci(su.weighted_mean_boot(v, ctx.W))
                    else:
                        l_, h_ = su.wilson(int(round(v.sum())), len(v))
                    xs.append(x + 0.07 * (k - (len(labs) - 1) / 2))
                    ys.append(v.mean())
                    lo.append(v.mean() - l_)
                    hi.append(h_ - v.mean())
                ax.errorbar(xs, ys, yerr=[lo, hi], **method_style(ctx, lab))
            ax.set_title(f"{cam} camera · {c}", fontsize=10)
            ax.set_xticks([0, 2, 4])
            ax.set_xticklabels(["clean", "sev 2", "sev 4"])
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("success rate")
    h, l = axes[0][0].get_legend_handles_labels()
    if not h:
        for ax in axes.ravel():
            h, l = ax.get_legend_handles_labels()
            if h:
                break
    fig.suptitle("Success against corruption severity (95% intervals)", y=0.995, fontsize=12)
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ctx.savefig(fig, "fig_robustness")


def fig_disagreement(ctx):
    st = ctx.store
    labs = [l for l in (ctx.roles["S5"], ctx.roles["ENS"]) if l]
    co = [s for s in st.sorted_settings if s.kind == "corruption"]
    clean = ctx.groups.get("clean", [])
    if not labs or not co or not clean:
        return
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for i, cam in enumerate(CAMERAS):
        for j, c in enumerate(CORRS):
            ax = axes[i][j]
            for lab in labs:
                pts = []
                d0 = st.field(clean[0], lab, "dmean")
                if d0 is not None:
                    pts.append((0, d0))
                for sev in (2, 4):
                    name = next((s.name for s in co if s.camera == cam and s.corruption == c and s.severity == sev), None)
                    d = st.field(name, lab, "dmean") if name else None
                    if d is not None:
                        pts.append((sev, d))
                if len(pts) < 2:
                    continue
                xs = [p[0] for p in pts]
                ys = [np.nanmean(p[1]) for p in pts]
                se = [np.nanstd(p[1]) / np.sqrt(np.sum(~np.isnan(p[1]))) for p in pts]
                ax.errorbar(xs, ys, yerr=[1.96 * s for s in se], **method_style(ctx, lab))
            ax.set_title(f"{cam} camera · {c}", fontsize=10)
            ax.set_xticks([0, 2, 4])
            ax.set_xticklabels(["clean", "sev 2", "sev 4"])
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("mean disagreement")
    h, l = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        if h:
            break
    fig.suptitle("Episode-mean disagreement against corruption severity (95% interval of the mean)", y=0.995, fontsize=12)
    if h:
        fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ctx.savefig(fig, "fig_disagreement_severity")


def fig_camera(ctx):
    rows = [r for r in ctx.R.get("deg_rows", []) if r["group"] in [f"camera={c}" for c in CAMERAS]]
    if not rows:
        return
    labs = [l for l in ctx.main if any(r["method"] == l for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    w = 0.8 / len(labs)
    for k, lab in enumerate(labs):
        xs, ys, lo, hi = [], [], [], []
        for i, cam in enumerate(CAMERAS):
            r = next((r for r in rows if r["group"] == f"camera={cam}" and r["method"] == lab), None)
            if r is None:
                continue
            xs.append(i + (k - (len(labs) - 1) / 2) * w)
            ys.append(r["drop"])
            lo.append(r["drop"] - r["drop_lo"])
            hi.append(r["drop_hi"] - r["drop"])
        ax.bar(xs, ys, width=w * 0.9, yerr=[lo, hi], capsize=3, color=color_of(ctx, lab), label=disp(lab))
    ax.set_xticks(range(len(CAMERAS)))
    ax.set_xticklabels([f"{c} camera" for c in CAMERAS])
    ax.set_ylabel("drop in success vs clean\n(pooled over 4 corruptions × 2 severities)")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Which camera's corruption hurts most (95% bootstrap interval)")
    ctx.savefig(fig, "fig_camera_sensitivity")


def fig_language(ctx):
    rows = ctx.R.get("language_rows", [])
    if not rows:
        return
    labs = [l for l in ctx.main if any(r["method"] == l for r in rows)]
    names = ["clean"] + [s for s in LANGS if any(r["setting"] == s for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    w = 0.8 / len(labs)
    for k, lab in enumerate(labs):
        xs, ys = [], []
        for i, n in enumerate(names):
            if n == "clean":
                r = next((r for r in rows if r["method"] == lab), None)
                y = r["rate_clean"] if r else None
            else:
                r = next((r for r in rows if r["method"] == lab and r["setting"] == n), None)
                y = r["rate"] if r else None
            if y is None:
                continue
            xs.append(i + (k - (len(labs) - 1) / 2) * w)
            ys.append(y)
        ax.bar(xs, ys, width=w * 0.9, color=color_of(ctx, lab), label=disp(lab))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("success rate")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Instruction changes")
    ctx.savefig(fig, "fig_language")


def fig_per_task(ctx):
    rows = ctx.R.get("per_task_rows", [])
    if not rows:
        return
    groups = [g for g in ("clean", "corrupted_all", "language_all") if any(r["group"] == g for r in rows)]
    labs = [l for l in ctx.main if any(r["method"] == l for r in rows)]
    tasks = sorted({r["task"] for r in rows})
    names = {r["task"]: r["task_name"].replace("_", " ") for r in rows}
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups) + 3, 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, g in zip(axes, groups):
        M = np.full((len(tasks), len(labs)), np.nan)
        for r in rows:
            if r["group"] == g and r["method"] in labs:
                M[tasks.index(r["task"]), labs.index(r["method"])] = r["rate"]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([disp(l) for l in labs], rotation=40, ha="right", fontsize=8)
        ax.set_title(g.replace("_", " "))
        for i in range(len(tasks)):
            for j in range(len(labs)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k", fontsize=8)
    axes[0].set_yticks(range(len(tasks)))
    axes[0].set_yticklabels([f"{t}: {names[t][:38]}" for t in tasks], fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, label="success rate")
    ctx.savefig(fig, "fig_per_task")


def fig_members(ctx):
    rows = ctx.R.get("members_rows", [])
    if not rows:
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(4.8 * len(rows), 4.2), squeeze=False)
    for ax, r in zip(axes[0], rows):
        items = [kv.split(":") for kv in r["member_rates"].split(";")]
        ax.bar(range(len(items)), [float(v) for _, v in items], color="#b0b0b0")
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([k.replace("single1_", "") for k, _ in items])
        for key, col, ls in (("S5_rate", COLORS["S5"], "--"), ("ENS_rate", COLORS["ENS"], "-"),
                             ("oracle_any_member_succeeds", "#d62728", ":"), ("majority_of_members_succeeds", "#9467bd", "-.")):
            if r.get(key) not in (None, ""):
                ax.axhline(r[key], color=col, ls=ls, lw=1.6, label={"S5_rate": "single×5 (m0)", "ENS_rate": "ensemble",
                           "oracle_any_member_succeeds": "oracle (any member)", "majority_of_members_succeeds": "majority of members"}[key])
        ax.set_title(r["group"].replace("_", " "))
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("success rate")
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Individual members (bars) against combined methods", y=1.02)
    fig.tight_layout()
    ctx.savefig(fig, "fig_members")


def fig_ensemble_size(ctx):
    rows = ctx.R.get("size_rows", [])
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for g, col in (("clean", "#4c78a8"), ("corrupted_all", "#e45756")):
        rs = sorted([r for r in rows if r["group"] == g], key=lambda r: r["size"])
        if len(rs) < 2:
            continue
        ax.errorbar([r["size"] for r in rs], [r["rate"] for r in rs],
                    yerr=[[r["rate"] - r["ci_lo"] for r in rs], [r["ci_hi"] - r["rate"] for r in rs]], marker="o", color=col, capsize=3, label=g.replace("_", " "))
    ax.set_xlabel("number of members (1 = member mean)")
    ax.set_ylabel("success rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.set_title("Ensemble size")
    ctx.savefig(fig, "fig_ensemble_size")


def fig_h2(ctx):
    rows = [r for r in ctx.R.get("h2_rows", []) if r["variant"] == "raw"]
    if not rows:
        return
    groups = [g for g in H2_GROUPS if any(r["group"] == g for r in rows)]
    labs = [l for l in (ctx.roles["S5"], ctx.roles["ENS"]) if l]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups) + 1, 4.2), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        w = 0.8 / len(labs)
        for k, lab in enumerate(labs):
            xs, ys, lo, hi = [], [], [], []
            for i, sc in enumerate(SCORES):
                r = next((r for r in rows if r["group"] == g and r["method"] == lab and r["score"] == sc), None)
                if r is None:
                    continue
                xs.append(i + (k - (len(labs) - 1) / 2) * w)
                ys.append(r["auroc_pooled"])
                lo.append(r["auroc_pooled"] - r["pooled_lo"])
                hi.append(r["pooled_hi"] - r["auroc_pooled"])
            ax.bar(xs, ys, width=w * 0.9, yerr=[lo, hi], capsize=2, color=color_of(ctx, lab), label=disp(lab))
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(SCORES)))
        ax.set_xticklabels(SCORES, rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0.3, 1.02)
        ax.set_title(g.replace("_", " "))
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].set_ylabel("AUROC for predicting failure")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.suptitle("H2: how well does disagreement predict failure? ('length' is a reference, not a method)", y=1.03)
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ctx.savefig(fig, "fig_h2_auroc")


def fig_risk_coverage(ctx):
    curves = ctx.R.get("rc_curves", {})
    if not curves:
        return
    scores = ("dmean", "dmax", "dmean_w", "dmax_w")
    groups = [g for g in ("clean", "corrupted_all", "all_settings") if any(k[0] == g for k in curves)]
    labs = [l for l in (ctx.roles["S5"], ctx.roles["ENS"]) if l]
    fig, axes = plt.subplots(len(groups), len(scores), figsize=(4 * len(scores), 3.4 * len(groups)), sharey=True, squeeze=False)
    for i, g in enumerate(groups):
        for j, sc in enumerate(scores):
            ax = axes[i][j]
            for lab in labs:
                rc = curves.get((g, lab, sc))
                if rc is None:
                    continue
                col = color_of(ctx, lab)
                base = rc["sel_acc"][-1]  # overall success rate of this method
                grid = np.asarray(rc["grid"])
                ax.plot(grid, rc["sel_acc"], color=col, label=disp(lab), lw=1.8)
                ax.axhline(base, color=col, ls="--", lw=0.8, alpha=0.6)
                ax.plot(grid, np.minimum(1.0, base / grid), color=col, ls=":", lw=1.0, alpha=0.6)
            ax.set_title(f"{g.replace('_', ' ')} · {sc}", fontsize=9)
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("success rate of kept episodes")
            if i == len(groups) - 1:
                ax.set_xlabel("coverage (fraction kept, lowest disagreement first)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Risk–coverage. Solid: ranked by disagreement. Dashed (same colour): random order = the method's overall success rate. "
                 "Dotted: perfect ranking.", y=1.0, fontsize=10)
    fig.legend(h, l, loc="upper right", ncol=len(l), frameon=False, bbox_to_anchor=(0.99, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    ctx.savefig(fig, "fig_risk_coverage")


def fig_disagreement_dist(ctx):
    st = ctx.store
    labs = [l for l in (ctx.roles["S5"], ctx.roles["ENS"]) if l]
    snames = ctx.common(labs, ctx.groups.get("clean", [])) if labs else []
    if not snames:
        return
    fig, axes = plt.subplots(1, len(labs), figsize=(5 * len(labs), 3.8), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        d = st.field(snames[0], lab, "dmean")
        s = st.success(snames[0], lab)
        if d is None:
            continue
        bins = np.linspace(np.nanmin(d), np.nanmax(d), 25)
        ax.hist(d[s == 1], bins=bins, alpha=0.6, label=f"success (n={int((s == 1).sum())})", color="#54a24b")
        ax.hist(d[s == 0], bins=bins, alpha=0.6, label=f"failure (n={int((s == 0).sum())})", color="#e45756")
        ax.set_title(f"{disp(lab)} · clean")
        ax.set_xlabel("episode-mean disagreement")
        ax.legend(frameon=False)
    fig.tight_layout()
    ctx.savefig(fig, "fig_disagreement_distribution")


# ============================================================================ the written report
def clean_header_rows(ctx):
    rows = []
    for g in ("clean", "corrupted_all", "camera=main", "camera=wrist", "camera=both", "severity=2", "severity=4", "language_all"):
        row = {"group": g.replace("_", " ")}
        any_ = False
        for lab in ctx.main:
            r = next((r for r in ctx.R.get("pooled_rows", []) if r["group"] == g and r["method"] == lab), None)
            if r:
                any_ = True
                row[lab] = f"{pct(r['rate'])} [{pct(r['ci_lo'])}, {pct(r['ci_hi'])}]" + (f" ({r['n_settings']}/{r['n_settings_in_group']})" if r["n_settings"] != r["n_settings_in_group"] else "")
            else:
                row[lab] = "not run"
        if any_:
            rows.append(row)
    return rows


def write_report(ctx, frep, n_files, elapsed):
    st = ctx.store
    R = ctx.R
    L = []
    add = L.append
    if ctx.fake:
        add("> **SYNTHETIC DATA.** These logs came from `make_fake_results.py`. Nothing below is a result.\n")
    add(f"# Task 10 analysis report\n")
    add(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `analysis/analyze.py` from `{ctx.args.results}` "
        f"({n_files} episode files, {st.C} (task, initial state) pairs, {elapsed:.0f} s). "
        f"Bootstrap: {ctx.args.boot} resamples of the pairs, seed {ctx.args.seed}. Window W = {ctx.args.window} steps.\n")

    add("## 1. What the data contains\n")
    add(f"Methods found: {', '.join(disp(l) for l in sorted(st.labels, key=label_key))}. Roles used: "
        f"single×1 = `{ctx.roles['S1']}`, single×5 = `{ctx.roles['S5']}`, ensemble = `{ctx.roles['ENS']}`.\n")
    if R.get("completeness"):
        add("Complete settings per method (settings with all pairs present / settings in the group). "
            "Pooled numbers below only use settings that are complete for the method in question; the count is shown in brackets when it is smaller than the group.\n")
        add(md_table(R["completeness"], ["method", "clean", "corrupted_all", "language_all"], ["method", "clean", "corruptions (24)", "language (3)"]) + "\n")
    if frep["dropped"]:
        add("Files excluded by the filters:\n")
        for k, v in frep["dropped"].items():
            add(f"- {v} × {k}")
        add("")
    for n in frep["notes"] + ctx.notes:
        add(f"- {n}")
    if frep["notes"] or ctx.notes:
        add("")
    add(f"Checkpoint steps in the logs: {frep['steps']}. Run seeds: {frep['seeds']}.\n")

    add("## 2. Headline success rates (pooled over settings, 95% intervals)\n")
    add("Each cell is the mean of the per-setting success rates in the group, with a cluster-bootstrap interval. "
        "`member mean` is the average of the individual single×1 members, a fairer baseline for the ensemble than member 0 alone.\n")
    rows = clean_header_rows(ctx)
    if rows:
        add(md_table(rows, ["group"] + ctx.main, ["group"] + [disp(l) for l in ctx.main]) + "\n")
        if any("(" in str(v) and "/" in str(v) for r in rows for v in r.values()):
            add("**Cells ending in (k/n) cover only k of the n settings in the group, so they are not comparable with full cells in the same row** "
                "(the settings that are missing may be easier or harder). Compare methods with the differences table below, which only uses settings both methods have.\n")

    add("## 3. Method differences (pooled, planned comparisons)\n")
    add("Difference = first minus second. Intervals are cluster-bootstrap. A paired McNemar test for every individual setting is in `tables/paired_by_setting.csv` (Holm-adjusted within each comparison).\n")
    rows = []
    for r in R.get("pooled_diff_rows", []):
        if r["group"] in ("clean", "corrupted_all", "camera=main", "camera=wrist", "camera=both", "language_all"):
            rows.append(dict(group=r["group"].replace("_", " "), comparison=r["comparison"], diff=f"{100 * r['diff']:+.1f} pts",
                             ci=f"[{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]", sig="yes" if r["ci_excludes_0"] else "no", n=f"{r['n_settings']}/{r['n_settings_in_group']}"))
    if rows:
        add(md_table(rows, ["group", "comparison", "diff", "ci", "sig", "n"], ["group", "comparison", "difference", "95% CI", "CI excludes 0", "settings used"]) + "\n")
    pr = [r for r in R.get("paired_rows", []) if r["setting"] == "clean" and r["p_type"] == "exact McNemar"]
    if pr:
        add("Clean setting, paired counts:\n")
        add(md_table([dict(c=r["comparison"], a=r["only_A"], b=r["only_B"], both=r["both"], nei=r["neither"], d=f"{100 * r['diff']:+.1f} pts", p=pval(r["p_value"]))
                      for r in pr], ["c", "a", "b", "both", "nei", "d", "p"], ["comparison", "only first", "only second", "both", "neither", "difference", "exact McNemar p"]) + "\n")

    add("## 4. H1: does the ensemble's advantage grow under perturbation? *(difference-in-differences is exploratory)*\n")
    add("Drop = clean success minus success in the group. The difference-in-differences is (A − B) in the group minus (A − B) on clean; "
        "positive means A's advantage over B is larger under perturbation.\n")
    rows = []
    for r in R.get("deg_rows", []):
        if r["group"] in ("corrupted_all", "camera=main", "camera=wrist", "camera=both", "severity=2", "severity=4", "language_all"):
            rows.append(dict(group=r["group"].replace("_", " "), method=disp(r["method"]), drop=f"{100 * r['drop']:.1f} pts [{100 * r['drop_lo']:.1f}, {100 * r['drop_hi']:.1f}]",
                             ret=pct(r["retention"], 0)))
    if rows:
        add(md_table(rows, ["group", "method", "drop", "ret"], ["group", "method", "drop in success [95% CI]", "retention"]) + "\n")
    rows = []
    for r in R.get("did_rows", []):
        if r["group"] in ("corrupted_all", "camera=main", "camera=wrist", "camera=both", "severity=4", "language_all"):
            rows.append(dict(group=r["group"].replace("_", " "), comparison=r["comparison"], a=f"{100 * r['advantage_clean']:+.1f}", g=f"{100 * r['advantage_group']:+.1f}",
                             did=f"{100 * r['did']:+.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]", sig="yes" if r["ci_excludes_0"] else "no"))
    if rows:
        add(md_table(rows, ["group", "comparison", "a", "g", "did", "sig"], ["group", "comparison", "advantage on clean (pts)", "advantage in group (pts)", "difference-in-differences [95% CI]", "CI excludes 0"]) + "\n")
    else:
        add("_Needs the ensemble (or single×5) and the clean setting._\n")

    add("## 5. Which camera matters *(exploratory)*\n")
    cam = [r for r in R.get("deg_rows", []) if r["group"] in [f"camera={c}" for c in CAMERAS]]
    if cam:
        for lab in ctx.main:
            rs = {r["group"].split("=")[1]: r for r in cam if r["method"] == lab}
            if rs:
                worst = max(rs.items(), key=lambda kv: kv[1]["drop"])
                add(f"- {disp(lab)}: " + ", ".join(f"{c} {100 * r['drop']:.1f} pts" for c, r in rs.items()) + f" (largest: {worst[0]}).")
        add("")
    corr_rows = []
    for r in R.get("deg_rows", []):
        if re.fullmatch(r"(main|wrist|both)/\w+", r["group"]) and r["method"] == (ctx.roles["S1"] or ctx.main[0]):
            corr_rows.append(r)
    if corr_rows:
        add(f"Drop for {disp(ctx.roles['S1'] or ctx.main[0])}, by camera and corruption (both severities pooled):\n")
        table = []
        for c in CORRS:
            row = {"corruption": c}
            for cm in CAMERAS:
                r = next((x for x in corr_rows if x["group"] == f"{cm}/{c}"), None)
                row[cm] = f"{100 * r['drop']:.1f}" if r else "–"
            table.append(row)
        add(md_table(table, ["corruption"] + list(CAMERAS), ["corruption (drop, pts)"] + list(CAMERAS)) + "\n")

    add("## 6. Instruction changes (Task 9)\n")
    lr = R.get("language_rows", [])
    if lr:
        rows = [dict(method=disp(r["method"]), setting=r["setting"], clean=pct(r["rate_clean"]), rate=pct(r["rate"]),
                     drop=f"{100 * r['drop']:+.1f}", p=pval(r["p_value"]), ph=pval(r.get("p_holm"))) for r in lr]
        add(md_table(rows, ["method", "setting", "clean", "rate", "drop", "p", "ph"], ["method", "setting", "clean", "this setting", "drop (pts)", "p vs clean", "Holm-adjusted p"]) + "\n")
    else:
        add("_Language settings or the clean setting are missing._\n")

    add("## 7. H2: does disagreement predict failure?\n")
    add("AUROC with **failure** as the positive class: the probability that a failed episode has a higher score than a successful one (0.5 = no information). "
        "Both max and mean are reported, as agreed. Window scores (`*_w`) use only the first "
        f"{ctx.args.window} steps, which removes the effect of episode length (failures run the full 300 steps, so a whole-episode max is larger partly because it covers more steps). "
        "`length` is shown only as a reference for how much a length-only score would give. `taskz` rows standardise the score within each task first, "
        "so that task difficulty can't act as the signal. Pooled AUROC mixes settings; the macro value averages the per-setting AUROCs.\n")
    h2 = [r for r in R.get("h2_rows", []) if r["variant"] == "raw" and r["group"] in ("clean", "corrupted_all", "all_settings")]
    if h2:
        rows = [dict(g=r["group"].replace("_", " "), m=disp(r["method"]), s=r["score"], a=f"{r['auroc_pooled']:.3f} [{r['pooled_lo']:.3f}, {r['pooled_hi']:.3f}]",
                     mac=f"{r['auroc_macro']:.3f}", nf=r["n_fail"]) for r in h2]
        add(md_table(rows, ["g", "m", "s", "a", "mac", "nf"], ["group", "method", "score", "pooled AUROC [95% CI]", "macro AUROC", "failures"]) + "\n")
    dd = [r for r in R.get("h2_diff_rows", []) if r["variant"] == "raw" and r["kind"] == "pooled" and r["group"] in ("clean", "corrupted_all", "all_settings") and r["score"] != "length"]
    if dd:
        add("Ensemble (between-member disagreement) minus single×5 (within-model spread), the cheaper H2 design:\n")
        rows = [dict(g=r["group"].replace("_", " "), s=r["score"], d=f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", sig="yes" if r["ci_excludes_0"] else "no") for r in dd]
        add(md_table(rows, ["g", "s", "d", "sig"], ["group", "score", "AUROC difference [95% CI]", "CI excludes 0"]) + "\n")
    ar = [r for r in R.get("aurc_rows", []) if r["group"] in ("clean", "all_settings") and r["score"] in ("dmean_w", "dmax_w", "dmean", "dmax")]
    if ar:
        add("Risk–coverage: area under the risk–coverage curve (mean error rate over coverage 5–100%; lower is better; with no ranking it equals the overall error rate).\n")
        rows = [dict(g=r["group"].replace("_", " "), m=r["method"] if str(r["method"]).startswith("ENS") else disp(r["method"]), s=r["score"],
                     a=f"{r['aurc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", e=num(r["overall_error"] if r["overall_error"] != "" else float("nan")),
                     s50=pct(r["selective_success_at_50"]) if r["selective_success_at_50"] != "" else "") for r in ar]
        add(md_table(rows, ["g", "m", "s", "a", "e", "s50"], ["group", "method", "score", "AURC [95% CI]", "overall error", "success of the 50% most confident"]) + "\n")
    if not h2:
        add("_Needs single×5 and/or ensemble results._\n")

    add("## 8. Individual members and diversity *(exploratory)*\n")
    mr = R.get("members_rows", [])
    if mr:
        rows = []
        for r in mr:
            rows.append(dict(g=r["group"].replace("_", " "), k=r["n_members"], mean=f"{pct(r['mean_member'])} (sd {100 * r['sd_member']:.1f})", rng=f"{pct(r['worst_member'])}–{pct(r['best_member'])}",
                             orc=pct(r["oracle_any_member_succeeds"]), maj=pct(r["majority_of_members_succeeds"]),
                             ens=pct(r.get("ENS_rate")) if r.get("ENS_rate") not in (None, "") else "–",
                             gain=(f"{100 * r['ENS_minus_mean_member']:+.1f} [{100 * r['ENS_minus_mean_member_lo']:+.1f}, {100 * r['ENS_minus_mean_member_hi']:+.1f}]" if "ENS_minus_mean_member" in r else "–"),
                             phi=num(r["mean_failure_phi"], 2), kap=num(r["mean_success_kappa"], 2)))
        add(md_table(rows, ["g", "k", "mean", "rng", "orc", "maj", "ens", "gain", "phi", "kap"],
                     ["group", "members", "member mean", "worst–best", "oracle (any succeeds)", "majority succeeds", "ensemble", "ensemble − member mean [95% CI]", "failure φ", "success κ"]) + "\n")
        add("`oracle` is an upper bound that needs to know the outcome in advance; `majority` is a cheap proxy that votes on finished outcomes, not on actions, so it is not the ensemble. "
            "φ and κ measure how alike the members' failures and successes are (lower = more diverse). Best member is chosen on the same data, so comparing against it favours the single model; the table uses the member mean.\n")
    else:
        add("_Needs at least three individual members (single×1 for members 0–4)._\n")

    if R.get("size_rows"):
        add("## 9. Ensemble size\n")
        add(md_table([dict(g=r["group"], s=r["size"], r=f"{pct(r['rate'])} [{pct(r['ci_lo'])}, {pct(r['ci_hi'])}]") for r in R["size_rows"]], ["g", "s", "r"], ["group", "members", "success [95% CI]"]) + "\n")

    add("## Notes on method\n")
    for t in (
        "Confidence intervals for single methods in one setting are Wilson intervals (n = number of pairs). Pooled and difference intervals are percentile intervals from a cluster bootstrap over (task, initial state) pairs, which keeps every setting and method together because the same pairs appear everywhere.",
        "Paired tests use exact McNemar on the (task, initial state) pairs. Per-setting p-values are Holm-adjusted within each comparison across settings. Pooled results rely on the bootstrap, not on summing McNemar tests, because episodes that share a pair across settings are not independent.",
        "Everything uses one checkpoint set (members 0–4, one training run each), one evaluation seed and fixed initial states. Intervals describe episode-level sampling noise for these checkpoints. They do not cover training-run variability: a different training seed could give different members.",
        "Rollouts are deterministic per episode but can differ slightly between machines (CPU and GPU round differently). Single×5 and the ensemble may have been run on other hardware than single×1.",
        "Planned analyses (from the Task 10 issue and the group's decisions): Wilson intervals, paired McNemar, robustness plots, H2 AUROC with max and mean, risk–coverage, ensemble-size curve. Marked *exploratory* above: difference-in-differences, camera comparison, windowed and task-standardised scores, member diversity, per-task tables. Treat exploratory results as hypotheses, not confirmations.",
        f"The early window (W = {ctx.args.window} steps), the task-standardised variant and the coverage grid were chosen in this script, after the group had seen overall success rates but before any AUROC was computed on these data.",
    ):
        add(f"- {t}")
    add("")
    add("## Files\n")
    add("Tables are in `tables/` (CSV) and figures in `figures/`: " + ", ".join(f"`{f}.png`" for f in ctx.figures) + ".\n")
    (ctx.out / "report.md").write_text("\n".join(L))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/eval_ensemble", help="folder with <setting>/<method>/task*_init*.json")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--step", type=int, default=None, help="only use episodes from this checkpoint step")
    ap.add_argument("--window", type=int, default=80, help="simulator steps for the early-window disagreement scores")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single1", default="single1_m0")
    ap.add_argument("--single5", default="single5_m0")
    ap.add_argument("--ensemble", default=None, help="ensemble method folder name (default: ensemble5, else the largest found)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    root, out = Path(args.results), Path(args.out)
    if not root.exists():
        sys.exit(f"results folder not found: {root}")
    out.mkdir(parents=True, exist_ok=True)
    recs, n_files = load_records(root, out / ".cache_episodes.pkl", not args.no_cache)
    kept, frep = filter_records(recs, args.step)
    if not kept:
        sys.exit("no usable episodes after filtering (need rules_version v1, corruption_version v2 and a checkpoint_id)")
    print(f"{len(kept)} episodes kept of {len(recs)} read")
    store = Store(kept, args.window)

    ens_labels = sorted([l for l in store.labels if re.fullmatch(r"ensemble\d+", l)], key=label_key)
    ens = args.ensemble or ("ensemble5" if "ensemble5" in store.labels else (ens_labels[-1] if ens_labels else None))
    roles = {"S1": args.single1 if args.single1 in store.labels else None,
             "S5": args.single5 if args.single5 in store.labels else None,
             "ENS": ens if ens in store.labels else None}
    rng = np.random.default_rng(args.seed)
    W = su.bootstrap_weights(store.C, args.boot, rng)
    ctx = Ctx(store, args, out, W, roles, args.seed)
    if store.C != 200:
        ctx.notes.append(f"NOTE: {store.C} (task, initial state) pairs found; the full study has 200.")
    for role, lab in roles.items():
        if lab is None:
            ctx.notes.append(f"NOTE: no results for the {role} role; analyses that need it are skipped.")

    steps = [
        ("success per setting", analysis_success), ("paired comparisons", analysis_paired), ("pooled differences", analysis_pooled),
        ("H1 degradation", analysis_h1), ("language", analysis_language), ("per task", analysis_per_task),
        ("members", analysis_members), ("ensemble size", analysis_ensemble_size), ("H2 failure prediction", analysis_h2),
    ]
    for name, fn in steps:
        t1 = time.time()
        try:
            fn(ctx)
            print(f"  {name}: done ({time.time() - t1:.1f}s)")
        except Exception as e:
            import traceback

            traceback.print_exc()
            ctx.notes.append(f"WARNING: the '{name}' analysis failed ({type(e).__name__}: {e}); its tables and figures are missing.")
    if HAVE_MPL and not args.no_figures:
        for fn in (fig_robustness, fig_disagreement, fig_camera, fig_language, fig_per_task, fig_members, fig_ensemble_size, fig_h2, fig_risk_coverage, fig_disagreement_dist):
            try:
                fn(ctx)
            except Exception as e:
                import traceback

                traceback.print_exc()
                ctx.notes.append(f"WARNING: figure {fn.__name__} failed ({type(e).__name__}: {e}).")
    elif not HAVE_MPL:
        ctx.notes.append("NOTE: matplotlib is not installed, so no figures were made.")
    write_report(ctx, frep, n_files, time.time() - t0)
    print(f"\nwrote {out / 'report.md'}, {len(list((out / 'tables').glob('*.csv')))} tables and {len(ctx.figures)} figures to {out}")


if __name__ == "__main__":
    main()
