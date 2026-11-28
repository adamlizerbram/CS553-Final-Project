"""End-to-end smoke test of the Task 10 pipeline on small synthetic data.
Run from the repo root:  python -m pytest analysis/test_pipeline.py -q
Takes about a minute. Nothing here is a result."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipe")
    fake, out = d / "fake", d / "out"
    subprocess.run([sys.executable, str(HERE / "make_fake_results.py"), "--out", str(fake), "--inits", "6", "--junk", "--partial-ensemble"], check=True, capture_output=True)
    r = subprocess.run([sys.executable, str(HERE / "analyze.py"), "--results", str(fake), "--out", str(out), "--boot", "60"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return fake, out


def table(out, name):
    return list(csv.DictReader(open(out / "tables" / f"{name}.csv")))


def test_outputs_exist_and_marked_synthetic(run):
    fake, out = run
    text = (out / "report.md").read_text()
    assert "SYNTHETIC DATA" in text and "Task 10 analysis report" in text
    for t in ("success_by_setting", "pooled_success", "paired_by_setting", "h1_degradation", "language", "h2_auroc"):
        assert (out / "tables" / f"{t}.csv").stat().st_size > 0
    assert (out / "figures" / "fig_robustness.png").exists()


def test_filters_drop_the_three_bad_records(run):
    _, out = run
    text = (out / "report.md").read_text()
    assert "no checkpoint_id" in text and "rules_version 'v0'" in text and "corruption_version 'v1'" in text


def test_language_is_not_counted_as_clean(run):
    _, out = run
    groups = {r["group"] for r in table(out, "pooled_success")}
    assert "language_all" in groups
    clean = [r for r in table(out, "success_by_setting") if r["kind"] == "clean"]
    assert {r["setting"] for r in clean} == {"clean"}


def test_pooled_clean_rate_matches_raw_files(run):
    fake, out = run
    for label in ("single1_m0", "single5_m0"):
        vals = [json.load(open(f))["success"] for f in (fake / "clean" / label).glob("task*_init0[0-5].json")]
        row = next(r for r in table(out, "pooled_success") if r["group"] == "clean" and r["method"] == label)
        assert abs(float(row["rate"]) - np.mean(vals)) < 1e-6


def test_partial_ensemble_is_reported_not_silently_pooled(run):
    _, out = run
    rows = [r for r in table(out, "pooled_success") if r["group"] == "corrupted_all" and r["method"] == "ensemble5"]
    assert rows and int(rows[0]["n_settings"]) < int(rows[0]["n_settings_in_group"])
    assert "cover only k of the n settings" in (out / "report.md").read_text()


def test_stale_cache_is_rebuilt(run, tmp_path):
    fake, out = run
    extra = next((fake / "clean" / "single1_m0").glob("task00_init00.json"))
    rec = json.loads(extra.read_text())
    rec["init_state"] = 77
    (extra.parent / "task00_init77.json").write_text(json.dumps(rec))
    r = subprocess.run([sys.executable, str(HERE / "analyze.py"), "--results", str(fake), "--out", str(out), "--boot", "20", "--no-figures"], capture_output=True, text=True)
    assert r.returncode == 0 and "using cached" not in r.stdout
