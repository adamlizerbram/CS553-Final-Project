# analysis (step 10)

Turns the evaluation logs into statistics and figures. The final deliverable (Task 10) is **one script that regenerates every figure and table from the saved logs in one run**.

| File | What it is |
|---|---|
| `pilot_compare.py` | Quick, exploratory paired comparison of single×1 and single×5 on the pilot checkpoint. Not the final analysis. |
| `timing_report.py` | Compares success rate, episode length and seconds per simulator step across result folders. Use it to tell "more failures" (longer episodes) from "slower machine" (more seconds per step), and to estimate wall-clock time. |
| *(Task 10 script)* | Not written yet. The plan is below. |

## Input

The analysis reads the per-episode JSON files written by `evaluation/eval_ensemble.py`:

```
outputs/eval_ensemble/<setting>/<condition>/task{TT}_init{II}.json
```

See [`../evaluation/README.md`](../evaluation/README.md) for every field. The ones the analysis needs:

- `success`, `length`, `task_id`, `init_state`: the pairing key for paired tests is `(task_id, init_state)`, the same across conditions and settings.
- `condition`, `setting`, `severity`, `corruption`, `camera` (`main`, `wrist` or `both`), `instruction_setting`.
- `disagreement_mean`, `disagreement_max` (episode-level scores), and the per-step values in `steps`.
- `checkpoint_id`: fingerprint of the checkpoint(s). Within one study all files of a condition must share the same id; **drop anything whose id is missing** (it predates the corrected member 0).
- `corruption_version`: only `v2` for real results (v1 had no wrist camera and came from the discarded checkpoint).
- `rules_version`: **only use logs with `rules_version == "v1"`** for real results. Pilot and dry-run folders (`outputs/eval_pilot`, `outputs/eval_test`) must never be included.

Copy the logs from every machine into one `outputs/eval_ensemble/` folder before running. File names are unique per episode, so copying folders together doesn't clash.

## What `pilot_compare.py` does

```bash
python analysis/pilot_compare.py                       # defaults to outputs/eval_pilot/clean
python analysis/pilot_compare.py outputs/some/clean    # another folder
```

For single×1 against single×5 it prints the paired counts (both succeed / only one / neither), an exact McNemar p-value, success per task, mean time per episode, and a check that the five single×5 samples actually differ (median disagreement, count of episodes at exactly 0, and mean disagreement for successes against failures). It only needs numpy and scipy, which are already in the `octo` env.

## Planned Task 10 analyses (from the issue)

- Success rates with 95% Wilson confidence intervals (`statsmodels.stats.proportion.proportion_confint(..., method="wilson")`).
- Paired comparisons between methods with McNemar's test on per-episode success.
- Robustness plots: success against severity, and disagreement against severity, one line per method.
- **H2, failure prediction:** `sklearn.metrics.roc_auc_score` with failure as the label and the episode-level disagreement as the score.
- Risk–coverage curve: sort episodes by disagreement and plot the success rate among the most confident X%.
- Optional: ensemble-size curve (1, 3 and 5 members) on clean data.

## Decisions the group has already made

- **Max and mean:** report AUROC with **both** the max and the mean of the per-step disagreement, and decide how to present them once both are visible.
- **H2 design (the cheaper one):** between-member disagreement comes from the **ensemble** runs and within-model spread from the **single×5** runs. The two AUROCs are compared across those conditions. (The within-model spread of ensemble members is not logged.)
- **Fixed before looking at results:** the aggregation rule, the disagreement metric and all thresholds (rules v1).

## Open suggestions, not yet agreed

- **Length confound:** failed episodes usually run the full 300 steps, while successes stop around 80–200, so a **max** over more steps is larger partly because of episode length alone. A **length-only baseline AUROC** (using `length` as the score) would show how much of the signal that explains, and a fixed-window score (for example the max over the first 80 steps) would remove it. Decide this before looking at the real results.
- **Single×1 and member 0:** with the same seed these two runs are identical rollouts, so decide whether to run both or reuse one.

## Environment

The analysis needs no GPU and no Octo. To avoid disturbing the pinned `octo` env, use a separate light one:

```bash
conda create -n analysis python=3.10 -y
conda activate analysis
pip install numpy pandas scipy scikit-learn statsmodels matplotlib
```

(This combination is untested here, so tell the group if something conflicts.) `pilot_compare.py` works in either env.
