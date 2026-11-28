# analysis (step 10)

Turns the evaluation logs into statistics, figures and a written summary. **`analyze.py` is the Task 10 script: one command regenerates every table and figure from the saved logs.**

| File | What it is |
|---|---|
| `analyze.py` | **The Task 10 script.** Reads `outputs/eval_ensemble/`, writes `outputs/analysis/` (report, tables, figures). Needs only numpy, scipy and matplotlib. |
| `stats_utils.py` | Wilson intervals, exact McNemar, Holm, cluster bootstrap, AUROC, risk–coverage. Used by `analyze.py`. |
| `test_stats_utils.py`, `test_pipeline.py` | Tests: the statistics against known values and scikit-learn, and the whole pipeline on synthetic data. `python -m pytest analysis -q` (about 15 s). |
| `make_fake_results.py` | Writes **synthetic** logs in the real format, to test the pipeline. Not results; the output folder and every report and figure made from it are stamped SYNTHETIC. |
| `pilot_compare.py` | Quick exploratory single×1 vs single×5 comparison on the pilot checkpoint. Not part of the final analysis. |
| `timing_report.py` | Success rate, episode length and seconds per step across result folders, for run-time estimates. |

## Run it

From the repo root, in the `octo` env (no GPU or Octo needed; the packages are already there):

```bash
python analysis/analyze.py                         # reads outputs/eval_ensemble, writes outputs/analysis
python analysis/analyze.py --boot 5000             # more bootstrap resamples for the final numbers
python -m pytest analysis -q                       # check the tooling itself first (optional)
```

The first run reads every episode file (tens of thousands, a few GB), which takes a few minutes (not yet timed on the real files); later runs reuse a cache in `outputs/analysis/.cache_episodes.pkl` unless the files change. The rest takes about a minute.

It runs on **whatever is on disk**. A method or setting that hasn't been run yet is skipped and listed in the report, so you can run it while the ensemble is still being evaluated. Pooled numbers only use settings that are complete for the method in question; the report prints `(k/n)` when a cell covers only k of n settings and tells you not to compare it with a full cell. Differences between methods are computed only on settings both methods have.

Options: `--results`, `--out`, `--step 80000` (needed only if several checkpoint steps are in the logs), `--window 80` (steps for the early-window disagreement score), `--boot`, `--seed`, `--single1/--single5/--ensemble` (which folder names play each role; defaults `single1_m0`, `single5_m0`, `ensemble5`), `--no-figures`, `--no-cache`.

## Input and what is excluded

The per-episode JSON files written by `evaluation/eval_ensemble.py`, `outputs/eval_ensemble/<setting>/<method>/task{TT}_init{II}.json`. Copy the logs from every machine into one folder first (file names are unique per episode). The script **drops** and counts, in the report:

- files without a `checkpoint_id` (they predate the corrected member 0),
- `rules_version` other than `v1`, `corruption_version` other than `v2`,
- files whose folder name differs from the setting stored inside,
- a different checkpoint step, if `--step` is given.

It also warns if one method folder mixes checkpoints, if the same member has different ids in single×1 and single×5, or if the ensemble contains a checkpoint that is not one of the evaluated members. Pilot and dry-run folders (`outputs/eval_pilot`, `outputs/eval_test`) must never be inside the results folder.

## What it produces

`outputs/analysis/report.md` is the written summary with the headline tables. Everything behind it is in `tables/` (CSV) and `figures/` (PNG).

| Question | Table | Figure |
|---|---|---|
| Success per setting and method, with Wilson intervals; episode length; disagreement | `success_by_setting` | `fig_robustness` (success against severity, one panel per camera × corruption) |
| Pooled success by group (clean, all corruptions, per camera, per severity, per corruption, language) | `pooled_success` | |
| Paired comparisons per setting (exact McNemar, Holm-adjusted; paired counts) | `paired_by_setting` | |
| Pooled differences between methods with bootstrap intervals | `pooled_differences` | |
| **H1:** drop under perturbation per method; difference-in-differences | `h1_degradation`, `h1_difference_in_differences` | `fig_camera_sensitivity` |
| Instruction changes (paraphrase, typo, empty) | `language` | `fig_language` |
| Per task | `per_task` | `fig_per_task` |
| Individual members: spread, oracle, majority, diversity | `members_diversity` | `fig_members` |
| Ensemble size (if more than one size was run) | `ensemble_size` | `fig_ensemble_size` |
| **H2:** AUROC of disagreement for predicting failure; ENS − single×5 difference | `h2_auroc`, `h2_auroc_by_setting`, `h2_auroc_difference_ENS_minus_S5` | `fig_h2_auroc`, `fig_disagreement_distribution` |
| **H2:** risk–coverage curves and area under them | `h2_risk_coverage_curves`, `h2_aurc` | `fig_risk_coverage`, `fig_disagreement_severity` |

## How the statistics work

- **Unit of resampling.** The same 200 (task, initial state) pairs appear in every setting and every method, so episodes that share a pair are not independent. Pooled results, differences, difference-in-differences, AUROC and risk–coverage use a **cluster bootstrap**: resample the pairs and keep every setting and method together (`--boot` resamples, 95% percentile intervals).
- **Single setting.** Wilson intervals for a rate; exact McNemar on the paired outcomes for a difference (b = only the first succeeded, c = only the second); Wald interval for the paired difference. p-values are Holm-adjusted across settings within each comparison.
- **Pooled.** The mean of the per-setting rates over the settings in the group. The pooled differences are not sums of McNemar tests.
- **Member mean.** The average of the individual single×1 members, a fairer baseline for the ensemble than member 0 alone. It needs at least three members complete in a setting. Its intervals come from the bootstrap.
- **Difference-in-differences (H1).** (A − B) in the group minus (A − B) on clean. Positive means A's advantage over B is larger under perturbation.
- **AUROC (H2).** Failure is the positive class; the score is the disagreement. 0.5 means no information. The pooled value mixes settings; the macro value averages the per-setting AUROCs.

### Scores used for H2

| Score | Meaning |
|---|---|
| `dmean`, `dmax` | mean and max of the per-step disagreement over the whole episode (both reported, as agreed) |
| `dmean_w`, `dmax_w` | the same over the first W = 80 steps only |
| `gsplit_mean` | mean gripper vote split over the episode |
| `length` | episode length, **a reference only**: failures are timeouts at 300 steps, so length alone is nearly a perfect label. It shows how much of any score's AUROC could come from the episode simply running longer |

Why the window scores exist: failed episodes run the full 300 steps and successes stop around 80–200, so a whole-episode **max** is larger for failures partly because it covers more steps. The window scores see the same number of steps for every episode. The `taskz` variant standardises each score within each task first, so task difficulty can't act as the signal.

The cheaper H2 design the group chose: between-member disagreement comes from the **ensemble** runs, within-model spread from the **single×5** runs, and the two AUROCs are compared across those conditions (`h2_auroc_difference_ENS_minus_S5`). The within-model spread of the ensemble's members is not logged.

## Planned and exploratory

**Planned (from the Task 10 issue and the group's decisions):** success with Wilson intervals; paired McNemar; robustness plots; H2 AUROC with both max and mean; risk–coverage; ensemble-size curve.

**Exploratory, so treat as hypotheses and say so in the paper:** the difference-in-differences, the camera comparison, the early-window and task-standardised scores, the member-diversity table, per-task results.

## Choices made in the script that the group should confirm

These were fixed in the code, after the group had seen overall success rates but before any AUROC or risk–coverage was computed on the real data. Change them before looking at H2 results, not after.

- The early window is **80 steps** (`--window`). Successful episodes were roughly 80–200 steps long in earlier runs, so most of them run past the window and the score sees about the same steps in successes and failures. Check `mean_length_success` in `success_by_setting.csv` on the real data; an episode shorter than the window is scored on the steps it has.
- Risk–coverage keeps the most confident (lowest-disagreement) episodes first, on a 5% coverage grid.
- Pooled statistics weight each setting equally.
- `single1_m0` is the single×1 role and `single5_m0` the single×5 role. If the group reports a different member or the average of all members as "single×1", say so.

## Things to keep in mind when writing the paper

- All intervals describe episode-level noise for **this set of checkpoints**. They do not cover training-run variability: a different training seed could give different members, so a five-member study is one sample of training runs.
- Rollouts are deterministic per episode but can differ slightly between machines. If single×5 or the ensemble were run on other hardware than single×1, mention it.
- Comparing the ensemble with the **best** single member is biased towards the single model if the best member is picked on the same data; the report compares with the member mean and lists the best member only for reference.
- With 24 corruption settings plus 3 language settings, some individual-setting p-values will look small by chance. Holm adjustment is applied within each comparison, and the pooled bootstrap results are the ones to lean on.

## Environment

`analyze.py` needs only numpy, scipy and matplotlib, which are in the pinned `octo` env, so no separate environment is required. (Earlier drafts of this README suggested pandas, scikit-learn and statsmodels; they are not needed. `test_stats_utils.py` uses scikit-learn for one comparison and skips it if it isn't installed.)
