# Pre-registered analysis plan for the batch 2 gold labels

Written 2026-12-22, before any batch 2 or batch 1 relabel label exists (label files absent at commit time;
the git commit of this file is the timestamp). Engine 0.3.5 is frozen (`artifacts/results/engine_freeze_035.json`).
Judge outputs exist but have not been opened. Anything not specified here and run after the labels are in is
reported as **exploratory**. Changes to this plan after labels arrive are appended at the end with the reason,
never edited in place.

## 1. Data

| batch | role | population it estimates |
|---|---|---|
| `batch2_heldout` | evaluation data (held-out filings) | every English numeric span (ordinals excluded) in sample 0 of Claude Opus 5.5 and Gemini 3.5 Flash-Lite, prompts P0–P3, on the 163 held-out filings |
| `batch2_main` | development data | the same for the four generators (Claude, GPT, Gemini, Qwen), P0, on the 324 main filings |
| `batch1` | development data | production summaries (Seoul Tape) |
| `batch1_relabel` | labeler QA | 30 of 107 flagged and 10 of 597 unflagged batch 1 spans |

Disclosed limits: two held-out exposures during engine development (decisions 2026-12-15); the owner saw
the Korean sources of 13 of the 59 held-out filings in batch 1 (decisions 2026-12-20); one labeler;
batch 1 gold reliability not established.

## 2. Definitions

- **Gold error** (span): `is_error(label)`, i.e. any numerical or semantic (attribution) error or
  `unsupported`. `ambiguous` spans are excluded from binary metrics and counted separately.
- **Aligner flag** (span): status not in {`exact`, `within_rounding`} in `data/eval_035` (frozen 0.3.5).
- **Weights**: w = 1/π, π as stored per item (unit selection × span selection). Each run was sampled on its
  own, so per-run estimates use that run's spans only.
- **Uncertainty**: 95% percentile CI from a bootstrap that resamples filings (all runs of a filing move
  together), 2,000 replicates, seed 0. Groups with fewer than 10 gold errors: counts and exact
  (Clopper–Pearson) intervals on unweighted proportions are reported next to the weighted estimate, and no
  ranking is claimed from them.
- **Summary-level errors**: estimated errors per summary = Σ w_s · error_s within the summary, with w_s the
  within-summary span weight (1 for flagged spans, unflagged count / sampled unflagged for the rest; the
  unflagged count is recomputed from `data/eval_035`). Also reported: share of summaries with at least one
  observed gold error (a lower bound).

## 3. Primary analyses

**P1. Aligner precision and recall on held-out (headline).** Weighted span-level precision and recall of
the aligner flag on `batch2_heldout`, with CIs, both exposures disclosed beside it. Because unflagged spans
carry about 98% of the population weight (one unflagged span stands for up to ~650 spans), recall is
driven by the few errors found among unflagged spans. Reported with it: the number of gold errors among
sampled unflagged spans, the unweighted sample recall, and a sensitivity analysis with weights trimmed at
the 95th percentile (labeled sensitivity, not primary).

**P2. Error rates by generator (`batch2_main`, development data).** Weighted span error rate and estimated
errors per summary for each generator with CIs; per error axis (numerical / semantic / unsupported).
Test (H4): equality of span error rates across the four generators, Wald test from a GEE logistic model
(span error ~ generator, filing clusters, exchangeable correlation, 1/π weights).

**P3. Prompt effects (`batch2_heldout`).** For each generator, P1, P2 and P3 vs P0: difference in weighted
span error rate with a filing-cluster bootstrap CI (the same 163 filings underlie every prompt, but each
run was sampled separately, so the comparison is not paired at span level). P2 numbers are scored after
the code fills the placeholders; P2 directly written digits (Gemini 72, Claude 28; `artifacts/results/generation_status_mitigation.json`) are reported as an
instruction-following metric.

**P4. Judges vs the owner.** Per judge on each batch: Cohen's kappa (label and error/no-error), per-class
precision/recall, weighted detection precision/recall. Self-preference: each judge's error recall and
precision on its own model's summaries vs the other generators' (judge_1 = Claude Opus 5.5 = frontier_a;
judge_2 = GPT-6.2-sol = frontier_b).

**P5. Label model.** Cross-fitted Dawid–Skene over aligner, judge 1 and judge 2 (5 filing folds, gold
clamped only outside the scored fold); weighted F1 vs each single source. It "beats" a source only if the
bootstrap CI of the F1 difference excludes 0.

**P6. Batch 1 relabel.** As in decisions 2026-12-20: label agreement, kappa only if both classes occur,
correct→error flips per stratum with exact CIs and a 1/π-scaled estimate of errors missed by batch 1.
Flips are adjudicated by the owner; the adjudicated label replaces the batch 1 label and the change is
logged. Intra-rater kappa: a relabel of 40 batch 2 spans (20 flagged, 20 unflagged, at least 25% of them
gold errors if that many exist) at least 3 days after batch 2 is finished.

## 4. Hypotheses for the error model (Phase 6)

Pooled gold spans of `batch2_main` and `batch2_heldout` (batch indicator as a covariate), weights 1/π.

- **H1** A 억/조 → million/billion conversion (`scale_conversion_required`) raises error odds.
- **H2** Figures taken from a table in the source (`ko_in_table` of the matched candidate) raise error odds.
- **H3** P2 lowers error odds vs P0 (held-out batch, generator as covariate).
- **H4** Error rates differ across generators (P2 above).

Model: logistic GEE with filing clusters (exchangeable). Mixed-effects logistic regression with
(1 | filing) + (1 | company) as in the brief is fitted only if there are at least 40 gold errors and it
converges; otherwise the GEE is primary and the reason is stated. Odds ratios with 95% CIs; Holm correction
over H1–H4 at family-wise α = 0.05; VIF checked (> 5 reported). If there are fewer than 20 gold errors in
total, no regression is fitted: H1–H3 are reported as weighted rate differences with bootstrap CIs, and
the study is described as underpowered for them.

## 5. Reporting rules

- Every primary analysis is reported whatever its result, including null and unfavourable results
  (for example a low aligner recall).
- Development-data results are labeled as such and are never combined with the held-out headline.
- No engine, prompt or judge change before P1–P6 are written up. A later engine is a separate, post-hoc
  result next to the frozen one.
- Model ids in every table come from `configs/models.yaml`; Opus 5.6 (released 2026-12-21) is not part of
  this study (decisions 2026-12-22).
- Numbers in documents come only from result files written by code.

## Amendments



- (Public copy: two notes on collecting the owner's labels are left out.)
- 2026-12-22, committed while the owner was labeling `batch2_main`; the analyst (Claude Code) had read no
  batch 2 label and no batch 2 judge output. Reasons in decisions 2026-12-22.
  1. **Samples.** §1 refers to the redrawn PPS samples (391 and 266 spans). The population statement in §1
     holds for them; it did not hold for the first samples. Held-out filings also in batch 1: 15 of 57.
  2. **Weights.** §3 P1's figure of up to ~650 spans per unflagged label no longer applies: the maximum is
     183 (held-out) and 248 (main) and weights are nearly constant within a run. One gold error among
     unflagged spans still moves recall a lot, so P1 also reports the **miss rate**: gold errors among
     unflagged spans, weighted, with the unweighted count and exact 95% interval.
  3. **Errors per summary** = weighted span error rate × Σ(1/π) ÷ number of summaries in the run (replaces
     the within-summary estimator of §2, which needs whole summaries to be sampled). The share of
     summaries with an observed error is dropped: with at most 11 spans labeled per summary it says little.
  4. **H4 test** uses an independence working correlation (with sampling weights an exchangeable one can
     bias the estimate); standard errors stay robust to filing clusters. Not fitted if a generator has no
     gold error or there are fewer than 20 in total.
  5. **Prompt comparison** reports errors per figure and per summary, next to figures stated: P2 states
     fewer figures than P0 (`artifacts/results/prompt_profile.json`), so fewer errors per summary alone
     would not show better accuracy.
  6. **Error confirmation (P6).** At least 3 days after a batch is finished, every span first labeled as
     anything but `correct` is shown again, mixed with 20 spans first labeled `correct`, earlier labels
     hidden (`make_relabel_batch.py --confirm-errors`). Disagreements are settled by the owner against the
     source. Results before that are marked preliminary; first-pass and settled results are both reported.
     Limit: errors get a full second look, `correct` spans only a sample, so settling can remove false
     errors more easily than it finds missed ones; the 20 `correct` spans show how large that gap may be.
     This replaces the 40-span batch 2 relabel in §3 P6.
- 2026-12-22, after `batch2_main` was labeled and read by the analyst, before any `batch2_heldout` label:
  1. The error definition of §2 is unchanged; `rounded` (new label) counts as correct and its share is reported.
  2. `batch2_main` gets its second look at once (83 spans) instead of after 3 days, because the first pass
     used a stricter rounding rule than the guideline. Its settled labels are the ones reported, with the
     first-pass result next to them. It remains development data.
  3. `batch2_heldout` keeps the original procedure (second look at least 3 days later).
- 2026-12-22, after `batch2_main` human labels were rejected (decisions), before the adjudicator ran on any
  span and before any `batch2_heldout` label or judge answer was read (only counts of judge errors by
  aligner stratum were seen):
  1. "Gold" in P1–P5 and H1–H4 now means the evidence-checked reference label. Definitions, samples,
     weights, intervals and thresholds are unchanged.
  2. Reference = adjudicator label if it passes the mechanical checks and does not contradict an
     error/no-error answer shared by both judges; otherwise the result of a manual review against the filing.
     The review log is committed. `ambiguous` stays excluded.
  3. In addition 30 spans per batch, drawn at random (seed 11) from those not sent to review, are reviewed the
     same way; the share changed is reported as an estimate of the remaining error in the reference.
  4. P4 (judges vs human) becomes judges vs reference and is descriptive only, because judge agreement helps
     decide what is reviewed. P5 (label model) is dropped for the same reason. P6 reports the owner's passes
     as they are, as a finding about labeling.
  5. Sensitivity: P1 with the GPT judge alone as reference, since it shares no model family with the adjudicator.
- 2026-12-22, second entry of the day on the reference, after the adjudicator output, both judges' answers and
  the review sheets were read, before any error rate or aligner figure was computed from the reference:
  1. The rule above missed a systematic error: results of a subsidiary (Woori Bank) given to its parent (Woori
     Financial Group) in `20261023800648`, and orders of HD Korea Shipbuilding given to HD Hyundai Heavy
     Industries in `20260914800401`. Adjudicator and Claude judge both missed them, the GPT judge did not.
     The rule only sends a span to review when both judges agree against the adjudicator.
  2. **The reference built by the rule as committed stays the primary one.** Next to it, always, comes the
     reference with every span reviewed on which the three models do not all agree on error / no error
     (13 held-out, 10 main). Reason for not replacing the primary: the labels were seen before this step, every
     changed label is on a Gemini summary, and the reviewer is a Claude model.
  3. `unsupported` covers figures the summary worked out itself (§2). Those whose arithmetic is right (8 held-out,
     4 main; all but one written by Claude) stay errors in both versions; a third version counts them as correct.
  4. Correction: the review sheets were described as hiding the generator. They do not, the item id names it.
  5. The company named in each of the 147 summaries was compared with the filer; no further case was found.
