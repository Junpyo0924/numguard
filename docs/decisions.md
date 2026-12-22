# Decisions

Changes to the plan in `PROJECT_BRIEF.md`, with the reason. Newest last.

*Public copy: four entries on how the owner's labels were collected are left out. No reported result uses those labels.*

## 2026-12-14 — Model providers

Claude runs through the owner's Claude plan (`claude -p`, provider `claude_cli`), not the Anthropic API.
OpenAI uses a small prepaid credit, Gemini the free tier, and the open-weight model runs locally with Ollama.
The second frontier generator and judge 2 (OpenAI `gpt-6.2-sol`) are mid tier because of the budget.
This is a limitation for the "two frontier models from different providers" comparison.
Details and prices are in `configs/models.yaml`.

## 2026-12-15 — Label schema v2: numerical vs semantic fidelity

**Change.** Span labels now cover two axes:

- **Numerical fidelity** asks whether the figure itself (value, scale, currency/unit, sign, date) is right.
- **Semantic fidelity** asks whether a figure that exists in the source is bound to the right metric,
  entity, share and period.

The brief's `value_error` is split. Its "figure from another item" part becomes three attribution labels
(`metric_attribution_error`, `entity_attribution_error`, `ownership_share_error`), and
`period_attribution_error` refines `date_or_period_error` for amounts tied to the wrong period. The
schema lives in `src/numguard/labels.py`. The rules that separate overlapping labels are in
`labeling/GUIDELINES.md`.

**Why.** Before labeling started, a first look at the open-weight model's output showed this case
(rcept_no 20260909800091). The model presented a joint contract's total, 689 billion won, as the
company's own contract (the company's share was ₩413.4bn). The aligner marked the span `exact`, because
the value does appear in the source. Value matching cannot see this error class. Measuring how often it
happens, and which detectors catch it, is a research question in its own right.

**Compatibility.** Every v2 label maps to exactly one brief label (`labels.to_v1`), so every analysis
defined on the brief's schema still runs. Primary reporting will be per axis (numerical / semantic /
unsupported). Per-class results for rare classes are reported as counts with intervals, not as rates.
With about 700 spans in batch 1, some attribution classes may have only a handful of examples.

**Judges are not gold.** LLM judges use the same schema (`configs/prompts/judge.yaml`, J-v2). Their
accuracy is measured against the human labels (kappa, per-axis and per-class precision/recall), as the
brief requires. Judge outputs enter only the weak-supervision label model, and that model is itself
validated on and evaluated only against human gold.

**Timing.** No labels had been recorded when the schema changed (`labeling/labels/` did not exist), so
there is no mixed-schema data. Every label record stores `schema: labels-v2`.

## 2026-12-15 — Gate D exception: profile mention only

At the owner's request, the public GitHub profile README (Junpyo0924/Junpyo0924) now has a short
"In progress: NumGuard" paragraph. It has no numbers, data or code. The numguard repository itself is
still local only. It will be published after a README and a data-publication audit (Operating rule 2),
and only with the owner's approval.

## 2026-12-15 — Known differences of the `claude_cli` generator

`claude -p` takes neither `temperature` nor `max_tokens`. Claude outputs therefore run at the CLI's default
sampling and are not capped at the experiment's `max_tokens` (6000); the longest main_p0 output had 6,369
tokens. The other three generators are capped and run at temperature 0. Claude results are not
guaranteed to be deterministic, and a rerun hits the content-hash cache rather than resampling. The
first main_p0 run also lost 176 Claude calls in one contiguous block (`claude -p exited 1`, probably the
plan's usage limit). All of them succeeded on retry. The error text now includes the CLI's stdout so the
cause is recorded next time.

## 2026-12-15 — Held-out set for evaluating the aligner (declared before engine 0.3.3)

**Problem.** Engine fixes have been driven by looking at outputs: production summaries (Phase 2), mutation
results (0.3.1), and a manual review of 21 flagged spans from the main_p0 Claude and GPT summaries (0.3.2,
0.3.3). In that review about 4 of 21 flags looked like real problems and about 17 were checker gaps: "below"
as a minus cue, a quoted footnote unit '백만원', circled-digit prefixes, the KZT currency code, rate
columns read as amounts, sign carried by context ("sales deductions", "loss attributable to"), and %
spreads written as percentage points. Measuring the aligner on that same data would overstate it.

**Rule.** The 163 `mitigation` filings (artifacts/results/generation_design.json) are the aligner's
held-out evaluation set. No engine change may be motivated by inspecting outputs, flags or spans from
these filings. The headline aligner precision and recall are reported on gold labels from this set, with
the engine version frozen (and recorded) before those labels are examined. Results on batch 1 and
main_p0 are reported too, but labelled "development data".

## 2026-12-15 — Held-out exposure found in the 0.3.4 regression check; regression now excludes held-out

**What happened.** The 0.3.3 → 0.3.4 production regression compared all 689 production summaries, and the
hand check read 5 changed spans from the production summary of held-out filing 20261023000244 (all
`within_rounding -> exact`). The 0.3.4 rules were general (a Korean zero never supports a non-zero figure;
footnote unit scope; bare "불"; "+" spreads), but strictly the rule above was not followed for that filing.

**Fix.** `scripts/engine_regression.py` drops the 163 held-out filings unless `--include-heldout` is given,
and records `heldout_excluded` in its output. The held-out evaluation uses gold labels on the Phase 3
mitigation summaries of these filings, which have not been inspected; production summaries of held-out
filings are excluded from batch 2.

## 2026-12-15 — Second held-out exposure (0.3.4 "+" spread fix); mutation test now excludes held-out

**What happened.** The "+"-as-spread fix in 0.3.4 was found from mutation items whose Korean context was
read by hand: 20261015800437, 20261029800568 (development) and 20261201800588 (held-out). The fix is a
general grammar rule ("(+7%)", "증감율 : +7.8%", "전년 대비 +6.0%" are growth rates), and two of the three
motivating examples are development filings, but the held-out rule was not followed for that filing.

**Fix.** `scripts/mutation_test.py` skips the 163 held-out filings unless `--include-heldout` is given
(mutations are seeded per filing, so the remaining items are unchanged). Together with the regression
script, no development check reads held-out outputs any more. When the held-out evaluation is reported,
both exposures are disclosed next to it.

## 2026-12-17 — Claude P1 format failure on one held-out filing; output read for pipeline debugging

**What happened.** After the Claude plan limit reset, `mitigation` frontier_a P2 completed 163/163 and P1
162/163. The remaining P1 item (20261104800002) fails the same way on every retry, because the response is
cached: the model wrote one JSON object, stopped mid-summary, wrote "Correction, full response:" and then a
second complete JSON object. `parse_json_output` expects one object, so it raises `JSONDecodeError: Extra
data`. The two drafts give different operating profit figures (₩194.0bn, then ₩191.8bn), a self-correction
worth citing as a qualitative example.

**Decision.** Counted as a model format failure, as with the two Qwen repetition loops in main_p0. The
parser is not changed mid-experiment, so every generator is held to the same output rule.

**Held-out disclosure.** This filing is in the held-out `mitigation` set. Claude Code read this one
generation output to find the cause of a pipeline error. The source text was not compared, no flags or spans
were inspected, and no engine change follows from it.

## 2026-12-17 — Batch 1 evaluation committed as development data

`artifacts/results/batch_eval_batch1.json` (engine 0.3.5, 706 gold spans, 100 filings) is committed as a
record. It rests on 2 positive spans and on labels of unestablished reliability (see 2026-12-16), so only
counts are reported from it; its precision, recall and kappa values are not quoted as findings.

## 2026-12-17 — Second Claude format failure (P0), same rule

`mitigation` frontier_a P0 for 20260917800618 fails with the same `JSONDecodeError: Extra data` (cached, so
it repeats). Counted as a model format failure under the rule above. Its response was not opened.

## 2026-12-17 — Supersedes the two entries above: format failures are rescued, compliance is its own metric

**Why the rule changed.** Counting the two Claude responses as model failures was unfair: GPT, Gemini and
Qwen run with API-enforced JSON mode (`providers.py`), while `claude -p` cannot enforce it. A format slip
under weaker constraints says little about the model and nothing about numeric fidelity, and dropping the
filings loses paired comparisons. The owner decided (2026-12-17) to change the rule mid-experiment because
the cleaner design is worth more than keeping the first rule; this entry is the record of that change.

**New rule.** Format compliance and numeric fidelity are measured separately.
- Parsing (`parse_json_output(text, SUMMARY_KEYS)`, generation only): the whole text if it parses, else
  the last complete JSON object with headline / summary / full. Same rule for every generator. Judges keep
  the old parser.
- Compliance (`scripts/format_compliance.py` → `artifacts/results/format_compliance.json`): each raw answer
  is classed clean / fenced / wrapped / multiple / missing_keys / unparseable, with a `json_mode` column.
- Qwen's two repetition loops stay failures: the output is cut off, so there is no object to read.

**Check.** Old and new parsers on all 3,418 cached generation answers: 3,414 identical, 2 rescued (the two
Claude rows, re-read from cache with no new calls), 2 unreadable by both (Qwen loops).

## 2026-12-18 — Engine 0.3.5 frozen for the held-out evaluation

Spans for every run (production, main_p0, mitigation P0–P3, selfcons) were rebuilt with engine 0.3.5 into
`data/eval_035`; code commit, file hashes and span counts are in `artifacts/results/engine_freeze_035.json`.
Batch 2 is sampled from this build and the labeling app reads its Korean spans from it (`spans_dir` in the
batch file). No engine change until the held-out gold labels have been examined; any later engine is
reported as a separate, post-hoc result next to the frozen one.

## 2026-12-18 — P2 placeholders named after figure ids are rendered (pipeline fix, held-out data)

While checking the eval build, 2 Gemini P2 summaries had no English spans although they contained digits.
Counting token shapes only (no text read) showed leftover placeholders: Gemini had named placeholders after
the figure ids ({{k12}}) instead of n1, n2 — and declared them correctly in "numbers" — but the renderer only
recognised `n\d+`. Four Gemini P2 summaries were affected (36 placeholders). The renderer now accepts any
declared name (and renders a bare listed figure id, counted as `n_direct_ids`); all P2 rows were rebuilt
from cache (`--rerender`, 0 API calls). Claude P2: 0 rows changed; Gemini P2: those 4 rows changed. This is
a generation-pipeline fix, not an aligner change; it was found on held-out outputs and is disclosed here.

## 2026-12-20 — Batch 2 sampled from the frozen 0.3.5 build; batch 1 overlap with held-out disclosed

**Batches.** Two batches, both from `data/eval_035`, sample 0 of each run only (`--run-regex '\|0$'`, no
self-consistency draws), seed 7, 5 unflagged spans per unit, owner approved the design on 2026-12-20:
- `batch2_heldout`: held-out (`mitigation`) filings, Claude and Gemini × P0–P3, 80 units (filing × run) in
  59 filings, 532 spans (135 aligner-flagged), at most 5 flagged units per run. This is the batch the
  headline aligner precision/recall and the prompt comparison come from.
- `batch2_main`: `main` filings, the four generators on P0, 44 units in 42 filings, 280 spans (61 flagged),
  at most 6 flagged units per run. Gives per-generator gold on the model-comparison set.
Flagged units above the cap and unflagged units are sampled, so every span carries its inclusion
probability `pi`; estimates are weighted by 1/pi. No production summaries are sampled (rule of 2026-12-15).

**Check.** For all 812 spans the app's highlighted English and Korean offsets reproduce the stored span
surfaces exactly (checked in code, printing counts only, so no held-out summary text was read). No span has
a label yet. The two batches share no filing.

**Disclosure.** Batch 1 was sampled on 2026-12-14, before the held-out set was declared, and contains the
production summaries of 24 held-out filings (13 of them also appear in `batch2_heldout`). The owner read
those Korean sources while labeling batch 1 on 2026-12-16. No engine change came from batch 1 labels (0.3.5
came from main_p0 GPT flags; RESULTS 2026-12-15), and neither batch 1 error is in a held-out filing. The
held-out gold labels are on different summaries (Phase 3 mitigation runs), so the effect is limited to the
labeler having seen 13 of the 59 sources before; it is reported next to the held-out results.

## 2026-12-20 — Evaluator ready for batch 2 (spans from the batch's build, held-out flag, per-run rates)

`scripts/evaluate_batch.py` now reads spans from the batch's own `spans_dir` (batch 2: the frozen
`data/eval_035`, which alone has the P2 re-render) and marks only the held-out batch (`filings_set`
`mitigation`) as evaluation data; all other batches stay development data. `evaluate()` adds `by_run`
(generator × prompt): weighted gold error rate with a filing-cluster CI, unweighted error count, aligner
precision/recall. Check: batch 1 re-evaluated gives identical numbers (only `spans_dir` added); batch 2
spans all match an aligner status (812/812, flags agree with the sampled stratum).

**Judges on batch 2 (running).** judge_1 is the same model as generator frontier_a (Claude Opus 5.5) and
judge_2 the same as frontier_b (GPT-6.2-sol), so each judge grades its own model's summaries in part of the
batch. Judge accuracy will be reported split by own vs other generator (self-preference check).

## 2026-12-22 — Claude Opus 5.6 released mid-project: experiment models stay on claude-opus-5-5

Anthropic released Claude Opus 5.6 on 2026-12-21. Every Claude call in this project passes the exact id
(`claude -p --model claude-opus-5-5`, `providers.py`), and the last one was on 2026-12-20, so all Claude
generations (main_p0, mitigation P0–P3) and both judge_1 runs are Opus 5.5. The generator and judge stay
on `claude-opus-5-5` for the rest of the study: the batch 2 samples, the frozen 0.3.5 evaluation and the
judge outputs are all on 5.5 outputs, and switching would break the paired model and prompt comparisons.
Possible post-hoc addition (Phase 9, only if labeling time allows): Opus 5.6 on a held-out subset with
P0, labeled separately and reported as a separate result, never pooled with the 5.5 numbers. Changing the
model of the Claude Code session that writes the code does not affect any result.

## 2026-12-22 — Risk-model feature table built before any batch 2 label (Phase 7 preparation)

`src/numguard/features/build.py` (+ `scripts/build_features.py`, tests in `tests/test_features.py`) builds
one row per sample-0 English span from the frozen `data/eval_035` build, ordinals excluded: span features
(quantity type, segment, position, decimals, sign cues, range/year flags, scale conversion, table origin of
the matched source figure, alignment cost, candidate count, context similarity, scale offset, log magnitude,
log residual, aligner status and flag), generation features (generator, prompt, output length, full-list
items, spans in the summary), filing features (category, amendment flag, text statistics) and `rcept_dt`
as the time-split key only. No label, judge output or later-dated field is read (a test asserts the
absence of label/judge columns). All 1,518 labeled or to-be-labeled spans (batch 1, batch 2) map to a row.

**Self-consistency (Qwen on the 160 self-consistency filings only).** `sc_agree`: share of the 3 extra
samples (t = 0.7) with a figure of the same type and currency that matches the canonical key or lies within
the coarser of the two displayed precisions; a sample without figures counts as disagreeing. `sc_contradict`:
share of samples that render the same source figure (same aligner candidate and type) with no agreeing
value. Two corrections were made while checking cases by hand, before any label exists: agreement first
used only the greedy figure's tolerance (₩10.15tn vs ₩10,149,973,542,580 counted as a contradiction), and
`sc_agree` alone could not tell "written differently" from "not mentioned", hence `sc_contradict`.
Limitation: the candidate link comes from the aligner, so contradictions inherit its matching errors.

## 2026-12-22 — Batch 2 redrawn: the first sample could not reach 21–28% of the unflagged spans

**What was wrong.** The 2026-12-20 batch 2 samples used batch 1's quota design (run × filing category,
largest-remainder quotas). With 8 or 4 runs and about 40 or 20 random summaries, most strata got a quota of
zero: 72 of 112 held-out strata and 40 of 60 main strata. Their spans (6,315 of 30,500 in the held-out unflagged
summaries, 7,853 of 28,162 in main) had inclusion probability 0, so no weighting could represent them: the
weights summed to 86% (held-out) and 68% (main) of the population, 54% for GPT. The check recorded on
2026-12-20 covered highlight offsets and duplicates, not coverage. Found by comparing Σ1/π with population
counts during a code review (Claude Code session on Opus 5.6). The analysis plan's statement that the
batches estimate "every numeric span" was therefore not true of those samples.

**Fix.** `src/numguard/sampling.py`, `make_label_sample.py --design pps`: per run, separately for flagged and
unflagged spans, summaries drawn systematically with probability proportional to size along a
category-ordered list, then up to k spans each. Tests simulate 4,000 draws: every span is reachable,
empirical inclusion frequencies match π, and 1/π totals are unbiased. Quota design kept; it reproduces batch 1
and the old batch 2 item for item.

| | spans | of which unflagged | effective unflagged sample (Kish) | Σ1/π ÷ population |
|---|---|---|---|---|
| held-out, old → new | 532 → 391 | 397 → 275 | 116 → 255 | 0.86 → 0.999 |
| main, old → new | 280 → 266 | 219 → 191 | 60 → 177 | 0.68 → 0.995 |

Commands: `--design pps --spans-dir data/eval_035 --run-regex '\|0$'` with, for `batch2_heldout`, `--runs
frontier_a low_cost --filings mitigation --n-flagged-units 6 --n-unflagged-units 5 --k-flagged 4
--k-unflagged 7`; for `batch2_main`, `--runs frontier_a frontier_b low_cost open_weight --filings main
--n-flagged-units 8 --n-unflagged-units 7 --k-flagged 4 --k-unflagged 7`. One draw, seed 7, not re-drawn.

**Timing.** No batch 2 label existed when the files were replaced (2026-12-22 11:49:36); the first batch 2
label was saved at 11:52:07 on the new sample. This entry is committed after that first label. The old
samples are in `labeling/sample/superseded/`; judge outputs on them were moved aside unopened and both
judges are re-run on the new samples. 15 of the 57 held-out filings also appear in batch 1.

**Labeling app.** Fixed at the same time: a replaced sample file is picked up at once (it was cached); each
label carries an opaque token of the item on screen and is refused if the sample changed; a failed save no
longer advances; a second key press during a save can no longer label or skip the next item.

## 2026-12-22 — Batch 1 relabel result, and why error labels get a second look

`artifacts/results/relabel_eval_batch1_relabel.json`: 39 of 40 labels agree; 1 of 30 flagged spans went from
`correct` to `sign_or_direction_error`, 0 of 10 unflagged changed. The changed span is the "0" of "per 0.5mL"
(20261007800667); the source reads "10mg / 0.5mL", so the summary is right and the second label looks like a
wrong key. Batch 1 gold stays `correct` unless the owner says otherwise. Kappa is 0 here only because one
pass has a single class; it is not reported. A single wrong key on an unflagged batch 2 span would stand for
up to 248 spans, hence the confirmation step added to the plan.

## 2026-12-22 — Scope of Phases 7–8 set by how many errors and filings there are

- **Guarantee level.** A conformal risk-control bound cannot certify a level below 1/(n+1) for n calibration
  filings, even with no observed loss. All three batches cover 179 distinct filings; the brief's 20% calibration split
  leaves about 36, so α = 1% and 2% are out of reach. Levels 5%, 10% and 20% are targeted, and the smallest
  level the calibration set can certify is printed next to them.
- **Evaluation.** A 60/20/20 time split would leave about 36 test filings and very few errors. Primary:
  filing-grouped cross-validation on gold with cluster-bootstrap intervals. The time split becomes a
  secondary drift check.
- **Models.** With tens of gold errors: aligner flag (B0), B0 or scale conversion (B1), then a penalised
  logistic regression on a few pre-chosen features. A boosted model is added only if it beats that beyond
  the interval. LightGBM does not load on this machine (libomp missing); scikit-learn's
  HistGradientBoosting has the same monotone constraints and needs no system install. The cross-encoder
  (M3) is dropped.
- **Question.** "How much does a model add beyond the deterministic aligner?" stays the centre; "nothing
  measurable" is an acceptable, reportable answer.

## 2026-12-22 — Guards on frozen data

`make spans`, `make build-data` and `make reproduce` would have overwritten the 0.3.1 build behind the batch 1
labels or replaced the 2026-12-14 snapshot, and `make clean` deleted `data/interim`. `ingest.py` and
`build_spans.py` now refuse to replace existing data without `--force` (checked by reading, not by running
them on the real data); `clean` only removes dbt output; `make verify-freeze` checks the frozen files and
engine code against `engine_freeze_035.json` (passes). The Claude transport raises if another model than the pinned one answers.

## 2026-12-22 — Batch 2 main: correct rounding was labeled as an error; second look, `rounded` label

**What happened.** The owner finished `batch2_main` (266/266) and said that rounded figures were marked as
errors on purpose, because a figure should match the source exactly. `labeling/GUIDELINES.md`, the judge
prompt and the analysis plan count rounding to the displayed precision as correct. Of 35 spans whose
aligner status is `within_rounding`, 22 are labeled `value_error` and 13 `correct` (5 of them years), so the
stricter rule was not applied throughout either. Taken as labeled, the weighted span error rate of the two frontier
generators together is 21%; without the `within_rounding` spans it is 4%. The analyst read these labels with
aligner statuses and sources; judge outputs stay unopened.

**Decision** (Claude Code; the owner delegated design decisions on 2026-12-20). The definition stays: a figure
right at its displayed precision is not an error (₩54.2bn for 54,197백만원). Wrong rounding stays an error
(₩4.68tn for 46,856억원). No label is edited or recoded by code: recoding with the aligner's
`within_rounding` status would let the system under test decide its own gold. Instead:
- New label `rounded` (key `r`, schema v2.1): right at the displayed precision, not exact. Counted as correct,
  reported separately, so the owner's stricter view is on record. Judges keep their vocabulary.
- `batch2_main_relabel`: all 63 spans not labeled `correct` plus 20 labeled `correct`, mixed, first labels
  hidden. Done without the 3-day wait because it applies a clarified definition; it is not used as an
  intra-rater reliability estimate. `evaluate_batch.py --settled` uses the second label where there is one.
  First-pass results are kept as such.
- The held-out batch had no label yet, so its definition is fixed before labeling starts.

**App bug found on the way.** Browser shortcuts (Cmd+1…9, Cmd+R) were taken as label keys, and letter keys did
nothing with the Korean keyboard on. Both fixed; the last saved label is now shown. Three `exact` spans
labeled `sign_or_direction_error` (key 5) may be such slips; whether they are cannot be known, and the second look covers them.

## 2026-12-22 — The owner's batch 2 labels are not usable as gold; reference labels become evidence-checked

**What happened.** The owner finished the second look (83/83) and asked to stop labeling. The two passes on the
same 63 non-correct spans moved in opposite directions: first correct rounding was marked wrong, then real
errors were marked right. 46 of 52 spans first labeled `value_error` or `date_or_period_error` became
`correct`/`rounded`. Among spans finally labeled correct, both judges say error on 36 and the aligner flags 33 of
those. The filings' own unit headers settle many of them: "단위 : 억원" with 2,867 stated as ₩2,867bn (₩286.7bn),
"백만원" with 6,086,097 stated as ₩608.6bn (₩6.09tn), "조원" with 107.40 stated as ₩107.4bn (₩107.4tn), 46,856억원
stated as ₩4.68tn (₩4.69tn). As gold these labels would give aligner precision 2% and no Gemini errors, both false.

**Decision.** `batch2_main` human labels are not used as gold and no accuracy figure is quoted from them (files
kept: `labeling/labels/`, `artifacts/results/superseded/`). Batch 1 was labeled the same way and its "2 errors in
706" is not quoted as an error rate either. The project no longer claims a human-labeled gold set.

**Replacement (owner delegated; no more labeling is asked for).** `scripts/adjudicate.py`: Claude Opus 5.6 labels
every sampled span and must quote the filing and its unit header and give the value in won. It sees neither the generator,
the aligner status nor any earlier label. Code independent of the engine (`src/numguard/models/evidence.py`)
checks that the quotes exist and that the arithmetic fits the label. Whatever fails, and every span where it
disagrees with an answer both judges share, is reviewed by hand against the filing by Claude Code, with a
written reason per change. These are called **evidence-checked reference labels**, never human labels.

**Limits, stated wherever results are.** The adjudicator is an LLM from the same family as one generator
(Claude) and one judge; attribution errors are not checked by arithmetic; the reviewer is the same model as the
adjudicator. Agreement with the GPT judge, reported by generator, is the outside check.

## 2026-12-22 — Reference labels finished; design of the last analyses fixed before they are run

**State.** P1–P3 and H4 have been computed (`ref_eval_batch2_*.json`). Nothing below has been run yet.

**H1–H3** (`scripts/analyze_errors.py`). As in the plan: GEE logit, filing clusters, 1/π weights, pooled batches with a
batch term for H1–H2; held-out spans with generator and prompt terms for H3; Holm over the tests that can be
fitted (H4 cannot: no error in the GPT summaries). Two notes. H2 uses only spans with a matched source candidate, because
a figure without one has no table to come from. Working correlation is independence, as in the H4 code
committed earlier, not exchangeable as the plan says: with weights that vary within a cluster the
exchangeable estimate is not consistent; standard errors are cluster-robust either way. The mixed model is
not fitted: weighted, with most filings showing no error, it would add nothing that can be checked.

**Risk model (Phase 7).** Pooled batch 2 spans; batch 1 is left out because its labels come from the owner,
whose batch 2 labels were rejected. Penalised logistic regression (C = 1, standardised inputs, 1/π weights scaled to mean 1),
features fixed now: aligner flag, log alignment cost, context similarity, scale conversion, figure in a table,
log number of candidates, log spans in the summary, money, percent, date or period. Generator is not a feature (a
model that learns "Qwen is bad" is not checking numbers); one sensitivity run adds it. HistGradientBoosting
with the same inputs is run once for comparison. Scores are out-of-fold (5 filing-grouped folds, seed 0).
Measure: weighted recall when each score may alert on the same weighted share of spans as the aligner flag,
and at 5% and 10% of spans, with filing-bootstrap intervals on the difference to the aligner flag
followed by random order.

**Conformal guarantee: dropped.** Without any review the weighted error share per span is 1.8% (held-out) and 4.8%
(main), so a guarantee at 5%, 10% or 20% holds for a policy that checks nothing. Levels below that cannot be certified in a useful
way with 113 filings, and a guarantee per summary needs every span of a summary labeled, which the sample
does not have. A formula that always says yes is worse than none.

**Cost table (Phase 8).** Per 100 summaries: alerts, errors caught, errors left, share of alerts that are
right, and API cost, for no check, aligner, GPT judge, Claude judge, aligner or judge. No assumed wage or loss amounts.

## 2026-12-22 — What the reference labels showed, and what follows

**Numbers** are in RESULTS.md (same date) and `artifacts/results/ref_eval_batch2_*.json`, `error_analysis.json`.

- **The mutation test does not stand for real errors.** It injects wrong digits, units, signs and dates, and
  the aligner finds 94% of those. Most real errors it misses are right figures bound to the wrong company,
  item or period. The 94% may only be quoted together with the held-out recall.
- **Reference rule.** Requiring both judges to disagree with the adjudicator was too weak: two Claude models
  can share a blind spot and outvote GPT. Next time any disagreement goes to review from the start, and the
  adjudicator should not share a family with a judge.
- **Reviewer error.** In the audit the reviewer first read the Woori Bank operating profit as correct and
  noticed the parent company only after reading the disagreement list. The review log says so.
- **Product.** `numguard check` stays aligner-only and now prints what it does not check. Neither a risk
  score nor a guarantee is shipped.
- **Next engine (not done).** A rule for subsidiary filings: the header "자회사인 X 의 주요경영사항" names whose
  figures follow. It was found on held-out filings, so it can only be tested on new ones.
