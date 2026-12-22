# RESULTS — append-only experiment log

Every entry: date, phase, setup, data slice, numbers (with the results file they come from), decision.
Numbers in this file are copied from files under `artifacts/results/` by the scripts that produced them.


## 2026-12-14 — Phase 1 — data profile

**Setup.** Ingest of Seoul Tape files (read-only) → Parquet → dbt-duckdb staging/intermediate/marts; 46 dbt models and tests pass.

**Data slice.** All filings with an English production summary.

**Numbers** (from `artifacts/results/data_profile.json`):
- `quality.total_filings` = 689
- `n_companies` = 165
- `date_range` = lo: 2026-09-08, hi: 2026-12-14
- `quality.amended_filing` = 61
- `quality.extreme_length_gt_40000_chars` = 10
- `truncated_at_60000` = 7
- `ko_spans_per_filing.total` = 53881
- `en_spans.total` = 29747
- `legacy_verifier` = ok: 689, not_ok: 0, n: 689

**Decision.** Keep all filings; flag partial/truncated/weekly-feed sources; amended filings grouped with their original (see docs/data_card.md).

## 2026-12-14 — Phase 2 — new aligner vs legacy verify.py on production summaries

**Setup.** Engine 0.3.0 (KO/EN numeric grammar, Hungarian alignment per segment, lexical + multilingual-e5-small context). Legacy verify.py loaded read-only and run on the same summaries.

**Data slice.** 689 production summaries (generator seoultape_prod).

**Numbers** (from `artifacts/results/phase2_legacy_comparison.json`):
- `legacy_flagged_filings` = 0
- `aligner_flagged_filings` = 53
- `aligner_only` = 53
- `legacy_only` = 0
- `aligner_flagged_spans_by_status` = scale_mismatch: 54, unsupported: 46, sign_mismatch: 9
- `aligner_flagged_spans_by_qtype` = currency: 68, date: 18, percent: 7, plain: 7, period: 5, year: 4

**Decision.** All disagreements are aligner-only (the production corpus was pre-filtered by the legacy verifier). The span list in artifacts/results/phase2_disagreements.csv becomes a labeling priority stratum. Hypothesis to test in Phase 9 mutation testing: legacy close() accepts any of 6 unit multipliers for every source number, so it cannot detect 만/억-type scale errors.

## 2026-12-14 — Phase 9 (aligner + legacy part) — mutation testing, engine 0.3.0

**Setup.** One synthetic error per mutation type per filing, injected into a span the aligner currently supports. Detection = mutated span flagged (aligner) / filing flagged (legacy verify.py, which passes every clean production summary). Lexical context backend. A first run had a span-lookup bug (any earlier span matched); fixed before this entry, numbers below are from the corrected run.

**Data slice.** 689 production summaries; 4,190 mutations.

**Numbers** (from `artifacts/results/mutation_test.json`):
- `overall` = n: 4190, aligner_span_recall: 0.8568, aligner_filing_recall: 0.857, legacy_filing_recall: 0.4363
- `by_kind.scale_x1e4.aligner_span_recall` = 0.9946
- `by_kind.scale_x1e-4.aligner_span_recall` = 0.9658
- `by_kind.decimal_shift.aligner_span_recall` = 0.9492
- `by_kind.digit_transposition.aligner_span_recall` = 0.9422
- `by_kind.sign_flip.aligner_span_recall` = 0.9641
- `by_kind.pct_to_pp.aligner_span_recall` = 0.209
- `by_kind.wrong_year.aligner_span_recall` = 0.8795
- `by_kind.scale_x1e4.legacy_filing_recall` = 0.2047
- `by_kind.scale_x1e-4.legacy_filing_recall` = 0.6595
- `by_kind.decimal_shift.legacy_filing_recall` = 0.6394
- `by_kind.digit_transposition.legacy_filing_recall` = 0.8163
- `by_kind.sign_flip.legacy_filing_recall` = 0
- `by_kind.pct_to_pp.legacy_filing_recall` = 0
- `by_kind.wrong_year.legacy_filing_recall` = 0.6575

**Decision.** Hypothesis confirmed: legacy verify.py misses most 10^4 scale errors and every sign flip. Aligner blind spot: % → percentage points (it treats table-header % as compatible with pp by design). Wrong-year and decimal-shift misses are mostly cases where the mutated value also exists in the source (detection ceiling). Next: tighten % vs pp compatibility in engine 0.3.1, check the false-flag cost on production pp spans, re-run.

## 2026-12-14 — Phase 9 — mutation testing re-run, engine 0.3.1 (% vs pp made a type conflict)

**Setup.** Change: EN percent ↔ KO percentage point (and the reverse) is a type mismatch; a source cell with a rate reading is no longer matched through its bare-number reading. Same mutation protocol and seed as the 0.3.0 entry. Caveat: the fix was motivated by the mutation test itself, so these mutation numbers are a development metric, not a held-out estimate; gold labels are the real test.

**Data slice.** 689 production summaries; 4,190 mutations. Production statuses before/after the change: 0 spans changed (data/interim rebuild diff).

**Numbers** (from `artifacts/results/mutation_test.json`):
- `engine_version` = 0.3.1
- `overall` = n: 4190, aligner_span_recall: 0.9408, aligner_filing_recall: 0.9408, legacy_filing_recall: 0.4363
- `by_kind.pct_to_pp.aligner_span_recall` = 0.8965

**Decision.** Keep 0.3.1. Remaining misses are mostly mutated values that also occur in the source (detection ceiling for any value-matching checker); the learned risk model and judges are compared on the same mutations once they exist.

## 2026-12-15 — Phase 2 — engine regression 0.3.1 → 0.3.3 on production summaries

**Setup.** Rebuilt every span with engine 0.3.3 (`scripts/build_spans.py --embed --out data/interim_033`; same e5-small context backend) and compared it with the frozen 0.3.1 build in `data/interim` (kept unchanged: the labeling app reads its Korean span ids). Spans matched on (rcept_no, run_id, segment, start, end) with `scripts/engine_regression.py`. Every changed span was read against the source by hand.

**Data slice.** 689 production summaries (`seoultape_prod`), 29,747 English numeric spans in both versions.

**Numbers** (from `artifacts/results/engine_regression_033.json`):
- `n_spans_matched` = 29722, `n_spans_old_only` = 25, `n_spans_new_only` = 25 (boundary change only: ISO currency prefix now part of the span, e.g. "PHP 24.39"; all 25 exact in both)
- `n_status_changed_matched` = 24: `exact->within_rounding` 15, `scale_mismatch->exact` 8, `scale_mismatch->within_rounding` 1
- `flagged_filings_old` = 53, `flagged_filings_new` = 51, `flagged_filings_new_only` = 0

**Hand check.**
- 25 boundary changes (SAR, TWD, VND, PHP, NOK, KZT amounts): intended (ISO codes). Correct.
- 20261026000150 (unflagged now): 8 ₩ amounts scale_mismatch → exact because the quoted footnote unit ('백만원') is now read. Correct. **But** the same footnote scope (up to 2,500 characters before it) also turns list numbers and counts into ₩ million amounts, and 12 English list numbers ("1.", "12.") are now `within_rounding` against a Korean "0" (₩0 million, tolerance ₩500,000).
- 20261020000004 (unflagged now): years "2022"/"2023" now match "2022.03.31"/"2023.03.31" (year vs date → within_rounding); the old "2023" scale_mismatch was a false alarm. Correct.
- 20261214000001: "2023" exact → within_rounding (year vs date). Harmless.

**Bug found (pre-existing, widened by 0.3.3).** A Korean zero inside a scaled-unit scope supports any English plain number below the unit's rounding tolerance. Spans whose only support is a Korean "0": 0.3.1 — 7 spans in 2 production filings (e.g. "368,858" in 20261207800796); 0.3.3 — 20 spans in 3 production filings and 10 spans in the four Phase 3 generators. These are possible missed errors (false "supported"), not false alarms. Pre-existing too: "7 불참" in a board-attendance line is read as USD 7 ("불" = dollar).

**Decision.** 0.3.3's intended fixes behave as designed on production (2 false-alarm filings removed, none added). Before freezing the engine for evaluation: (1) a zero never supports a non-zero number (one-line rule in `align/aligner.py`), (2) footnote unit scope must not cover list numbers and counts, (3) "불" as USD only right after a number with no Hangul following. Pending owner OK as engine 0.3.4, then re-run this regression and the mutation test.

## 2026-12-15 — Phase 2 — engine 0.3.4: zero support, footnote scope, "불", growth-rate "+"

**Setup.** Four parser/aligner fixes, each with a test that fails on 0.3.3: (1) a Korean zero (or "-" cell) never supports a non-zero English figure (`align/aligner.py`); (2) a footnote unit ("상기 금액 단위는 '백만원'") starts at the table title "【...】" when one exists, and item numbers ("12.", "주2)") never take a table unit; (3) bare "불" is USD only when attached to the number and not followed by Hangul ("7 불참(명)" is a count); (4) "+" marks a rate spread only after "금리" or another percentage ("(1.175%) + 연 1.500%"), not in a growth rate ("(+7%)", "전년 대비 +6.0%") — a side effect of 0.3.3 found by the mutation re-run. A first attempt (a non-money row label blocks the table unit) flagged 124 extra production filings because column labels like "증감율(%)" sit next to amounts; it was dropped before this entry. Rebuilt spans: `data/interim_034`; regression vs `data/interim_033` with `scripts/engine_regression.py --tag 034`; mutation test re-run with the same seed.

**Data slice.** 689 production summaries (29,747 English spans); four Phase 3 generators on the 324 main-design filings; 4,190 mutations.

**Numbers** (from `artifacts/results/engine_regression_034.json`, `artifacts/results/mutation_test.json`):
- production: `n_status_changed_matched` = 22, all `within_rounding->exact`; `flagged_filings_old` = 51, `flagged_filings_new` = 51
- spans whose best support is a Korean zero: 30 (0.3.3, all runs) → 0 (0.3.4)
- mutation `overall.aligner_span_recall` = 0.9396 (0.3.1 run: 0.9408), `legacy_filing_recall` = 0.4375
- on the 4,164 mutation items identical in the 0.3.1 and 0.3.4 runs (the other 26 differ because the 0.3.2–0.3.3 English parser changed which spans get mutated): aligner recall 0.9407 → 0.9400, legacy 0.4376 → 0.4376

**Hand check.**
- 22 production changes: each English number (e.g. "368,858", list number "12") was supported by a Korean "0" and is now matched to the identical Korean number. Correct.
- Generators: 10 changes, no flagged-filing change. Notable: Qwen "₩81.8bn" / "₩824.86bn" / "₩595.89bn" were matched to an item number "1." (via the footnote unit); now matched to 81,886 / 824,867 / 595,897 백만원 — truncated instead of rounded. Claude "83.3%" now matched to source 88.3 instead of "0.0".
- Mutation items newly missed (3 + 1): three wrong-year mutations ("2025-12-31") where that date is in the source ("2025년 말 연결재무제표 기준"; 0.3.2 reads year-end as a date) — detection ceiling; one pct→pp mutation of a rate spread where "percentage points" is actually correct. Newly caught: 1 ("₩10,000" was supported by a zero).

**Decision.** Keep 0.3.4. The labeling app keeps reading the frozen 0.3.1 spans in `data/interim` (Korean span ids). Mutation numbers remain a development metric.

## 2026-12-15 — Phase 3 — main_p0 generation complete; aligner suspect rates per generator (engine 0.3.4)

**Setup.** Same 324 stratified filings (`generation_design.json` `main`), prompt P0, four generators. Gemini free tier finished after the daily quota reset (9 rows failed on network errors and were retried). Suspect rates by `scripts/flag_rates.py --spans data/interim_034 --tag 034`; a filing is flagged when any English numeric span is not exact / within_rounding. Production summaries are shown on the same 324 filings for reference. Wilson 95% intervals treat filings as independent.

**Data slice.** Generated: Claude 324, GPT 324, Gemini 324, Qwen 322 (2 repetition loops hit the output cap; counted as model failures).

**Numbers** (from `artifacts/results/flag_rates_034.json`):
- `frontier_a:claude-opus-5-5` flagged_filing_share = 0.1173 (38/324), spans_per_filing = 37.98, flagged spans 70
- `frontier_b:gpt-6.2-sol` flagged_filing_share = 0.1204 (39/324), spans_per_filing = 34.68, flagged spans 96 (sign_mismatch 41)
- `low_cost:gemini-3.5-flash-lite` flagged_filing_share = 0.1636 (53/324), spans_per_filing = 19.28, flagged spans 97
- `open_weight:qwen3:14b` flagged_filing_share = 0.3696 (119/322), spans_per_filing = 23.49, flagged spans 800 (scale_mismatch 677)
- `seoultape_prod` flagged_filing_share = 0.071 (23/324)

**Hand check.**
- Qwen scale_mismatch, 8 random spans: all 8 look like real unit errors (e.g. source 6,900억원 → "₩6,900 billion"; 720억원 → "₩720bn"; 6,547,403백만원 → "₩6.547bn").
- GPT sign_mismatch, 8 random spans (11 filings hold all 41): all 8 are aligner false alarms — a sign word that covers a coordinated second figure ("down 8.4% from … and 8.1% from …"), a discount rate ("16.67% below" vs "할인율 16.67"), sales deductions written as positive amounts ("매출차감 -109").

**Decision.** These are suspicion rates, not error rates; they are not a model ranking. The gap between Qwen and the others looks real (scale errors), while GPT's sign flags are mostly aligner errors, so the false-alarm rate differs by generator — gold labels must cover every generator. Candidate engine fix (0.3.5, general grammar): carry a sign cue across coordinated figures ("down X% … and Y%").

## 2026-12-15 — Phase 2 — engine 0.3.5: decline cue carried across base amounts (held-out excluded)

**Setup.** English parser: a decline cue on a rate carries to the next rate of the same type in the same segment even with base amounts in between ("down 8.4% from ₩76.310bn in October and 8.1% from ₩76.111bn"), unless a direction word lies between them (inflected forms included: "increased") or right after the second rate ("151.9% higher", "a 9.0% increase"). A first version missed both of those and added 6 false sign flags (all now tests). Spans rebuilt in `data/interim_035`; regression vs `data/interim_034` per run with the 163 held-out filings excluded (`heldout_excluded: true`). Self-consistency samples now have their own run_id (`|t0.7`) — they had shared the greedy Qwen run_id on 160 filings; `flag_rates.py` counts main_p0 and production only. The 0.3.4 suspect rates were recomputed with the new filter and are unchanged (self-consistency started after that build).

**Data slice.** Main design (324 filings) for four generators; production summaries of the 526 non-held-out filings; mutation test on the same 526 filings (3,186 mutations).

**Numbers** (from `artifacts/results/engine_regression_035_*.json`, `artifacts/results/flag_rates_035.json`, `artifacts/results/mutation_test.json`):
- status changes: production 0; Claude 1, GPT 13, Gemini 9, Qwen 21 — all `sign_mismatch->exact`
- flagged filings 0.3.4 → 0.3.5: Claude 38 → 38, GPT 39 → 36, Gemini 53 → 48, Qwen 119 → 118, production 36 → 36 (526 filings)
- `flag_rates_035`: flagged_filing_share Claude 0.1173, GPT 0.1111, Gemini 0.1481, Qwen 0.3665, production 0.071 (324 filings)
- mutation (526 filings): `overall.aligner_span_recall` = 0.9407, `legacy_filing_recall` = 0.4357; item-level identical to 0.3.4 on the same 3,186 items (0 changes)

**Hand check.** All 44 changed spans read in context: 42 are "down X% … and Y% from …" (or "a X% decrease … and a Y% increase", where 0.3.4's adjacent-pair rule wrongly carried the decline cue to the increase); 2 are "revised from a 27.4% decline to a 37.4% increase". All correct.

**Decision.** Keep 0.3.5. Remaining GPT sign flags (28 spans) are not reviewed further now; gold labels will measure them.

## 2026-12-17 — Phase 3 — mitigation generation complete (Claude and Gemini, P0–P3, held-out filings)

**Setup.** The 163 held-out `mitigation` filings (`generation_design.json`), prompts P0–P3, frontier_a
(`claude-opus-5-5`, Claude plan) and low_cost (`gemini-3.5-flash-lite`, free tier). Plan limits and the
Gemini daily quota stopped several runs; failed rows were retried after the resets (rows that failed on
429 / 503 / plan limit all succeeded on retry). Counts by `scripts/generation_status.py mitigation`, which
reads no summary text (held-out rule).

**Numbers** (from `artifacts/results/generation_status_mitigation.json`):
- Claude P0 162/163, P1 162/163, P2 163/163, P3 163/163; Gemini P0–P3 163/163 each
- failures: 2, both Claude `JSONDecodeError` (P0 20260917800618, P1 20261104800002), cached responses, so
  retries repeat them
- empty headline / summary / full list: 0 in every run; median full-list items: Claude 12–13, Gemini 8–9
- P2 renderer: Claude 4,863 placeholders, 0 unresolved, 28 digits written outside placeholders; Gemini
  2,719 placeholders, 0 unresolved, 127 digits outside placeholders, 32 duplicated signs/units removed

**Hand check.** None of the summary text was read. For the P1 failure, one raw response was read to find
the cause (two JSON objects; see `docs/decisions.md` 2026-12-17); the P0 failure has the same parser error
and was not opened.

**Decision.** Both failures count as model format failures. Spend unchanged at $3.82 (cap $9.50).

## 2026-12-17 — Phase 3 — output-format compliance per generator; two Claude rows rescued

**Setup.** Rule change in `docs/decisions.md` (2026-12-17, supersedes). `scripts/format_compliance.py`
classifies every cached raw answer of the final runs (main_p0, mitigation, selfcons; P3 draft and check
steps separately). Counts only; no text read.

**Numbers** (from `artifacts/results/format_compliance.json`, `artifacts/results/generation_status_mitigation.json`):
- JSON mode on (GPT, Gemini, Qwen): clean 324/324, 324/324, 322/324 (2 unparseable, the repetition loops)
  in main_p0; Gemini clean 163/163 in every mitigation step; Qwen selfcons clean 480/480
- JSON mode off (Claude): main_p0 clean 169, fenced 155, of 324; in mitigation, clean 82–88 and fenced
  74–80 per step, plus 1 multiple (P0), 1 multiple (P1), 1 wrapped (P2), 1 wrapped (P3 draft)
- every Claude answer is usable under the new rule; mitigation frontier_a P0 and P1 now 163/163

**Hand check.** Parser regression on all 3,418 cached answers (3,414 identical, 2 rescued, 2 unreadable by
both); 4 new unit tests (`tests/test_patterns.py`); full pytest suite passes.

**Decision.** Report format compliance as its own table with the JSON-mode column; do not rank models on it.
Claude's fenced answers are a markdown habit, not a content problem.

## 2026-12-18 — Phase 2/4 — engine 0.3.5 frozen; P2 re-render

**Setup.** Full span rebuild with engine 0.3.5 (`scripts/build_spans.py --embed --out data/eval_035`),
after the P2 renderer fix and `--rerender` of mitigation P2 (decisions 2026-12-18).

**Numbers** (from `artifacts/results/engine_freeze_035.json`, `artifacts/results/generation_status_mitigation.json`):
- engine_version 0.3.5, code commit 76709c0, 4 parquet files hashed
- rebuild vs the pre-fix eval build: identical except 38 spans in the 4 re-rendered Gemini P2 summaries
- overlap with `data/interim_035` (73,299 spans): 0 status differences
- correction to the 2026-12-17 entry: Gemini P2 digits outside placeholders is 72, not 127 (the 127 counted
  digits inside unrecognised {{k..}} placeholders)

**Decision.** `data/eval_035` is the frozen build for batch 2 and the held-out evaluation.

## 2026-12-20 — Phase 4 — batch 2 samples (engine 0.3.5 frozen build)

| batch | filings | units | spans | flagged spans | runs |
|---|---|---|---|---|---|
| batch2_heldout | 59 | 80 | 532 | 135 | Claude, Gemini × P0–P3 (held-out filings) |
| batch2_main | 42 | 44 | 280 | 61 | Claude, GPT, Gemini, Qwen × P0 (main filings) |

Source: `labeling/sample/batch2_heldout.json`, `labeling/sample/batch2_main.json` (scripts/make_label_sample.py,
seed 7; commands in docs/HANDOFF.md §10). All 812 highlight offsets verified against `data/eval_035` spans.

## 2026-12-20 — Phase 4 — LLM judges on batch 2 (counts only; labels unseen until gold is in)

| judge | model | batch2_main (44 summaries, 280 spans) | batch2_heldout (80 summaries, 532 spans) | cost |
|---|---|---|---|---|
| judge_1 | claude-opus-5-5 (plan) | 44/44 ok | 80/80 ok | $0 |
| judge_2 | gpt-6.2-sol | 44/44 ok | 80/80 ok | $0.65 (dry-run estimate $1.13 with ×1.3 margin) |

"ok" = every sampled span got a valid label. Outputs: `artifacts/judges/batch2_*__judge_*.jsonl` (not committed).
Project LLM spend: $4.48 of the $9.50 cap (`artifacts/llm_calls.jsonl`).

## 2026-12-22 — Pre-registration: analysis plan for the batch 2 gold labels

`docs/analysis_plan.md` fixes, before any batch 2 or relabel label exists, the estimands, weights, CIs,
primary analyses P1–P6, hypotheses H1–H4 with model and fallback rules (GEE primary; mixed model only with
≥ 40 gold errors; no regression below 20), and reporting rules. Design fact recorded there (from the
sample files, no labels): unflagged spans carry 98.3% (held-out) and 97.1% (main) of the population weight,
with unflagged weights up to 646 and 1,104, so aligner recall will rest on the few errors found among
unflagged spans; a 95th-percentile weight-trimming sensitivity analysis is pre-specified.

## 2026-12-22 — Phase 7 prep — feature table (no labels used)

`data/processed/features_035.parquet` (not committed; manifest `artifacts/results/features_035_manifest.json`):
103,131 sample-0 spans, engine 0.3.5. Self-consistency available on 3,698 Qwen greedy spans in 159 filings
(one of the 160 has no greedy output): `sc_agree` 1.0 for 2,502, 0.667 for 696, 0.333 for 281, 0 for 219;
`sc_contradict` > 0 for 159. Descriptive only (aligner flag is not gold): among those Qwen spans,
the share with any contradiction is higher for aligner-flagged spans than for unflagged ones; its value as a
predictor is measured on gold labels in Phase 7.
- addendum (same day, from `data/processed/features_035.parquet` after the tolerance fix): `sc_contradict` > 0
  for 108 of 447 aligner-flagged and 51 of 3,251 unflagged Qwen spans.

## 2026-12-22 — Batch 2 redrawn; batch 1 relabel; label-free prompt profile

- Batch 2 samples replaced before any label (decisions 2026-12-22): 391 held-out and 266 main spans. The
  2026-12-20 entry's samples, and its judge runs, are superseded.
- Batch 1 relabel: 39/40 agree; the one change is a probable wrong key (`relabel_eval_batch1_relabel.json`).
- Prompt profile, 163 held-out filings (`prompt_profile.json`). Claude cost is the list-price equivalent
  ($4 / $20 per million tokens); it ran on the plan. "Figures" = distinct source figures stated with aligner
  support; difference to P0 paired by filing, 95% bootstrap interval.

| generator | prompt | median latency (s) | list price per 100 filings | figures vs P0 |
|---|---|---|---|---|
| Claude Opus 5.5 | P0 | 8.8 | $3.13 | – |
| | P1 | 10.3 | $3.70 | +1.07 [0.67, 1.49] |
| | P2 | 18.6 | $5.50 | −2.65 [−3.69, −1.77] |
| | P3 | 18.7 | $6.72 | +0.18 [−0.21, 0.64] |
| Gemini 3.5 Flash-Lite | P0 | 1.6 | – | – |
| | P1 | 3.9 | – | +3.52 [2.26, 4.87] |
| | P2 | 7.0 | – | −0.78 [−1.61, 0.08] |
| | P3 | 3.6 | – | +0.26 [−0.34, 0.93] |

P2 spends more and states fewer figures; whether it is more accurate needs gold labels.

## 2026-12-22 — Phase 4 — LLM judges on the redrawn batch 2 (counts only, labels unopened)

Both judges answered every sampled span: 60/60 summaries (266 spans) in `batch2_main` and 87/87 (391 spans)
in `batch2_heldout`, no failed calls. judge_1 `claude-opus-5-5` (plan, $0), judge_2 `gpt-6.2-sol` ($1.01).
Project LLM spend: $5.49 of the $9.50 cap. Replaces the 2026-12-20 judge entry.

## 2026-12-22 — P1–P3, H1–H4 on the evidence-checked reference labels (not human labels)

Sources: `reference_batch2_*.json`, `ref_eval_batch2_*.json`, `error_analysis.json`. Weighted by 1/π, 95% intervals from a
filing bootstrap. "Committed rule" is the reference as fixed before the run and is primary; "extended" adds the
manual review of all spans on which adjudicator and judges disagreed (plan, last amendment).

**Reference.** 391 held-out spans: 40 errors (extended 47, of which 8 are sums the summary worked out correctly).
266 development spans: 44 errors (extended 44, 4 correct sums). Mechanical checks failed on 2 spans, both cut by the
span detector and correct. No span contradicted an answer both judges shared. Random audit: 0 of 30 changed (main),
1 of 30 (held-out). Extended review: 8 of 13 held-out and 0 of 10 main spans changed.

**P1 aligner (held-out, headline).**

| | precision | recall | errors among unflagged | sample recall |
|---|---|---|---|---|
| held-out, committed rule | 0.318 [0.149, 0.530] | 0.203 [0.076, 0.525] | 6 of 275 | 34 of 40 |
| held-out, extended | 0.330 [0.159, 0.539] | 0.120 [0.040, 0.414] | 11 of 275 | 36 of 47 |
| held-out, GPT judge as reference | 0.330 [0.159, 0.539] | 0.095 [0.031, 0.395] | 14 of 275 | 36 of 50 |
| main (development) | 0.742 [0.489, 0.877] | 0.448 [0.152, 1.000] | 7 of 191 | 37 of 44 |

Trimming weights at the 95th percentile changes nothing. By error
axis, flagged in the sample: held-out numerical 17/19, attribution 8/12, unsupported 9/9; main 32/33, 0/6, 5/5.

**P2 error rate by generator (main, P0, development).** Claude Opus 5.5 0.2% [0.0, 0.7] (4 of 65, all
correct sums), GPT-6.2-sol no error in 66, Gemini 3.5 Flash-Lite 2.9% [0.3, 7.9] (10 of 64), Qwen3 14B 22.3%
[5.4, 51.5] (30 of 71; all six of its unflagged errors are in one summary). H4 not fitted: GPT has no error.

**Held-out by generator, all prompts.** Claude 0.17% [0.01, 0.57] (9 of 204, 7 of them correct sums), Gemini 4.8%
[1.8, 8.9] (31 of 187); extended 8.6% [2.7, 17.9] (38).

**P3 prompts (held-out), error rate and difference to P0.**

| | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| Claude, errors/spans | 3/53 | 2/50 | 0/47 | 4/54 |
| Gemini, errors/spans | 7/45 | 6/45 | 12/48 | 6/49 |
| Gemini, rate | 1.2% | 3.4% | 13.1% | 3.5% |
| Gemini, minus P0 (points) | – | +2.2 [−2.9, 9.9] | +11.9 [0.1, 28.6] | +2.3 [−3.5, 9.2] |

Most groups have fewer than 10 errors: no ranking. No Claude difference is distinguishable from 0.

**H1–H3** (GEE, Holm over three tests; 653 spans, 84 errors for H1–H2).

| | odds ratio | Holm p | extended |
|---|---|---|---|
| H1 억/조 conversion needed | 4.69 [2.34, 9.38] | 0.00004 | 4.02 [2.16, 7.47] |
| H2 figure from a table | 2.15 [0.94, 4.93] | 0.07 | 3.06 [1.19, 7.82], p 0.02 |
| H3 P2 vs P0 | 9.02 [1.67, 48.8] | 0.02 | 9.23 [1.70, 50.2] |

H1 supported. H2 not under the committed rule. H3 goes the **opposite way** to the hypothesis, through Gemini alone.

**Risk model.** Allowed to alert on as many spans as the aligner (2.0%), the logistic regression recalls exactly what the flag
does (0.379); boosting is worse (−0.08 [−0.22, −0.02]). At 5% and 10% of spans neither beats the aligner. Ranking scale
conversions next gains +0.08 [0.00, 0.13] at 10%. With the generator as an input the model gains +0.34 [0.02, 0.51] at 10%: it
learns which model wrote the text, not which number is wrong. No model is shipped.

**Review policies, held-out, per 100 summaries (extended reference).**

| | alerts | errors caught | errors left |
|---|---|---|---|
| no check | 0 | 0 | 92 [29, 181] |
| aligner | 33 | 11 | 81 [19, 173] |
| Claude judge | 45 | 45 | 47 [0, 130] |
| GPT judge | 116 | 92 | 0 (not a fair recall, see limits) |

The GPT judge cost $0.0066 per summary (371 calls), measured with only the sampled spans in the prompt.
