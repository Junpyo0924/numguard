# NumGuard

Finds wrong numbers in LLM-written English summaries of Korean regulatory filings, and measures how well
that works on filings set aside for the test.

A summary that turns ₩690 billion (6,900억원) into "₩6,900 billion" reads perfectly well. Korean counts in
units of 10⁴ (만, 억, 조), English in 10³, so this kind of slip is easy to make and hard to spot. NumGuard
parses every number on both sides, matches each English figure to its source, and flags the ones that do not
fit. The data come from Seoul Tape, a service I run that publishes English summaries of DART filings.

## Main result

**Matching numbers catches 94% of planted errors but only about 20% of the real ones.**

![Share of errors the aligner flags: planted 94%, real errors in development filings 45%, held-out filings 20%, held-out after extended review 12%](docs/figures/aligner_recall.svg)

The planted errors were wrong digits, units, signs and dates. Real summaries also fail in another way: the number is in
the filing, but it belongs to something else. One summary gave Woori Bank's quarterly results as those of its parent,
Woori Financial Group, with every figure copied correctly. A check that asks "is this number in the source?" says yes.

| In the labeled sample, errors flagged by the aligner | Held-out | Development |
|---|---|---|
| The figure itself is wrong | 17 of 19 | 32 of 33 |
| Right figure, wrong company, item or period | 8 of 12 | 0 of 6 |
| Not stated in the filing | 9 of 9 | 5 of 5 |

These are raw counts. The sample holds many more flagged figures than the summaries do, so the counts look better than
the weighted 20% (95% interval 8–53%). The interval is wide because few errors turned up among unflagged figures.

## Other findings

- **The model matters most.** On held-out filings 0.2% of Claude Opus 5.5's figures were wrong or unsupported
  (interval 0.0–0.6%), against 4.8% for Gemini 3.5 Flash-Lite (1.8–8.9%). Seven of Claude's nine cases were sums
  it had worked out itself, correctly, which the filing does not state.
- **Unit conversion is where figures break.** Figures that needed a 억/조 to billion/trillion conversion were wrong
  8.8% of the time, others 1.4% (odds ratio 4.7, interval 2.3–9.4).
- **A stricter prompt backfired.** In one prompt the model picks a source figure by its id and code fills in the
  number. It was meant to remove errors. Gemini chose wrong ids, and its error rate rose from 1.2% to 13.1%
  (difference 0.1 to 28.6 points). Claude made no error with it, but stated fewer figures at 1.8 times the cost.
- **A trained risk model added nothing** measurable over the aligner's own flag, so the tool does not use one.
- **Models from one family share blind spots.** The Claude judge and the Claude model behind the reference labels both
  missed the Woori error. The GPT judge caught it.

So the aligner is a free first filter for wrong digits and units. Finding figures attached to the wrong
company or period takes a reader, human or LLM, preferably an LLM from another family than the writer.

## Try it

```bash
uv sync --python 3.12 --all-extras
uv run numguard check --source examples/wind_filing_ko.txt --summary examples/wind_summary_en.txt
```

```
REVIEW  (1 of 8 numbers flagged)
  scale_mismatch   '₩26.9tn'                source: '2조 6,900억원'
Checks figures against the source, not whose, which item or which period they belong to.
```

The example is an invented wind-farm contract with one planted error.

## How it works

1. **Parse** numbers in Korean and English into canonical values: units, currency, sign, dates, percent vs
   percentage points, table headers.
2. **Align** each English figure to a source figure with Hungarian matching on value, type and context.
3. **Judge** each figure: exact, within rounding, wrong scale, wrong sign, wrong type, or unsupported.

## Data and evaluation

689 filings from 165 KOSPI companies, Sep–Dec 2026. Four models summarised 324 of them; two models with four
prompts each summarised the 163 held-out ones. 657 figures were labeled: 391 held-out, 266 development.

- The 163 filings were set aside before the later engine work. Two accidental looks at them are
  [disclosed](docs/decisions.md). The engine was frozen and hashed before labeling (`make verify-freeze`).
- The [analysis plan](docs/analysis_plan.md) was committed before the labels, with every change listed at the end.
- Labels come from a probability sample in which every number can be drawn. The first version of that
  sample had a coverage gap; it was found and redrawn before any of its labels existed.
- My own labels were rejected: two passes contradicted each other and missed tenfold unit errors. In the reference
  labels used instead, an LLM must quote the filing and its unit header, and separate code checks
  every quote and calculation. They are **not human labels**.
- The labeling rule fixed in advance missed the Woori error in all but one span. The headline keeps that rule; the last row of
  the figure shows the result after every disagreement between the models was reviewed (12%).

## Limits

- The reference labels were made by a Claude model and reviewed with Claude Code, with no second person. Claude also
  wrote some of the summaries. All eight labels changed in the extended review were on Gemini summaries.
- 40 errors in the held-out sample, from few filings: the intervals are wide, and prompts and models should not be ranked finely.
- The GPT judge found every error in the reference, but it also helped decide what was reviewed, so that is not
  a fair measure of its recall.
- KOSPI companies only, one season.

## Layout

`src/numguard` engine, sampling, statistics · `scripts` pipeline steps · `labeling` guidelines, samples and review
logs with a reason per decision · `docs/decisions.md` why things changed · `RESULTS.md` dated results ·
`docs/data_card.md` data

This repository is a snapshot. The development history with its commit dates, my rejected labels and working notes are
kept private; commit ids in the documents refer to that history.

Every number above comes from `artifacts/results` (`ref_eval_batch2_*.json`, `error_analysis.json`,
`mutation_test.json`, `prompt_profile.json`, `data_profile.json`). Filing texts and full summaries are not in the repository, so
the evaluation scripts need local data. `make test` runs without it.
