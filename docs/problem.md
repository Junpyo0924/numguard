# Problem statement

*Written before the work started. The risk score and the stated guarantee below were goals; neither is part of the
result (see the README and `docs/decisions.md`, 2026-12-22).*

## The business problem

LLMs now draft English summaries of Korean regulatory filings (DART) for foreign investors,
compliance teams and newsrooms. The most damaging failure is not bad grammar; it is a
**wrong number that reads fluently**: ₩1.2tn written as ₩12tn, 8.54% as 8.45%, a loss reported
as a profit, or a 억 (10^8) figure converted at the wrong scale. One such error in a published
disclosure summary can move a reader's decision and damages trust in every other number.

Reviewing every output by hand does not scale. Reviewing none is unacceptable in finance.
NumGuard is the layer in between: it checks every number deterministically, scores how likely
each output is to contain a numeric error, and sends **only the risky outputs** to a human,
with a stated guarantee on how many errors can slip through.

## Users

| User | Needs |
|---|---|
| **Publisher / editor** | Publish most summaries automatically; know which ones need a look and why. |
| **Compliance reviewer** | A queue ordered by risk, the suspicious number highlighted next to its source, and an auditable miss-rate guarantee. |
| **Engineering owner** | A library + CLI that runs in the pipeline, versioned models, no API calls at inference time for the checker itself. |

## Costs

- **Missed error (false negative):** a wrong figure is published. Cost includes correction,
  reputational damage and potential regulatory exposure. Modelled as `c_miss`.
- **Unnecessary review (false positive):** a reviewer spends time on a correct summary.
  Modelled as `c_review` = reviewer minutes per filing × hourly cost.
  Default assumption: **3 minutes per filing** (an assumption, swept in the cost analysis).
- The ratio `c_miss / c_review` is unknown and business-specific, so results are reported
  across a range of 5 to 500 rather than at one guessed value.

## Success metric

**Errors caught per reviewer-hour, at a guaranteed miss rate.**
For a chosen tolerance α (e.g. "at most 2% of erroneous numbers are published unreviewed"),
the router must (1) hold the empirical miss rate at or below α on held-out data and (2) use as
few reviewer-hours as possible. Secondary: PR-AUC and calibration of the risk score.

## Scope

- Unit of analysis: each numeric span in the English output, aggregated to the filing.
- Task: cross-lingual **summarization** (KO filing → EN summary). Omitting a number is normal;
  stating a number that is wrong or unsupported by the source is the error.
- Error types: value, scale (만/억/조), currency/unit, sign/direction, date/period, unsupported.

## Non-goals

- Not a translator, and not a judge of prose quality beyond a readability guard.
- Not investment advice; it says nothing about whether a figure is good or bad news.
- Does not verify facts against the world, only against the source filing.
- Does not detect a correct number attached to the wrong entity unless the context differs
  enough to change alignment (a known blind spot, measured in Phase 9).
