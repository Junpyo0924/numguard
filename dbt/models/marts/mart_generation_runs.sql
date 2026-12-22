-- One row per generation run (generator × prompt × sample): coverage and aligner flag rates.
with ff as (select * from {{ ref('mart_filing_features') }}),
g as (select * from {{ ref('int_generation_runs') }})
select
    ff.run_id,
    any_value(g.generator)                         as generator,
    any_value(g.model_id)                          as model_id,
    any_value(g.prompt_version)                    as prompt_version,
    count(distinct ff.rcept_no)                    as n_filings,
    sum(ff.n_en_spans)                             as n_en_spans,
    sum(ff.n_flagged)                              as n_flagged_spans,
    sum(ff.n_flagged) * 1.0 / nullif(sum(ff.n_en_spans), 0) as span_flag_rate,
    avg(case when ff.any_flag then 1.0 else 0.0 end)        as filing_flag_rate,
    avg(ff.n_en_spans)                             as mean_figures_stated
from ff
left join g on g.rcept_no = ff.rcept_no and g.run_id = ff.run_id
group by ff.run_id
