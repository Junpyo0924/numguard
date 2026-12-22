-- One row per English numeric span per generation run: aligner output + context needed by
-- inference-time features. Labels are NOT joined here (they live in the training sets only).
with en as (select * from {{ ref('int_numeric_spans_en') }}),
ko as (select * from {{ ref('int_numeric_spans_ko') }}),
f  as (select * from {{ ref('stg_filings') }}),
ts as (select * from {{ source('engine', 'text_stats') }}),
g  as (select * from {{ ref('int_generation_runs') }})
select
    en.en_span_key,
    en.rcept_no,
    en.run_id,
    g.generator,
    g.model_id,
    g.prompt_version,
    g.sample_idx,
    f.rcept_dt,
    f.rcept_quarter,
    f.category,
    f.corp_code,
    f.is_amendment,
    f.amendment_group,
    en.span_id,
    en.segment_kind,
    en.position,
    en.qtype,
    en.currency,
    en.value_num,
    ln(1 + abs(coalesce(en.value_num, 0)))                as log_magnitude,
    en.decimals                                           as displayed_decimals,
    en.scale_word,
    en.sign < 0                                           as en_explicit_negative,
    en.neg_cue                                            as en_neg_cue,
    en.year_inferred,
    en.is_range_part,
    -- aligner (deterministic, available at inference time)
    en.status,
    en.aligner_flag,
    en.residual,
    en.alignment_cost,
    en.n_candidates,
    en.scale_conversion_required,
    en.scale_k,
    en.context_sim,
    en.ko_unit_source,
    en.ko_in_table,
    ko.qtype                                              as ko_qtype,
    ko.scale_words                                        as ko_scale_words,
    ko.n_interps                                          as ko_n_interps,
    ko.is_dash                                            as ko_is_dash,
    -- filing context
    ts.text_len,
    ts.n_ko_spans,
    ts.numeric_density,
    ts.table_share,
    ts.n_distinct_unit_headers,
    en.engine_version
from en
left join ko on ko.ko_span_key = en.ko_span_key
left join f  on f.rcept_no = en.rcept_no
left join ts on ts.rcept_no = en.rcept_no
left join g  on g.rcept_no = en.rcept_no and g.run_id = en.run_id
