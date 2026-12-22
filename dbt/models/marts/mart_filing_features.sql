-- One row per (filing, generation run): span-level aligner output rolled up to the filing.
with s as (select * from {{ ref('mart_span_features') }})
select
    rcept_no || ':' || run_id                                     as generation_key,
    rcept_no,
    run_id,
    any_value(generator)                                          as generator,
    any_value(prompt_version)                                     as prompt_version,
    any_value(rcept_dt)                                           as rcept_dt,
    any_value(category)                                           as category,
    any_value(corp_code)                                          as corp_code,
    any_value(amendment_group)                                    as amendment_group,
    any_value(is_amendment)                                       as is_amendment,
    any_value(text_len)                                           as text_len,
    any_value(numeric_density)                                    as numeric_density,
    any_value(table_share)                                        as table_share,
    any_value(n_distinct_unit_headers)                            as n_distinct_unit_headers,
    count(*)                                                      as n_en_spans,
    sum(case when aligner_flag then 1 else 0 end)                 as n_flagged,
    avg(case when aligner_flag then 1.0 else 0.0 end)             as share_flagged,
    sum(case when status = 'scale_mismatch' then 1 else 0 end)    as n_scale_mismatch,
    sum(case when status = 'sign_mismatch' then 1 else 0 end)     as n_sign_mismatch,
    sum(case when status = 'type_mismatch' then 1 else 0 end)     as n_type_mismatch,
    sum(case when status = 'unsupported' then 1 else 0 end)       as n_unsupported,
    sum(case when scale_conversion_required then 1 else 0 end)    as n_scale_conversions,
    max(alignment_cost)                                           as max_alignment_cost,
    max(case when aligner_flag then 1 else 0 end) = 1             as any_flag
from s
group by rcept_no, run_id
