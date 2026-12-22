-- Data profiling for docs/data_card.md (counts only, no text).
with f as (select * from {{ ref('stg_filings') }}),
t as (select * from {{ ref('stg_texts') }}),
ts as (select * from {{ source('engine', 'text_stats') }}),
s as (select * from {{ ref('stg_summaries') }})
select
    f.rcept_no, f.rcept_dt, strftime(f.rcept_dt, '%Y-%m') as rcept_month, f.rcept_quarter, f.category,
    f.corp_code, f.corp_name_en, f.is_amendment, f.meta_source, t.text_len, t.text_source,
    ts.n_ko_spans, ts.numeric_density, ts.table_share, s.partial as summary_partial, s.output_len,
    md5(t.text_ko) as text_hash
from f
left join t using (rcept_no)
left join ts using (rcept_no)
left join s using (rcept_no)
