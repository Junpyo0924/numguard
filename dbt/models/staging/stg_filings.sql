-- One row per filing that has an English summary (the study population).
with f as (select * from {{ source('raw', 'filings') }})
select
    rcept_no,
    cast(rcept_dt as date)                                   as rcept_dt,
    date_trunc('quarter', cast(rcept_dt as date))            as rcept_quarter,
    date_trunc('week', cast(rcept_dt as date))               as rcept_week,
    report_nm,
    coalesce(category, 'unknown')                            as category,
    trim(both '''' from corp_code)                           as corp_code,
    trim(both '''' from corp_name_ko)                        as corp_name_ko,
    trim(both '''' from corp_name_en)                        as corp_name_en,
    top100_rank,
    meta_source,
    amendment_of,
    amendment_of is not null or report_nm like '%정정%'     as is_amendment,
    -- amendment group: an amended filing stays with its original in every split
    coalesce(amendment_of, rcept_no)                         as amendment_group
from f
