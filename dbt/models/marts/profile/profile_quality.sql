-- One row per data-quality check: how many filings it affects. Decisions are recorded in docs/data_card.md.
with p as (select * from {{ ref('profile_filings') }}),
dup as (select text_hash, count(*) as n from p group by 1 having count(*) > 1)
select 'total_filings' as check_name, count(*) as n_affected from p
union all select 'near_empty_text_lt_300_chars', count(*) from p where text_len < 300
union all select 'no_numbers_in_source', count(*) from p where coalesce(n_ko_spans, 0) = 0
union all select 'amended_filing', count(*) from p where is_amendment
union all select 'duplicate_source_text', coalesce(sum(n), 0) from dup
union all select 'extreme_length_gt_40000_chars', count(*) from p where text_len > 40000
union all select 'summary_marked_partial', count(*) from p where summary_partial
union all select 'missing_company_metadata', count(*) from p where corp_code is null
union all select 'source_text_from_weekly_feed', count(*) from p where text_source = 'weekly'
