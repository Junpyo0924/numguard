-- English numeric spans + alignment result for every generation run.
select
    rcept_no || ':' || run_id || ':' || span_id                   as en_span_key,
    case when best_candidate_id is not null
         then rcept_no || ':' || best_candidate_id end           as ko_span_key,
    *,
    try_cast(value as double)                                     as value_num,
    try_cast(scale as double)                                     as scale_num,
    status not in ('exact', 'within_rounding')                    as aligner_flag
from {{ source('engine', 'spans_en') }}
