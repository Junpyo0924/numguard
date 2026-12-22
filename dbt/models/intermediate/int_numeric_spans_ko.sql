-- Korean numeric spans produced by numguard.parse.ko (exported by scripts/build_spans.py).
select
    rcept_no || ':' || span_id                    as ko_span_key,
    *,
    try_cast(value as double)                     as value_num,
    try_cast(scale as double)                     as scale_num
from {{ source('engine', 'spans_ko') }}
