select
    rcept_no,
    generator,
    prompt_version,
    length(headline)                     as headline_len,
    length(summary)                      as summary_len,
    n_full_items,
    partial,
    length(headline) + length(summary) + length(full_json) as output_len
from {{ source('raw', 'summaries') }}
