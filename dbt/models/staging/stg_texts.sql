select
    rcept_no,
    text_ko,
    length(text_ko)  as text_len,
    text_source
from {{ source('raw', 'texts') }}
