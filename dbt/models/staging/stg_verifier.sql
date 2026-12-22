-- Existing deterministic verifier (kmarket pipeline/verify.py) output per filing.
select
    rcept_no,
    ok             as verify_ok,
    n_bad          as verify_n_bad,
    n_style        as verify_n_style,
    bad_json       as verify_bad_json
from {{ source('raw', 'verifier') }}
