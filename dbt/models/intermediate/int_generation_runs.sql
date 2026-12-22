select
    rcept_no || ':' || run_id   as generation_key,
    rcept_no, run_id, generator, model_id, prompt_version, sample_idx, temperature, output_len, n_full_items
from {{ source('engine', 'generations') }}
