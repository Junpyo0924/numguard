{% test unit_roundtrip(model, value_col='value_num', scale_col='scale_num', decimals_col='decimals') %}
-- Dividing the canonical base-unit value by its scale must give back the written number at its
-- displayed precision (e.g. 1,225,635,000,000 / 1e6 = 1,225,635 with 0 decimals).
select *
from {{ model }}
where {{ value_col }} is not null and {{ scale_col }} is not null and {{ scale_col }} <> 0
  and abs(round(abs({{ value_col }}) / {{ scale_col }} * pow(10, {{ decimals_col }}))
          - abs({{ value_col }}) / {{ scale_col }} * pow(10, {{ decimals_col }}))
      > 1e-6 * greatest(1, abs({{ value_col }}) / {{ scale_col }} * pow(10, {{ decimals_col }}))
{% endtest %}
