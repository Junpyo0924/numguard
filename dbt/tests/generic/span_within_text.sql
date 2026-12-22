{% test span_within_text(model, text_model) %}
-- Every span must lie inside its filing text and its surface must equal that substring.
select s.*
from {{ model }} s
join {{ text_model }} t using (rcept_no)
where s."end" > t.text_len
   or s.start < 0
   or substr(t.text_ko, s.start + 1, length(s.surface)) <> s.surface
{% endtest %}
