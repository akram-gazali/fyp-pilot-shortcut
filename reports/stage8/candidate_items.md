# Stage 8a: candidate held-out templates (items before any model is run)

**DEV / PILOT ONLY - NOT RESULTS (Stage 8a)**

| template | question example | questions | conflict items | % | by rule | intended answers of conflict items |
|---|---|---|---|---|---|---|
| compare_cc | Are there more purple objects than blue objects? | 970 | 449 | 46.29 | {'cmp_left_ignore_color': 449} | {'yes': 0, 'no': 449} |
| compare_cr | Are there more blue objects than orange circles? | 995 | 162 | 16.28 | {'cmp_right_ignore_color': 146, 'cmp_right_ignore_shape': 23} | {'yes': 162, 'no': 0} |
| compare_cs | Are there more orange circles than squares? | 954 | 211 | 22.12 | {'cmp_left_ignore_color': 184, 'cmp_left_ignore_shape': 41} | {'yes': 0, 'no': 211} |
| compare_cx | Are there more orange circles than red objects? | 986 | 226 | 22.92 | {'cmp_left_ignore_color': 162, 'cmp_left_ignore_shape': 81} | {'yes': 0, 'no': 226} |

compare_cx identical to the Stage 6c evaluation set: True.
