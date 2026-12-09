# Stage 8a: frozen-model headroom on candidate held-out templates

**DEV / PILOT ONLY - NOT RESULTS (Stage 8a frozen-headroom check; PROTOCOL.md version 5 draft)**

Rule (fixed before the run): frozen held-out conflict accuracy <= 85.0% and at least 100 conflict items. Dev eval scenes only. All four candidates are listed.

| template | questions | conflict items | frozen conflict acc % | frozen plain acc % | non-conflict yes % | qualifies |
|---|---|---|---|---|---|---|
| compare_cx | 986 | 226 | 67.7 | 91.68 | 98.16 | **True** |
| compare_cc | 970 | 449 | 94.21 | 96.29 | 97.93 | **False** |
| compare_cs | 954 | 211 | 91.94 | 94.97 | 93.38 | **False** |
| compare_cr | 995 | 162 | 95.06 | 96.28 | 100.0 | **False** |

Qualifying: ['compare_cx'].