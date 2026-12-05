# Answer-label distributions of selected sets

**DEV / PILOT ONLY - NOT RESULTS**

TVD = total variation distance of the answer distribution (0 identical, 1 disjoint). Baseline: matched_random of the same group and seed.

## compare_shape

| set | n | d=1 | ans no | ans yes | TVD base | TVD pool | TVD eval |
|---|---|---|---|---|---|---|---|
| pool_r90 (reference) | 1000 | 0 | 483 | 517 | | | |
| pool_r95 (reference) | 1000 | 0 | 505 | 495 | | | |
| eval (reference) | 500 | 0 | 247 | 253 | | | |
| stage6-r90 s0 shortcut_aware | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s0 matched_random | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s0 difficulty | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s0 diversity | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s1 shortcut_aware | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s1 matched_random | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s1 difficulty | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s1 diversity | 80 | 0 | 35 | 45 | 0.0 | 0.0455 | 0.0565 |
| stage6-r90 s2 shortcut_aware | 80 | 0 | 37 | 43 | 0.0 | 0.0205 | 0.0315 |
| stage6-r90 s2 matched_random | 80 | 0 | 37 | 43 | 0.0 | 0.0205 | 0.0315 |
| stage6-r90 s2 difficulty | 80 | 0 | 37 | 43 | 0.0 | 0.0205 | 0.0315 |
| stage6-r90 s2 diversity | 80 | 0 | 37 | 43 | 0.0 | 0.0205 | 0.0315 |
| stage6-r95 s0 shortcut_aware | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6-r95 s0 matched_random | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6-r95 s0 difficulty | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6-r95 s0 diversity | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6-r95 s1 shortcut_aware | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6-r95 s1 matched_random | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6-r95 s1 difficulty | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6-r95 s1 diversity | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6-r95 s2 shortcut_aware | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6-r95 s2 matched_random | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6-r95 s2 difficulty | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6-r95 s2 diversity | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6b s0 matched_random | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6b s0 sa_d030 | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6b s0 sa_d050 | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6b s0 shortcut_aware | 80 | 0 | 43 | 37 | 0.0 | 0.0325 | 0.0435 |
| stage6b s1 matched_random | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s1 sa_d030 | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s1 sa_d050 | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s1 shortcut_aware | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s2 matched_random | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6b s2 sa_d030 | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6b s2 sa_d050 | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6b s2 shortcut_aware | 80 | 0 | 36 | 44 | 0.0 | 0.055 | 0.044 |
| stage6b s3 matched_random | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s3 sa_d030 | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s3 sa_d050 | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s3 shortcut_aware | 80 | 0 | 46 | 34 | 0.0 | 0.07 | 0.081 |
| stage6b s4 matched_random | 80 | 0 | 45 | 35 | 0.0 | 0.0575 | 0.0685 |
| stage6b s4 sa_d030 | 80 | 0 | 45 | 35 | 0.0 | 0.0575 | 0.0685 |
| stage6b s4 sa_d050 | 80 | 0 | 45 | 35 | 0.0 | 0.0575 | 0.0685 |
| stage6b s4 shortcut_aware | 80 | 0 | 45 | 35 | 0.0 | 0.0575 | 0.0685 |

## count_cs

| set | n | d=1 | ans 0 | ans 1 | ans 2 | ans 3 | ans 4 | ans 5 | TVD base | TVD pool | TVD eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pool_r90 (reference) | 9600 | 960 | 4733 | 1532 | 510 | 1151 | 906 | 768 | | | |
| pool_r95 (reference) | 9600 | 480 | 4728 | 1486 | 475 | 1164 | 959 | 788 | | | |
| eval (reference) | 500 | 303 | 156 | 150 | 45 | 64 | 46 | 39 | | | |
| stage6-r90 s0 shortcut_aware | 160 | 160 | 59 | 53 | 16 | 10 | 12 | 10 | 0.0 | 0.2185 | 0.098 |
| stage6-r90 s0 matched_random | 160 | 24 | 59 | 53 | 16 | 10 | 12 | 10 | 0.0 | 0.2185 | 0.098 |
| stage6-r90 s0 difficulty | 160 | 42 | 59 | 53 | 16 | 10 | 12 | 10 | 0.0 | 0.2185 | 0.098 |
| stage6-r90 s0 diversity | 160 | 77 | 59 | 53 | 16 | 10 | 12 | 10 | 0.0 | 0.2185 | 0.098 |
| stage6-r90 s1 shortcut_aware | 160 | 160 | 69 | 42 | 16 | 13 | 7 | 13 | 0.0 | 0.151 | 0.1325 |
| stage6-r90 s1 matched_random | 160 | 32 | 69 | 42 | 16 | 13 | 7 | 13 | 0.0 | 0.151 | 0.1325 |
| stage6-r90 s1 difficulty | 160 | 44 | 69 | 42 | 16 | 13 | 7 | 13 | 0.0 | 0.151 | 0.1325 |
| stage6-r90 s1 diversity | 160 | 72 | 69 | 42 | 16 | 13 | 7 | 13 | 0.0 | 0.151 | 0.1325 |
| stage6-r90 s2 shortcut_aware | 160 | 160 | 56 | 59 | 18 | 9 | 7 | 11 | 0.0 | 0.2685 | 0.1293 |
| stage6-r90 s2 matched_random | 160 | 29 | 56 | 59 | 18 | 9 | 7 | 11 | 0.0 | 0.2685 | 0.1293 |
| stage6-r90 s2 difficulty | 160 | 45 | 56 | 59 | 18 | 9 | 7 | 11 | 0.0 | 0.2685 | 0.1293 |
| stage6-r90 s2 diversity | 160 | 79 | 56 | 59 | 18 | 9 | 7 | 11 | 0.0 | 0.2685 | 0.1293 |
| stage6-r95 s0 shortcut_aware | 160 | 160 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6-r95 s0 matched_random | 160 | 16 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6-r95 s0 difficulty | 160 | 26 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6-r95 s0 diversity | 160 | 50 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6-r95 s1 shortcut_aware | 160 | 160 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6-r95 s1 matched_random | 160 | 17 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6-r95 s1 difficulty | 160 | 18 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6-r95 s1 diversity | 160 | 50 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6-r95 s2 shortcut_aware | 160 | 160 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6-r95 s2 matched_random | 160 | 10 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6-r95 s2 difficulty | 160 | 21 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6-r95 s2 diversity | 160 | 55 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6b s0 matched_random | 160 | 16 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6b s0 sa_d030 | 160 | 48 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6b s0 sa_d050 | 160 | 80 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6b s0 shortcut_aware | 160 | 160 | 65 | 54 | 9 | 11 | 13 | 8 | 0.0 | 0.1895 | 0.1318 |
| stage6b s1 matched_random | 160 | 17 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6b s1 sa_d030 | 160 | 48 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6b s1 sa_d050 | 160 | 80 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6b s1 shortcut_aware | 160 | 160 | 60 | 60 | 12 | 10 | 9 | 9 | 0.0 | 0.2457 | 0.138 |
| stage6b s2 matched_random | 160 | 10 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6b s2 sa_d030 | 160 | 48 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6b s2 sa_d050 | 160 | 80 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6b s2 shortcut_aware | 160 | 160 | 62 | 47 | 14 | 11 | 11 | 15 | 0.0 | 0.1886 | 0.0912 |
| stage6b s3 matched_random | 160 | 11 | 59 | 58 | 13 | 14 | 9 | 7 | 0.0 | 0.2395 | 0.1193 |
| stage6b s3 sa_d030 | 160 | 48 | 59 | 58 | 13 | 14 | 9 | 7 | 0.0 | 0.2395 | 0.1193 |
| stage6b s3 sa_d050 | 160 | 80 | 59 | 58 | 13 | 14 | 9 | 7 | 0.0 | 0.2395 | 0.1193 |
| stage6b s3 shortcut_aware | 160 | 160 | 59 | 58 | 13 | 14 | 9 | 7 | 0.0 | 0.2395 | 0.1193 |
| stage6b s4 matched_random | 160 | 13 | 56 | 62 | 15 | 7 | 8 | 12 | 0.0 | 0.277 | 0.1293 |
| stage6b s4 sa_d030 | 160 | 48 | 56 | 62 | 15 | 7 | 8 | 12 | 0.0 | 0.277 | 0.1293 |
| stage6b s4 sa_d050 | 160 | 80 | 56 | 62 | 15 | 7 | 8 | 12 | 0.0 | 0.277 | 0.1293 |
| stage6b s4 shortcut_aware | 160 | 160 | 56 | 62 | 15 | 7 | 8 | 12 | 0.0 | 0.277 | 0.1293 |

## exists_cs

| set | n | d=1 | ans no | ans yes | TVD base | TVD pool | TVD eval |
|---|---|---|---|---|---|---|---|
| pool_r90 (reference) | 4800 | 480 | 2400 | 2400 | | | |
| pool_r95 (reference) | 4800 | 240 | 2400 | 2400 | | | |
| eval (reference) | 500 | 117 | 251 | 249 | | | |
| stage6-r90 s0 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s0 matched_random | 160 | 21 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s0 difficulty | 160 | 17 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s0 diversity | 160 | 43 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s1 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s1 matched_random | 160 | 16 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s1 difficulty | 160 | 18 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s1 diversity | 160 | 39 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s2 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s2 matched_random | 160 | 11 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s2 difficulty | 160 | 18 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r90 s2 diversity | 160 | 39 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s0 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s0 matched_random | 160 | 4 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s0 difficulty | 160 | 8 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s0 diversity | 160 | 18 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s1 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s1 matched_random | 160 | 10 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s1 difficulty | 160 | 8 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s1 diversity | 160 | 21 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s2 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s2 matched_random | 160 | 8 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s2 difficulty | 160 | 12 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6-r95 s2 diversity | 160 | 18 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s0 matched_random | 160 | 4 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s0 sa_d030 | 160 | 24 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s0 sa_d050 | 160 | 40 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s0 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s1 matched_random | 160 | 10 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s1 sa_d030 | 160 | 24 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s1 sa_d050 | 160 | 40 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s1 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s2 matched_random | 160 | 8 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s2 sa_d030 | 160 | 24 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s2 sa_d050 | 160 | 40 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s2 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s3 matched_random | 160 | 13 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s3 sa_d030 | 160 | 24 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s3 sa_d050 | 160 | 40 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s3 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s4 matched_random | 160 | 6 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s4 sa_d030 | 160 | 24 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s4 sa_d050 | 160 | 40 | 80 | 80 | 0.0 | 0.0 | 0.002 |
| stage6b s4 shortcut_aware | 160 | 80 | 80 | 80 | 0.0 | 0.0 | 0.002 |
