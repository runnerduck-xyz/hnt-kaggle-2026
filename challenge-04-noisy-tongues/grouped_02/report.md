# grouped_02 held-out diagnostics

Pooled language confusion matrices use true languages in rows and predictions in columns. Big three refers to Arabic, English and French.

## DSP

Weighted score 0.5319 ± 0.0435 across folds. Pooled score 0.5454.

Big three F1 0.8779, Spanish 0.2667, Zulu 0.0000.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1332 | 73 | 3 | 45 | 1 |
| en | 61 | 962 | 0 | 41 | 0 |
| es | 5 | 2 | 2 | 0 | 0 |
| fr | 52 | 58 | 1 | 470 | 0 |
| zu | 5 | 0 | 0 | 0 | 0 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1455 | 1332 | 0.9158 |
| en | 1064 | 1095 | 962 | 0.8912 |
| es | 9 | 6 | 2 | 0.2667 |
| fr | 581 | 556 | 470 | 0.8267 |
| zu | 5 | 1 | 0 | 0.0 |
| autos_vehicles | 12 | 9 | 7 | 0.6667 |
| comedy | 6 | 2 | 1 | 0.25 |
| education | 1651 | 1680 | 1542 | 0.9258 |
| entertainment | 181 | 183 | 97 | 0.533 |
| film_animation | 28 | 17 | 16 | 0.7111 |
| howto_style | 14 | 14 | 4 | 0.2857 |
| news_politics | 113 | 84 | 47 | 0.4772 |
| nonprofits_activism | 56 | 70 | 17 | 0.2698 |
| people_blogs | 363 | 363 | 253 | 0.697 |
| science_technology | 652 | 663 | 559 | 0.8502 |
| sports | 33 | 24 | 10 | 0.3509 |
| travel_events | 4 | 4 | 1 | 0.25 |

## boau

Weighted score 0.2455 ± 0.0422 across folds. Pooled score 0.2341.

Big three F1 0.6346, Spanish 0.0000, Zulu 0.0000.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1250 | 172 | 0 | 32 | 0 |
| en | 293 | 737 | 0 | 34 | 0 |
| es | 8 | 0 | 0 | 1 | 0 |
| fr | 219 | 177 | 0 | 185 | 0 |
| zu | 2 | 3 | 0 | 0 | 0 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1772 | 1250 | 0.775 |
| en | 1064 | 1089 | 737 | 0.6846 |
| es | 9 | 0 | 0 | 0.0 |
| fr | 581 | 252 | 185 | 0.4442 |
| zu | 5 | 0 | 0 | 0.0 |
| autos_vehicles | 12 | 0 | 0 | 0.0 |
| comedy | 6 | 0 | 0 | 0.0 |
| education | 1651 | 2355 | 1547 | 0.7723 |
| entertainment | 181 | 27 | 9 | 0.0865 |
| film_animation | 28 | 0 | 0 | 0.0 |
| howto_style | 14 | 0 | 0 | 0.0 |
| news_politics | 113 | 15 | 7 | 0.1094 |
| nonprofits_activism | 56 | 0 | 0 | 0.0 |
| people_blogs | 363 | 311 | 96 | 0.2849 |
| science_technology | 652 | 405 | 202 | 0.3822 |
| sports | 33 | 0 | 0 | 0.0 |
| travel_events | 4 | 0 | 0 | 0.0 |

## conditioned

Weighted score 0.4398 ± 0.0482 across folds. Pooled score 0.4327.

Big three F1 0.8916, Spanish 0.3333, Zulu 0.6667.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1363 | 71 | 0 | 19 | 1 |
| en | 68 | 980 | 0 | 16 | 0 |
| es | 4 | 3 | 2 | 0 | 0 |
| fr | 52 | 70 | 1 | 458 | 0 |
| zu | 0 | 2 | 0 | 0 | 3 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1487 | 1363 | 0.9269 |
| en | 1064 | 1126 | 980 | 0.895 |
| es | 9 | 3 | 2 | 0.3333 |
| fr | 581 | 493 | 458 | 0.8529 |
| zu | 5 | 4 | 3 | 0.6667 |
| autos_vehicles | 12 | 0 | 0 | 0.0 |
| comedy | 6 | 0 | 0 | 0.0 |
| education | 1651 | 1786 | 1538 | 0.895 |
| entertainment | 181 | 138 | 62 | 0.3887 |
| film_animation | 28 | 0 | 0 | 0.0 |
| howto_style | 14 | 0 | 0 | 0.0 |
| news_politics | 113 | 93 | 21 | 0.2039 |
| nonprofits_activism | 56 | 0 | 0 | 0.0 |
| people_blogs | 363 | 423 | 205 | 0.5216 |
| science_technology | 652 | 673 | 507 | 0.7653 |
| sports | 33 | 0 | 0 | 0.0 |
| travel_events | 4 | 0 | 0 | 0.0 |

## fusion

Weighted score 0.4877 ± 0.0493 across folds. Pooled score 0.4815.

Big three F1 0.8880, Spanish 0.3636, Zulu 0.3333.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1354 | 67 | 0 | 33 | 0 |
| en | 69 | 958 | 0 | 37 | 0 |
| es | 7 | 0 | 2 | 0 | 0 |
| fr | 53 | 49 | 0 | 479 | 0 |
| zu | 0 | 3 | 0 | 1 | 1 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1483 | 1354 | 0.922 |
| en | 1064 | 1077 | 958 | 0.8949 |
| es | 9 | 2 | 2 | 0.3636 |
| fr | 581 | 550 | 479 | 0.847 |
| zu | 5 | 1 | 1 | 0.3333 |
| autos_vehicles | 12 | 2 | 2 | 0.2857 |
| comedy | 6 | 0 | 0 | 0.0 |
| education | 1651 | 1726 | 1564 | 0.9263 |
| entertainment | 181 | 167 | 83 | 0.477 |
| film_animation | 28 | 13 | 9 | 0.439 |
| howto_style | 14 | 6 | 0 | 0.0 |
| news_politics | 113 | 116 | 39 | 0.3406 |
| nonprofits_activism | 56 | 29 | 4 | 0.0941 |
| people_blogs | 363 | 362 | 236 | 0.651 |
| science_technology | 652 | 665 | 552 | 0.8383 |
| sports | 33 | 27 | 6 | 0.2 |
| travel_events | 4 | 0 | 0 | 0.0 |

## fusion_click

Weighted score 0.4835 ± 0.0453 across folds. Pooled score 0.4775.

Big three F1 0.8898, Spanish 0.3636, Zulu 0.3333.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1355 | 68 | 0 | 31 | 0 |
| en | 69 | 959 | 0 | 36 | 0 |
| es | 7 | 0 | 2 | 0 | 0 |
| fr | 52 | 48 | 0 | 481 | 0 |
| zu | 0 | 3 | 0 | 1 | 1 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1483 | 1355 | 0.9227 |
| en | 1064 | 1078 | 959 | 0.8954 |
| es | 9 | 2 | 2 | 0.3636 |
| fr | 581 | 549 | 481 | 0.8513 |
| zu | 5 | 1 | 1 | 0.3333 |
| autos_vehicles | 12 | 2 | 2 | 0.2857 |
| comedy | 6 | 0 | 0 | 0.0 |
| education | 1651 | 1725 | 1561 | 0.9248 |
| entertainment | 181 | 163 | 82 | 0.4767 |
| film_animation | 28 | 13 | 8 | 0.3902 |
| howto_style | 14 | 4 | 0 | 0.0 |
| news_politics | 113 | 118 | 39 | 0.3377 |
| nonprofits_activism | 56 | 32 | 4 | 0.0909 |
| people_blogs | 363 | 366 | 238 | 0.6529 |
| science_technology | 652 | 664 | 550 | 0.8359 |
| sports | 33 | 26 | 5 | 0.1695 |
| travel_events | 4 | 0 | 0 | 0.0 |

## ivector

Weighted score 0.2353 ± 0.0149 across folds. Pooled score 0.2364.

Big three F1 0.6036, Spanish 0.0165, Zulu 0.0000.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 923 | 206 | 63 | 235 | 27 |
| en | 150 | 638 | 34 | 232 | 10 |
| es | 7 | 0 | 1 | 1 | 0 |
| fr | 110 | 114 | 14 | 334 | 9 |
| zu | 1 | 3 | 0 | 1 | 0 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1191 | 923 | 0.6979 |
| en | 1064 | 961 | 638 | 0.6301 |
| es | 9 | 112 | 1 | 0.0165 |
| fr | 581 | 803 | 334 | 0.4827 |
| zu | 5 | 46 | 0 | 0.0 |
| autos_vehicles | 12 | 192 | 5 | 0.049 |
| comedy | 6 | 114 | 0 | 0.0 |
| education | 1651 | 991 | 821 | 0.6215 |
| entertainment | 181 | 248 | 38 | 0.1772 |
| film_animation | 28 | 177 | 5 | 0.0488 |
| howto_style | 14 | 147 | 2 | 0.0248 |
| news_politics | 113 | 151 | 10 | 0.0758 |
| nonprofits_activism | 56 | 174 | 8 | 0.0696 |
| people_blogs | 363 | 231 | 49 | 0.165 |
| science_technology | 652 | 445 | 226 | 0.412 |
| sports | 33 | 199 | 9 | 0.0776 |
| travel_events | 4 | 44 | 2 | 0.0833 |

## net

Weighted score 0.4250 ± 0.0516 across folds. Pooled score 0.4194.

Big three F1 0.8916, Spanish 0.3333, Zulu 0.6667.

| truth | ar | en | es | fr | zu |
|---|---|---|---|---|---|
| ar | 1363 | 71 | 0 | 19 | 1 |
| en | 68 | 980 | 0 | 16 | 0 |
| es | 4 | 3 | 2 | 0 | 0 |
| fr | 52 | 70 | 1 | 458 | 0 |
| zu | 0 | 2 | 0 | 0 | 3 |

| label | support | predicted | correct | f1 |
|---|---|---|---|---|
| ar | 1454 | 1487 | 1363 | 0.9269 |
| en | 1064 | 1126 | 980 | 0.895 |
| es | 9 | 3 | 2 | 0.3333 |
| fr | 581 | 493 | 458 | 0.8529 |
| zu | 5 | 4 | 3 | 0.6667 |
| autos_vehicles | 12 | 0 | 0 | 0.0 |
| comedy | 6 | 0 | 0 | 0.0 |
| education | 1651 | 2239 | 1613 | 0.8293 |
| entertainment | 181 | 69 | 41 | 0.328 |
| film_animation | 28 | 0 | 0 | 0.0 |
| howto_style | 14 | 0 | 0 | 0.0 |
| news_politics | 113 | 26 | 13 | 0.1871 |
| nonprofits_activism | 56 | 0 | 0 | 0.0 |
| people_blogs | 363 | 257 | 130 | 0.4194 |
| science_technology | 652 | 522 | 437 | 0.7445 |
| sports | 33 | 0 | 0 | 0.0 |
| travel_events | 4 | 0 | 0 | 0.0 |
