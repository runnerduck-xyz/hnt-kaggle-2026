# Grouped 03 validation

Primary pooled weighted F1 **0.5531**. Fold mean 0.5508 ± 0.0408.

The stack combines network language and clip-level category predictions. Bias calibration is a separate diagnostic. The underlying out-of-fold models are shared across calibration fits. This is not a fully nested retraining of the networks. Proxy groups and extremely rare classes limit generalization claims.

| Model | Pooled weighted | Language | Category | Big 3 | es | zu | Fold mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| logmel42_dsp | 0.5882 | 0.6872 | 0.5223 | 0.9130 | 0.3636 | 0.3333 | 0.5623 ± 0.0510 |
| logmel42_clip | 0.5501 | 0.6872 | 0.4586 | 0.9130 | 0.3636 | 0.3333 | 0.5336 ± 0.0572 |
| logmel43_dsp | 0.5902 | 0.6922 | 0.5223 | 0.9213 | 0.3636 | 0.3333 | 0.5643 ± 0.0617 |
| logmel43_clip | 0.5410 | 0.6922 | 0.4402 | 0.9213 | 0.3636 | 0.3333 | 0.5412 ± 0.0367 |
| logmel_dsp | 0.5632 | 0.6246 | 0.5223 | 0.9198 | 0.3636 | 0.0000 | 0.5480 ± 0.0524 |
| logmel_clip | 0.5297 | 0.6246 | 0.4664 | 0.9198 | 0.3636 | 0.0000 | 0.5245 ± 0.0373 |
| pcen42_dsp | 0.5645 | 0.6278 | 0.5223 | 0.9251 | 0.3636 | 0.0000 | 0.5491 ± 0.0540 |
| pcen42_clip | 0.5368 | 0.6278 | 0.4761 | 0.9251 | 0.3636 | 0.0000 | 0.5267 ± 0.0382 |
| pcen43_dsp | 0.5660 | 0.6315 | 0.5223 | 0.9313 | 0.3636 | 0.0000 | 0.5508 ± 0.0533 |
| pcen43_clip | 0.5361 | 0.6315 | 0.4726 | 0.9313 | 0.3636 | 0.0000 | 0.5315 ± 0.0238 |
| pcen_dsp | 0.5654 | 0.6300 | 0.5223 | 0.9287 | 0.3636 | 0.0000 | 0.5500 ± 0.0538 |
| pcen_clip | 0.5347 | 0.6300 | 0.4711 | 0.9287 | 0.3636 | 0.0000 | 0.5335 ± 0.0344 |
| cnn42_dsp | 0.5603 | 0.6172 | 0.5223 | 0.9075 | 0.3636 | 0.0000 | 0.5451 ± 0.0464 |
| cnn43_dsp | 0.5890 | 0.6891 | 0.5223 | 0.9162 | 0.3636 | 0.3333 | 0.5632 ± 0.0617 |
| cnn_dsp | 0.5620 | 0.6215 | 0.5223 | 0.9146 | 0.3636 | 0.0000 | 0.5468 ± 0.0485 |
| equal_clip | 0.5419 | 0.6276 | 0.4848 | 0.9248 | 0.3636 | 0.0000 | 0.5414 ± 0.0352 |
| stack_dsp | 0.5642 | 0.6270 | 0.5223 | 0.9238 | 0.3636 | 0.0000 | 0.5490 ± 0.0505 |
| stack_clip | 0.5417 | 0.6270 | 0.4848 | 0.9238 | 0.3636 | 0.0000 | 0.5411 ± 0.0354 |
| stack | 0.5531 | 0.6270 | 0.5037 | 0.9238 | 0.3636 | 0.0000 | 0.5508 ± 0.0408 |
| stack_bias | 0.6302 | 0.7773 | 0.5321 | 0.9242 | 0.3636 | 0.7500 | 0.6021 ± 0.0793 |
| fusion_A | 0.5308 | 0.6275 | 0.4664 | 0.9246 | 0.3636 | 0.0000 | 0.5256 ± 0.0376 |
| fusion_B | 0.5532 | 0.6275 | 0.5037 | 0.9246 | 0.3636 | 0.0000 | 0.5509 ± 0.0421 |

## stack

True language by predicted language

| True | ar | en | es | fr | zu |
|---|---:|---:|---:|---:|---:|
| ar | 1407 | 37 | 0 | 10 | 0 |
| en | 63 | 993 | 0 | 8 | 0 |
| es | 1 | 5 | 2 | 1 | 0 |
| fr | 55 | 36 | 0 | 490 | 0 |
| zu | 1 | 4 | 0 | 0 | 0 |

| Label | Support | Predictions | F1 |
|---|---:|---:|---:|
| ar | 1454 | 1527 | 0.9440 |
| en | 1064 | 1075 | 0.9285 |
| es | 9 | 2 | 0.3636 |
| fr | 581 | 509 | 0.8991 |
| zu | 5 | 0 | 0.0000 |
| autos_vehicles | 12 | 11 | 0.7826 |
| comedy | 6 | 2 | 0.0000 |
| education | 1651 | 1648 | 0.9421 |
| entertainment | 181 | 252 | 0.5358 |
| film_animation | 28 | 18 | 0.6522 |
| howto_style | 14 | 16 | 0.3333 |
| news_politics | 113 | 72 | 0.4541 |
| nonprofits_activism | 56 | 95 | 0.2649 |
| people_blogs | 363 | 349 | 0.7303 |
| science_technology | 652 | 624 | 0.8668 |
| sports | 33 | 25 | 0.4828 |
| travel_events | 4 | 1 | 0.0000 |

## stack_bias

True language by predicted language

| True | ar | en | es | fr | zu |
|---|---:|---:|---:|---:|---:|
| ar | 1407 | 37 | 0 | 10 | 0 |
| en | 63 | 993 | 0 | 8 | 0 |
| es | 1 | 5 | 2 | 1 | 0 |
| fr | 55 | 36 | 0 | 490 | 0 |
| zu | 0 | 2 | 0 | 0 | 3 |

| Label | Support | Predictions | F1 |
|---|---:|---:|---:|
| ar | 1454 | 1526 | 0.9443 |
| en | 1064 | 1073 | 0.9293 |
| es | 9 | 2 | 0.3636 |
| fr | 581 | 509 | 0.8991 |
| zu | 5 | 3 | 0.7500 |
| autos_vehicles | 12 | 10 | 0.7273 |
| comedy | 6 | 5 | 0.1818 |
| education | 1651 | 1648 | 0.9421 |
| entertainment | 181 | 256 | 0.5355 |
| film_animation | 28 | 18 | 0.6522 |
| howto_style | 14 | 9 | 0.3478 |
| news_politics | 113 | 72 | 0.4649 |
| nonprofits_activism | 56 | 87 | 0.2238 |
| people_blogs | 363 | 351 | 0.7283 |
| science_technology | 652 | 626 | 0.8654 |
| sports | 33 | 27 | 0.4667 |
| travel_events | 4 | 4 | 0.2500 |

## fusion_A

True language by predicted language

| True | ar | en | es | fr | zu |
|---|---:|---:|---:|---:|---:|
| ar | 1399 | 44 | 0 | 11 | 0 |
| en | 56 | 999 | 0 | 9 | 0 |
| es | 3 | 3 | 2 | 1 | 0 |
| fr | 43 | 44 | 0 | 494 | 0 |
| zu | 0 | 5 | 0 | 0 | 0 |

| Label | Support | Predictions | F1 |
|---|---:|---:|---:|
| ar | 1454 | 1501 | 0.9469 |
| en | 1064 | 1095 | 0.9254 |
| es | 9 | 2 | 0.3636 |
| fr | 581 | 515 | 0.9015 |
| zu | 5 | 0 | 0.0000 |
| autos_vehicles | 12 | 14 | 0.6154 |
| comedy | 6 | 4 | 0.0000 |
| education | 1651 | 1593 | 0.9371 |
| entertainment | 181 | 270 | 0.5011 |
| film_animation | 28 | 30 | 0.6207 |
| howto_style | 14 | 13 | 0.2963 |
| news_politics | 113 | 73 | 0.4839 |
| nonprofits_activism | 56 | 103 | 0.2390 |
| people_blogs | 363 | 348 | 0.7398 |
| science_technology | 652 | 635 | 0.8407 |
| sports | 33 | 29 | 0.3226 |
| travel_events | 4 | 1 | 0.0000 |

## fusion_B

True language by predicted language

| True | ar | en | es | fr | zu |
|---|---:|---:|---:|---:|---:|
| ar | 1399 | 44 | 0 | 11 | 0 |
| en | 56 | 999 | 0 | 9 | 0 |
| es | 3 | 3 | 2 | 1 | 0 |
| fr | 43 | 44 | 0 | 494 | 0 |
| zu | 0 | 5 | 0 | 0 | 0 |

| Label | Support | Predictions | F1 |
|---|---:|---:|---:|
| ar | 1454 | 1501 | 0.9469 |
| en | 1064 | 1095 | 0.9254 |
| es | 9 | 2 | 0.3636 |
| fr | 581 | 515 | 0.9015 |
| zu | 5 | 0 | 0.0000 |
| autos_vehicles | 12 | 11 | 0.7826 |
| comedy | 6 | 2 | 0.0000 |
| education | 1651 | 1648 | 0.9421 |
| entertainment | 181 | 252 | 0.5358 |
| film_animation | 28 | 18 | 0.6522 |
| howto_style | 14 | 16 | 0.3333 |
| news_politics | 113 | 72 | 0.4541 |
| nonprofits_activism | 56 | 95 | 0.2649 |
| people_blogs | 363 | 349 | 0.7303 |
| science_technology | 652 | 624 | 0.8668 |
| sports | 33 | 25 | 0.4828 |
| travel_events | 4 | 1 | 0.0000 |