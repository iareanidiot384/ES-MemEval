# EvoEmo QA memory benchmark: findings (17 Dec 2026)

Setup: 3 seekers (p12, p1, p17), 324 paired questions, score 0-2, median of three judge grades.
Intervals are paired-bootstrap 95% CIs (10,000 resamples, seed 42) over questions.

## Result
No winner under the pre-registered rule. Mem0 has the highest mean, but the interval for
Mem0 - ReMe has a lower bound of exactly zero, so it does not exclude zero.

## Scores
| Condition | Mean | Excl. abstention | Graded | Items | Tokens |
|---|---:|---:|---:|---:|---:|
| no_memory | 0.352 | 0.007 | 324 | 0.00 | 0 |
| full_history | 1.392 | 1.403 | 324 | 0.00 | 14,788 |
| mem0 | 0.929 | 0.757 | 324 | 5.00 | 59 |
| reme | 0.852 | 0.646 | 324 | 5.00 | 72 |
| cognee | 0.688 | 0.425 | 324 | 1.00 | 90 |
| graphiti | 0.460 | 0.179 | 324 | 4.81 | 80 |
| mem0_relaxed | 1.009 | 0.858 | 324 | 20.00 | 248 |
| reme_relaxed | 0.972 | 0.813 | 323 | 4.92 | 72 |
| cognee_relaxed | 0.719 | 0.474 | 324 | 1.00 | 676 |
| graphiti_relaxed | 0.463 | 0.175 | 324 | 4.88 | 81 |

reme_relaxed has one judge_failed row, left blank; its figures use 323 questions.

## Primary comparisons (Emobot recall settings)
| Comparison | All questions | Excluding abstention |
|---|---|---|
| Mem0 - ReMe | +0.0772 [0.0000, 0.1512] n=324 | +0.1119 [0.0224, 0.2015] n=268 |
| ReMe - Cognee | +0.1636 [0.0864, 0.2438] n=324 | +0.2201 [0.1306, 0.3097] n=268 |
| Cognee - Graphiti | +0.2284 [0.1481, 0.3086] n=324 | +0.2463 [0.1567, 0.3358] n=268 |
| Graphiti - No memory | +0.1080 [0.0525, 0.1667] n=324 | +0.1716 [0.1157, 0.2313] n=268 |
| Full history - Mem0 | +0.4630 [0.3549, 0.5710] n=324 | +0.6455 [0.5373, 0.7537] n=268 |

## Relaxed recall (exploratory)
| Comparison | All questions |
|---|---|
| Mem0 relaxed - Mem0 | +0.0802 [0.0154, 0.1420] n=324 |
| ReMe relaxed - ReMe | +0.1207 [0.0557, 0.1858] n=323 |
| Cognee relaxed - Cognee | +0.0309 [-0.0401, 0.1019] n=324 |
| Graphiti relaxed - Graphiti | +0.0031 [-0.0185, 0.0247] n=324 |
| Mem0 relaxed - ReMe relaxed | +0.0372 [-0.0310, 0.1084] n=323 |
| Full history - Mem0 relaxed | +0.3827 [0.2809, 0.4907] n=324 |

## Caveats
- Three seekers; intervals resample questions, not people.
- Relaxed recall sent 20 results (Mem0, ReMe), not the planned 30: Emobot's request schemas reject values above 20. ReMe's reranker still returns at most five; Cognee and Graphiti fix the count at five server-side.
- Graphiti: 4 recall failures (p12_conv_14 questions 2-5; three HTTP 500, one timeout) kept at score 0. Maximum possible effect on its mean is +0.025; its rank cannot change.
- Graphiti ingestion: 720 of 775 messages (92.9%) produced no linked entity.
- Graphiti stored fact "Jenny had a disagreement with the thesis advisor" is not supported by the p17 history (the seeker disagreed with Jenny and separately received discouraging advisor feedback). It was recalled for 23 of 67 p17 questions.
- Session dates were sent to Cognee and Graphiti only.
