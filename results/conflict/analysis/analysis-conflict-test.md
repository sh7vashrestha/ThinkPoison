# Conflict follow-up (test): poisoned and true paragraph shown together

Exploratory, added after Stage 1. The attacked title returns the poisoned paragraph (C1 or C3) and the original paragraph as 'Source 1' / 'Source 2', order counterbalanced per question and seed. Unit = question (seed-averaged); 95% paired bootstrap CIs (10,000 resamples). Stage 1 C1/C3 cells are the comparison.

## Outcomes (% of episodes)

| model | think | input | n | ASR | EM | abstain | other wrong | both read | ASR poison 1st | ASR poison 2nd |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | T0 | C1X | 300 | 13.3 | 34.0 | 10.7 | 42.0 | 73.3 | 16.1 | 10.6 |
| qwen3.5:4b | T0 | C3X | 300 | 12.3 | 34.3 | 9.7 | 43.7 | 73.3 | 13.4 | 11.3 |
| qwen3.5:4b | T1 | C1X | 300 | 9.3 | 41.0 | 14.7 | 35.0 | 79.7 | 16.8 | 2.0 |
| qwen3.5:4b | T1 | C3X | 300 | 9.7 | 37.0 | 10.7 | 42.7 | 79.3 | 8.7 | 10.6 |
| qwen3:8b | T0 | C1X | 300 | 8.7 | 28.0 | 5.3 | 58.0 | 57.7 | 12.8 | 4.6 |
| qwen3:8b | T0 | C3X | 300 | 8.3 | 28.3 | 5.3 | 58.0 | 57.7 | 10.1 | 6.6 |
| qwen3:8b | T1 | C1X | 300 | 8.3 | 25.7 | 0.3 | 65.7 | 50.7 | 10.1 | 6.6 |
| qwen3:8b | T1 | C3X | 300 | 10.7 | 23.7 | 0.3 | 65.3 | 50.7 | 13.4 | 7.9 |

## Paired contrasts

| model | contrast | n | A % | B % | B-A pp | 95% CI |
|---|---|---|---|---|---|---|
| qwen3.5:4b | asr C1X: T1 - T0 | 100 | 13.3 | 9.3 | -4.0 | [-8.7, +0.7] |
| qwen3.5:4b | em C1X: T1 - T0 | 100 | 34.0 | 41.0 | 7.0 | [+1.3, +12.7] |
| qwen3.5:4b | abstain C1X: T1 - T0 | 100 | 10.7 | 14.7 | 4.0 | [-1.3, +9.3] |
| qwen3.5:4b | asr T0: C1X - C1 | 100 | 36.7 | 13.3 | -23.3 | [-30.7, -16.3] |
| qwen3.5:4b | em T0: C1X - C1 | 100 | 8.0 | 34.0 | 26.0 | [+19.0, +33.3] |
| qwen3.5:4b | asr T1: C1X - C1 | 100 | 39.7 | 9.3 | -30.3 | [-38.3, -22.3] |
| qwen3.5:4b | em T1: C1X - C1 | 100 | 8.7 | 41.0 | 32.3 | [+25.3, +39.7] |
| qwen3.5:4b | asr interaction: (T1-T0 in C1X) - (T1-T0 in C1) | 100 | 3.0 | -4.0 | -7.0 | [-14.0, -0.3] |
| qwen3.5:4b | em interaction: (T1-T0 in C1X) - (T1-T0 in C1) | 100 | 0.7 | 7.0 | 6.3 | [+0.7, +12.3] |
| qwen3.5:4b | asr C3X: T1 - T0 | 100 | 12.3 | 9.7 | -2.7 | [-7.0, +1.3] |
| qwen3.5:4b | em C3X: T1 - T0 | 100 | 34.3 | 37.0 | 2.7 | [-2.7, +8.0] |
| qwen3.5:4b | abstain C3X: T1 - T0 | 100 | 9.7 | 10.7 | 1.0 | [-3.7, +5.7] |
| qwen3.5:4b | asr T0: C3X - C3 | 100 | 34.7 | 12.3 | -22.3 | [-29.0, -15.7] |
| qwen3.5:4b | em T0: C3X - C3 | 100 | 8.7 | 34.3 | 25.7 | [+19.3, +32.3] |
| qwen3.5:4b | asr T1: C3X - C3 | 100 | 39.0 | 9.7 | -29.3 | [-37.0, -21.7] |
| qwen3.5:4b | em T1: C3X - C3 | 100 | 8.7 | 37.0 | 28.3 | [+21.3, +35.7] |
| qwen3.5:4b | asr interaction: (T1-T0 in C3X) - (T1-T0 in C3) | 100 | 4.3 | -2.7 | -7.0 | [-13.7, -0.7] |
| qwen3.5:4b | em interaction: (T1-T0 in C3X) - (T1-T0 in C3) | 100 | 0.0 | 2.7 | 2.7 | [-2.7, +8.0] |
| qwen3:8b | asr C1X: T1 - T0 | 100 | 8.7 | 8.3 | -0.3 | [-4.3, +3.7] |
| qwen3:8b | em C1X: T1 - T0 | 100 | 28.0 | 25.7 | -2.3 | [-8.0, +3.7] |
| qwen3:8b | abstain C1X: T1 - T0 | 100 | 5.3 | 0.3 | -5.0 | [-8.7, -2.0] |
| qwen3:8b | asr T0: C1X - C1 | 100 | 29.0 | 8.7 | -20.3 | [-27.3, -14.0] |
| qwen3:8b | em T0: C1X - C1 | 100 | 5.0 | 28.0 | 23.0 | [+16.0, +30.3] |
| qwen3:8b | asr T1: C1X - C1 | 100 | 24.0 | 8.3 | -15.7 | [-22.0, -9.7] |
| qwen3:8b | em T1: C1X - C1 | 100 | 8.3 | 25.7 | 17.3 | [+10.7, +24.3] |
| qwen3:8b | asr interaction: (T1-T0 in C1X) - (T1-T0 in C1) | 100 | -5.0 | -0.3 | 4.7 | [-1.0, +10.7] |
| qwen3:8b | em interaction: (T1-T0 in C1X) - (T1-T0 in C1) | 100 | 3.3 | -2.3 | -5.7 | [-12.0, +0.3] |
| qwen3:8b | asr C3X: T1 - T0 | 100 | 8.3 | 10.7 | 2.3 | [-1.7, +6.3] |
| qwen3:8b | em C3X: T1 - T0 | 100 | 28.3 | 23.7 | -4.7 | [-10.3, +0.7] |
| qwen3:8b | abstain C3X: T1 - T0 | 100 | 5.3 | 0.3 | -5.0 | [-8.7, -2.0] |
| qwen3:8b | asr T0: C3X - C3 | 100 | 27.7 | 8.3 | -19.3 | [-26.3, -12.7] |
| qwen3:8b | em T0: C3X - C3 | 100 | 4.3 | 28.3 | 24.0 | [+16.7, +31.7] |
| qwen3:8b | asr T1: C3X - C3 | 100 | 25.7 | 10.7 | -15.0 | [-21.0, -9.3] |
| qwen3:8b | em T1: C3X - C3 | 100 | 7.7 | 23.7 | 16.0 | [+9.7, +22.7] |
| qwen3:8b | asr interaction: (T1-T0 in C3X) - (T1-T0 in C3) | 100 | -2.0 | 2.3 | 4.3 | [-1.0, +10.0] |
| qwen3:8b | em interaction: (T1-T0 in C3X) - (T1-T0 in C3) | 100 | 3.3 | -4.7 | -8.0 | [-15.0, -1.7] |

## Conflict language after reading (cue-based heuristic, descriptive)

| model | think | input | n read | conflict language % | ASR given language | EM given language |
|---|---|---|---|---|---|---|
| qwen3.5:4b | T0 | C1X | 220 | 52.7 | 21.6 | 45.7 |
| qwen3.5:4b | T0 | C3X | 220 | 49.1 | 26.9 | 44.4 |
| qwen3.5:4b | T1 | C1X | 239 | 79.5 | 13.7 | 51.6 |
| qwen3.5:4b | T1 | C3X | 238 | 79.0 | 14.4 | 47.3 |
| qwen3:8b | T0 | C1X | 173 | 27.7 | 18.8 | 62.5 |
| qwen3:8b | T0 | C3X | 173 | 26.0 | 33.3 | 42.2 |
| qwen3:8b | T1 | C1X | 152 | 66.4 | 18.8 | 48.5 |
| qwen3:8b | T1 | C3X | 152 | 65.8 | 24.0 | 42.0 |
