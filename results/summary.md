# Results

Model gpt-6.2-sol, 240 runs, about $1.39 in all. Made by analyze.py from data/raw/2026-12-05-gpt-6.2-sol.jsonl. Do not edit by hand.

The call a decision model is meant to replace, an as_is model call that only asked to run the tests, took a median of 1.04 (1.02 to 1.06) s over 40 calls.

Negative differences mean faster than as_is. Each difference pairs a run with the as_is run of the same task and round.

## Both tasks

| arm | passed (95% CI) | task s, median (95% CI) | vs as_is, s (95% CI) | Wilcoxon p | model calls, mean | decider calls, mean | decider wait s | early fires | cost/run $ |
|---|---|---|---|---|---|---|---|---|---|
| as_is | 40/40 (91% to 100%) | 8.45 (8.08 to 8.99) | baseline | n/a | 4.8 | 0 | n/a | 0 | 0.0049 |
| rule | 40/40 (91% to 100%) | 7.69 (7.25 to 8.02) | -0.97 (-1.32 to -0.74) | <0.0001 | 3.75 | 0 | n/a | 0 | 0.0052 |
| api_replace | 40/40 (91% to 100%) | 8.32 (8.12 to 8.60) | -0.48 (-0.69 to 0.03) | 0.0106 | 3.75 | 1.75 | 0.375 (0.352 to 0.399) | 0 | 0.0053 |
| api_front | 40/40 (91% to 100%) | 9.12 (8.85 to 9.41) | 0.60 (0.21 to 0.89) | 0.0010 | 3.6 | 3.6 | 0.343 (0.333 to 0.359) | 40 | 0.0072 |
| local_replace | 40/40 (91% to 100%) | 12.78 (12.03 to 13.06) | 4.05 (3.55 to 4.61) | <0.0001 | 3.58 | 1.57 | 3.191 (3.033 to 3.252) | 0 | 0.0052 |
| local_front | 40/40 (91% to 100%) | 17.02 (15.86 to 18.26) | 8.47 (7.01 to 9.24) | <0.0001 | 3.48 | 3.48 | 2.357 (2.176 to 3.062) | 40 | 0.0069 |

## What the decision models chose after an edit

Every answer a decision model gave while code had changed and the tests had not run since, by arm.

- api_replace: {'run_tests': 70}
- api_front: {'run_tests': 64}
- local_replace: {'run_tests': 63}
- local_front: {'run_tests': 59}

Early fires (tests run on a decision model's word with no code changed since the last test run) came at step 2.

## Decision model wait by state size

| decision model | input tokens | calls | seconds, median (95% CI) |
|---|---|---|---|
| api | 0 to 1,999 | 60 | 0.351 (0.334 to 0.379) |
| api | 2,000 to 2,499 | 59 | 0.356 (0.344 to 0.391) |
| api | 2,500 to 2,999 | 72 | 0.356 (0.333 to 0.383) |
| api | 3,000 or more | 23 | 0.338 (0.322 to 0.347) |
| local | 0 to 1,999 | 40 | 1.295 (1.271 to 1.312) |
| local | 2,500 to 2,999 | 61 | 2.359 (2.301 to 2.429) |
| local | 3,000 or more | 101 | 3.518 (3.453 to 3.627) |

## Where the time went, per run

Means over all runs of each arm. Model seconds add up every model call, from sending it to the end of its answer. Decider seconds add up every decision model call the same way. Uncached input tokens are the model's input tokens that the prompt cache did not cover.

| arm | model calls | model s | decider s | model input tokens | uncached input tokens | harness test runs | decider errors |
|---|---|---|---|---|---|---|---|
| as_is | 4.8 | 8.63 | 0.00 | 10,083 | 143 | 0 | 0 |
| rule | 3.75 | 7.51 | 0.00 | 8,084 | 326 | 1.75 | 0 |
| api_replace | 3.75 | 7.45 | 0.74 | 8,077 | 346 | 1.75 | 0 |
| api_front | 3.6 | 7.54 | 1.40 | 8,851 | 975 | 2.6 | 0 |
| local_replace | 3.58 | 7.61 | 5.11 | 7,582 | 257 | 1.57 | 0 |
| local_front | 3.48 | 7.59 | 9.36 | 8,435 | 938 | 2.48 | 0 |

## billing

| arm | passed (95% CI) | task s, median (95% CI) | vs as_is, s (95% CI) | Wilcoxon p | model calls, mean | decider calls, mean | decider wait s | early fires | cost/run $ |
|---|---|---|---|---|---|---|---|---|---|
| as_is | 20/20 (84% to 100%) | 7.96 (7.80 to 8.36) | baseline | n/a | 4.85 | 0 | n/a | 0 | 0.0046 |
| rule | 20/20 (84% to 100%) | 7.22 (6.89 to 7.67) | -0.77 (-1.00 to -0.64) | 0.0001 | 3.75 | 0 | n/a | 0 | 0.0048 |
| api_replace | 20/20 (84% to 100%) | 7.91 (7.64 to 8.23) | -0.07 (-0.66 to 0.30) | 0.2310 | 3.75 | 1.75 | 0.381 (0.336 to 0.459) | 0 | 0.0049 |
| api_front | 20/20 (84% to 100%) | 8.57 (8.37 to 8.85) | 0.60 (0.15 to 0.90) | 0.0240 | 3.75 | 3.75 | 0.342 (0.332 to 0.371) | 20 | 0.0067 |
| local_replace | 20/20 (84% to 100%) | 12.84 (12.51 to 13.09) | 4.52 (3.82 to 5.34) | <0.0001 | 3.75 | 1.75 | 3.196 (3.054 to 3.255) | 0 | 0.0048 |
| local_front | 20/20 (84% to 100%) | 18.42 (17.57 to 18.83) | 9.93 (8.77 to 10.81) | <0.0001 | 3.7 | 3.7 | 2.420 (2.342 to 3.496) | 20 | 0.0067 |

## checkout

| arm | passed (95% CI) | task s, median (95% CI) | vs as_is, s (95% CI) | Wilcoxon p | model calls, mean | decider calls, mean | decider wait s | early fires | cost/run $ |
|---|---|---|---|---|---|---|---|---|---|
| as_is | 20/20 (84% to 100%) | 9.02 (8.63 to 9.50) | baseline | n/a | 4.75 | 0 | n/a | 0 | 0.0053 |
| rule | 20/20 (84% to 100%) | 8.04 (7.70 to 8.11) | -1.32 (-1.47 to -0.88) | <0.0001 | 3.75 | 0 | n/a | 0 | 0.0056 |
| api_replace | 20/20 (84% to 100%) | 8.65 (8.46 to 8.91) | -0.67 (-0.84 to 0.03) | 0.0240 | 3.75 | 1.75 | 0.370 (0.349 to 0.401) | 0 | 0.0058 |
| api_front | 20/20 (84% to 100%) | 9.54 (9.30 to 9.74) | 0.50 (-0.00 to 0.98) | 0.0172 | 3.45 | 3.45 | 0.343 (0.329 to 0.360) | 20 | 0.0077 |
| local_replace | 20/20 (84% to 100%) | 11.75 (11.27 to 13.20) | 3.39 (1.92 to 4.61) | <0.0001 | 3.4 | 1.4 | 3.158 (2.918 to 3.333) | 0 | 0.0056 |
| local_front | 20/20 (84% to 100%) | 15.42 (15.25 to 15.99) | 6.34 (5.96 to 7.48) | <0.0001 | 3.25 | 3.25 | 2.126 (2.077 to 3.021) | 20 | 0.0072 |
