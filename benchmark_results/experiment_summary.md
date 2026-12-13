# Experiment summary

All numbers come from real runs of `python benchmark.py --experiments`.

## Common conditions

- Puzzle: `kenken_6x6_project_example`
- Runs per setting: 3, with the fixed seeds [2024, 2025, 2026] (every setting uses the same seeds).
- Generation limit for every setting: 100 generations (only inside the experiments; the algorithms keep their default of 500).
- One factor at a time: only the factor named in the experiment changes; every other setting keeps its default value.
- Default settings: population 100, tournament size 3, crossover rate 0.8, mutation rate 0.15, elitism 2, local search rate 0.2, max local search steps 5.
- Experiments 1, 2, 3, 4 and 6 use the Genetic Algorithm. Experiment 5 uses the Memetic Algorithm.
- A run is a success only if `validate_solution()` accepts its grid.
- A failure means no solution was found within the generation limit. It does NOT mean the puzzle is impossible.
- Average generations and average final best fitness include failed runs. A failed run counts as the generation limit. Fitness: lower is better, 0 = solution.
- Average time = total time of the runs / number of runs, including failed runs.
- With only a few runs per setting, a difference is an observation from these runs, not proof that one setting is always better.

## Experiment 1: Parent Selection

Algorithm: Genetic. Roulette Wheel selection gives every individual a chance of being selected according to its fitness, unlike Tournament Selection.

| Setting                                 | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness |
| --------------------------------------- | -----------: | -----------: | --------------: | ---------------------: |
| Baseline: Tournament selection (size 3) |         0.0% |       0.4410 |          100.00 |                   8.67 |
| Alternative: Roulette Wheel selection   |         0.0% |       0.5741 |          100.00 |                   9.33 |

- 'Roulette Wheel selection' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 9.33 (baseline 8.67) and an average time of 0.57 s (baseline 0.44 s). The success rate was the same, but the final best fitness was higher (worse) than the baseline.

## Experiment 2: Crossover

Algorithm: Genetic. The normal crossover chooses each row from a random parent. One-point crossover takes rows before and after one cut from the two parents.

| Setting                                  | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness |
| ---------------------------------------- | -----------: | -----------: | --------------: | ---------------------: |
| Baseline: Row-wise crossover             |         0.0% |       0.4410 |          100.00 |                   8.67 |
| Alternative: One-point crossover on rows |         0.0% |       0.4135 |          100.00 |                   8.67 |

- 'One-point crossover on rows' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 8.67 (baseline 8.67) and an average time of 0.41 s (baseline 0.44 s). The success rate and the final best fitness were the same as the baseline.

## Experiment 3: Mutation

Algorithm: Genetic. Swap mutation exchanges two cells in one row. Inversion mutation reverses a section of one row.

| Setting                                          | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness |
| ------------------------------------------------ | -----------: | -----------: | --------------: | ---------------------: |
| Baseline: Swap mutation                          |         0.0% |       0.4410 |          100.00 |                   8.67 |
| Alternative: Inversion mutation (inside one row) |         0.0% |       0.3949 |          100.00 |                  10.67 |

- 'Inversion mutation (inside one row)' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 10.67 (baseline 8.67) and an average time of 0.39 s (baseline 0.44 s). The success rate was the same, but the final best fitness was higher (worse) than the baseline.

## Experiment 4: Population Size

Algorithm: Genetic. A larger population explores more candidates, but each generation requires more fitness evaluations.

| Setting                          | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness |
| -------------------------------- | -----------: | -----------: | --------------: | ---------------------: |
| Baseline: Population size 100    |         0.0% |       0.4410 |          100.00 |                   8.67 |
| Alternative: Population size 50  |         0.0% |       0.2013 |          100.00 |                  10.67 |
| Alternative: Population size 300 |         0.0% |       1.3199 |          100.00 |                   6.00 |

- 'Population size 50' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 10.67 (baseline 8.67) and an average time of 0.20 s (baseline 0.44 s). The success rate was the same, but the final best fitness was higher (worse) than the baseline.
- 'Population size 300' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 6.00 (baseline 8.67) and an average time of 1.32 s (baseline 0.44 s). The success rate was the same, but the final best fitness was lower (better) than the baseline.

## Experiment 5: Local Search (Memetic Algorithm)

Algorithm: Memetic. Local search is the main difference between MA and GA. Disabling it shows its effect while keeping the other settings unchanged.

| Setting                                              | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness | Avg Local Search Improvements |
| ---------------------------------------------------- | -----------: | -----------: | --------------: | ---------------------: | ----------------------------: |
| Baseline: Local search ON (rate 0.2, max 5 steps)    |         0.0% |      10.2096 |          100.00 |                   5.67 |                        206.00 |
| Alternative: Local search OFF (no children selected) |         0.0% |       0.8511 |          100.00 |                   8.67 |                          0.00 |

- 'Local search OFF (no children selected)' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 8.67 (baseline 5.67) and an average time of 0.85 s (baseline 10.21 s). The success rate was the same, but the final best fitness was higher (worse) than the baseline.

Note: Local search is disabled by selecting no children for local improvement. With local search off, MA uses the same genetic operations as GA.

## Experiment 6: Survivors Selection and Elitism

Algorithm: Genetic. This experiment compares keeping selected best individuals, using no elitism, and selecting the best individuals from parents and children together.

| Setting                                           | Success Rate | Avg Time (s) | Avg Generations | Avg Final Best Fitness |
| ------------------------------------------------- | -----------: | -----------: | --------------: | ---------------------: |
| Baseline: Generational replacement, elitism = 2   |         0.0% |       0.4410 |          100.00 |                   8.67 |
| Alternative: Generational replacement, no elitism |         0.0% |       0.8501 |          100.00 |                   7.67 |
| Alternative: Elitist mu + lambda selection        |         0.0% |       1.6677 |          100.00 |                  10.00 |

- 'Generational replacement, no elitism' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 7.67 (baseline 8.67) and an average time of 0.85 s (baseline 0.44 s). The success rate was the same, but the final best fitness was lower (better) than the baseline.
- 'Elitist mu + lambda selection' reached a success rate of 0.0% (baseline 0.0%), an average final best fitness of 10.00 (baseline 8.67) and an average time of 1.67 s (baseline 0.44 s). The success rate was the same, but the final best fitness was higher (worse) than the baseline.

Note: Mu + lambda evaluates the children again during survivor selection, so its generations perform more fitness evaluations than the other settings.
