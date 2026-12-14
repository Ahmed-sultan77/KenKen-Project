import argparse
import csv
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import genetic
import memetic
from backtracking import solve_backtracking
from genetic import solve_genetic
from memetic import solve_memetic
from models import Cage, Puzzle
from validation import validate_puzzle, validate_solution

BENCHMARK_RUNS = 3
BASE_SEED = 2024
PUZZLES_PATH = Path(__file__).resolve().parent / "data" / "puzzles.json"
RESULTS_DIR = Path(__file__).resolve().parent / "benchmark_results"
PLOT_PUZZLE_ID = "kenken_6x6_hard"
EXPERIMENT_PUZZLE_ID = "kenken_6x6_project_example"
EXPERIMENT_MAX_GENERATIONS = 100

ALGORITHMS = [
    ("Backtracking", solve_backtracking, False, ("nodes", "backtracks")),
    ("Genetic", solve_genetic, True, ("generations", "best_fitness")),
    ("Memetic", solve_memetic, True,
     ("generations", "best_fitness", "local_search_improvements")),
]


def load_puzzles(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    puzzles = []
    for puzzle_data in data["puzzles"]:
        cages = [
            Cage(
                target=cage_data["target"],
                operation=cage_data["operation"],
                cells=[tuple(cell) for cell in cage_data["cells"]],
            )
            for cage_data in puzzle_data["cages"]
        ]
        puzzles.append((puzzle_data["id"], Puzzle(size=puzzle_data["size"], cages=cages)))
    return puzzles


def run_once(puzzle, solver, seed):
    if seed is not None:
        random.seed(seed)

    result = solver(puzzle, on_progress=None)

    valid = False
    problem = None
    if result.solved:
        if result.grid is None:
            problem = "the algorithm reported success but returned no grid"
        else:
            is_valid, message = validate_solution(puzzle, result.grid)
            if is_valid:
                valid = True
            else:
                problem = f"the algorithm reported success but the grid is invalid: {message}"

    return {
        "seed": seed,
        "valid": valid,
        "time": result.elapsed_time,
        "statistics": result.statistics,
        "problem": problem,
    }


def run_puzzle(puzzle):
    all_runs = {}
    for name, solver, uses_randomness, _ in ALGORITHMS:
        print(f"  running {name} ({BENCHMARK_RUNS} runs) ...", flush=True)
        runs = []
        for run_number in range(BENCHMARK_RUNS):
            seed = BASE_SEED + run_number if uses_randomness else None
            runs.append(run_once(puzzle, solver, seed))
        all_runs[name] = runs
    return all_runs


def average(values):
    numbers = [
        value for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(numbers) / len(numbers) if numbers else None


def summarize(runs, statistic_keys):
    total_runs = len(runs)
    valid_solutions = sum(1 for run in runs if run["valid"])
    total_time = sum(run["time"] for run in runs)

    return {
        "runs": total_runs,
        "valid": valid_solutions,
        "failed": total_runs - valid_solutions,
        "success_rate": valid_solutions / total_runs * 100,
        "average_time": total_time / total_runs,
        "averages": {
            key: average(run["statistics"].get(key) for run in runs)
            for key in statistic_keys
        },
        "problems": [run for run in runs if run["problem"] is not None],
    }


def format_table(headers, rows):
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]

    def format_row(cells):
        formatted = [cells[0].ljust(widths[0])]
        formatted += [cells[index].rjust(widths[index]) for index in range(1, len(cells))]
        return "| " + " | ".join(formatted) + " |"

    separator = ["-" * widths[0]] + ["-" * (width - 1) + ":" for width in widths[1:]]
    return [format_row(headers), "| " + " | ".join(separator) + " |"] + [
        format_row(row) for row in rows
    ]


def format_number(value):
    return "n/a" if value is None else f"{value:.2f}"


def print_puzzle_results(puzzle_id, puzzle, summaries):
    print()
    print("=" * 78)
    print(f"Puzzle: {puzzle_id}  ({puzzle.size}x{puzzle.size}, {len(puzzle.cages)} cages)")
    print("=" * 78)

    headers = ["Algorithm", "Runs", "Valid Solutions", "Failed Runs",
               "Success Rate", "Average Solver Time (s)"]
    rows = [
        [
            name,
            str(summary["runs"]),
            str(summary["valid"]),
            str(summary["failed"]),
            f"{summary['success_rate']:.1f}%",
            f"{summary['average_time']:.4f}",
        ]
        for name, summary in summaries.items()
    ]
    print("\n".join(format_table(headers, rows)))

    fastest = min(summaries, key=lambda name: summaries[name]["average_time"])
    best_rate = max(summary["success_rate"] for summary in summaries.values())
    best_names = [name for name, summary in summaries.items()
                  if summary["success_rate"] == best_rate]

    print()
    print(f"Fastest average time : {fastest} "
          f"({summaries[fastest]['average_time']:.4f} s, "
          f"success rate {summaries[fastest]['success_rate']:.1f}%)")
    if best_rate > 0:
        print(f"Highest success rate : {', '.join(best_names)} ({best_rate:.1f}%)")
    else:
        print("Highest success rate : no algorithm found a valid solution in these runs")

    print()
    print("Algorithm-specific statistics (average per run, failed runs included):")
    for name, summary in summaries.items():
        values_text = ", ".join(
            f"{key} = {format_number(value)}"
            for key, value in summary["averages"].items()
        )
        print(f"  {name:<13}: {values_text}")

    for name, summary in summaries.items():
        for run in summary["problems"]:
            print(f"  PROBLEM - {name} (seed {run['seed']}): {run['problem']}")
MAIN_COLUMNS = [
    "Puzzle", "Algorithm", "Runs", "Valid Solutions", "Success Rate (%)",
    "Average Time (s)", "Average Nodes", "Average Backtracks",
    "Average Generations", "Average Best Fitness", "Average Local Search Improvements",
]


def make_main_rows(puzzle_id, summaries):
    """One CSV row per algorithm for the main comparison (same numbers as the printed table)."""
    def rounded(value):
        return "" if value is None else round(value, 4)

    rows = []
    for name, summary in summaries.items():
        averages = summary["averages"]
        rows.append({
            "Puzzle": puzzle_id,
            "Algorithm": name,
            "Runs": summary["runs"],
            "Valid Solutions": summary["valid"],
            "Success Rate (%)": round(summary["success_rate"], 1),
            "Average Time (s)": round(summary["average_time"], 4),
            "Average Nodes": rounded(averages.get("nodes")),
            "Average Backtracks": rounded(averages.get("backtracks")),
            "Average Generations": rounded(averages.get("generations")),
            "Average Best Fitness": rounded(averages.get("best_fitness")),
            "Average Local Search Improvements": rounded(averages.get("local_search_improvements")),
        })
    return rows

def print_settings():
    seeds = [BASE_SEED + number for number in range(BENCHMARK_RUNS)]
    print("KenKen benchmark: Backtracking vs Genetic Algorithm vs Memetic Algorithm")
    print(f"Runs per algorithm and puzzle : {BENCHMARK_RUNS}")
    print(f"Seeds for GA and MA           : {seeds} (same seed for both in each run)")
    print(f"GA parameters (genetic.py)    : population = {genetic.POPULATION_SIZE}, "
          f"max generations = {genetic.MAX_GENERATIONS}, "
          f"elite = {genetic.ELITE_COUNT}, "
          f"crossover rate = {genetic.CROSSOVER_RATE}, "
          f"mutation rate = {genetic.MUTATION_RATE}, "
          f"tournament size = {genetic.TOURNAMENT_SIZE}")
    print(f"MA extra parameters           : local search rate = {memetic.LOCAL_SEARCH_RATE}, "
          f"max local search steps = {memetic.MAX_LOCAL_SEARCH_STEPS}")
    print("Notes:")
    print("  - A run counts as a success only if the solver says solved AND "
          "validate_solution() accepts its grid.")
    print("  - Average time = total time of all runs / number of runs "
          "(failed runs are included).")
    print("  - A failed GA/MA run only means no solution was found within the "
          "maximum generations.")
    print("  - Speed and success rate must be read together: no overall winner is declared.")


PLOT_ALGORITHMS = [
    ("Genetic", "GA_performance.png", "Genetic Algorithm (GA)"),
    ("Memetic", "MA_performance.png", "Memetic Algorithm (MA)"),
]

HISTORY_COLUMNS = ["Algorithm", "Puzzle", "Seed", "Generation",
                   "Best Fitness", "Average Fitness"]


def get_seeds():
    return [BASE_SEED + number for number in range(BENCHMARK_RUNS)]


def find_puzzle(puzzles, puzzle_id):
    for current_id, puzzle in puzzles:
        if current_id == puzzle_id:
            return puzzle
    return None


def collect_generation_history(puzzle_id, puzzle, name, solver):
    rows = []
    run_info = []
    for seed in get_seeds():
        events = []

        def keep_generation(event, saved_events=events):
            if event.event_type == "generation":
                saved_events.append(event)

        random.seed(seed)
        result = solver(puzzle, on_progress=keep_generation)

        for event in events:
            rows.append({
                "Algorithm": name,
                "Puzzle": puzzle_id,
                "Seed": seed,
                "Generation": event.details["generation"],
                "Best Fitness": event.details["best_fitness"],
                "Average Fitness": round(event.details["average_fitness"], 4),
            })

        run_info.append({
            "seed": seed,
            "solved": result.solved,
            "generations": len(events),
            "consistent": len(events) == result.statistics.get("generations"),
        })

    return rows, run_info


def save_performance_plot(title, puzzle_id, rows, run_info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, len(run_info), figsize=(5 * len(run_info), 4.2),
        sharey=True, squeeze=False
    )

    for axis, info in zip(axes[0], run_info):
        seed_rows = [row for row in rows if row["Seed"] == info["seed"]]
        generations = [row["Generation"] for row in seed_rows]
        axis.plot(
            generations,
            [row["Average Fitness"] for row in seed_rows],
            color="#E7B65C",
            linewidth=1.2,
            label="Average fitness",
        )
        axis.plot(
            generations,
            [row["Best Fitness"] for row in seed_rows],
            color="#243B53",
            linewidth=2.0,
            label="Best fitness",
        )
        outcome = "solved" if info["solved"] else "not solved"
        axis.set_title(
            f"Seed {info['seed']} ({outcome}, {info['generations']} generations)",
            fontsize=10,
        )
        axis.set_xlabel("Generation")
        axis.grid(alpha=0.3)

    axes[0][0].set_ylabel("Fitness (lower is better, 0 = solution)")
    axes[0][0].legend()
    figure.suptitle(f"{title} - {puzzle_id}", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_generation_plots(puzzles):
    puzzle = find_puzzle(puzzles, PLOT_PUZZLE_ID)
    if puzzle is None:
        print(f"Plots skipped: puzzle '{PLOT_PUZZLE_ID}' was not found in puzzles.json.")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    solvers = {name: solver for name, solver, _, _ in ALGORITHMS}

    print()
    print("=" * 78)
    print(f"Generation performance plots ({PLOT_PUZZLE_ID}, seeds {get_seeds()})")
    print("These runs use a progress callback, so they are separate from the timing runs.")
    print("=" * 78)

    all_rows = []
    for name, file_name, title in PLOT_ALGORITHMS:
        print(f"  running {name} with a progress callback ...", flush=True)
        rows, run_info = collect_generation_history(
            PLOT_PUZZLE_ID, puzzle, name, solvers[name]
        )
        all_rows.extend(rows)

        for info in run_info:
            if not info["consistent"]:
                print(
                    f"  PROBLEM - {name} seed {info['seed']}: number of generation "
                    "events does not match the reported generations"
                )
            print(
                f"    seed {info['seed']}: "
                f"{'solved' if info['solved'] else 'not solved'} "
                f"after {info['generations']} generations"
            )

        try:
            save_performance_plot(
                title, PLOT_PUZZLE_ID, rows, run_info, RESULTS_DIR / file_name
            )
            print(f"  saved {RESULTS_DIR / file_name}")
        except ImportError:
            print("  The plot was not created: matplotlib is not installed "
                  "(pip install matplotlib).")

    write_csv(RESULTS_DIR / "generation_history.csv", HISTORY_COLUMNS, all_rows)
    print(f"  saved {RESULTS_DIR / 'generation_history.csv'}")


ORIGINAL_CREATE_NEXT_GENERATION = genetic.create_next_generation


@contextmanager
def temporary_changes(changes):
    saved = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, old_value in reversed(saved):
            setattr(module, name, old_value)


def roulette_selection(population, fitness_values, tournament_size=None):
    worst = max(fitness_values)
    weights = [worst - fitness + 1 for fitness in fitness_values]
    index = random.choices(range(len(population)), weights=weights, k=1)[0]
    return population[index]


def one_point_row_crossover(parent1, parent2):
    size = len(parent1)
    if size < 2:
        return genetic.copy_individual(parent1)
    cut = random.randint(1, size - 1)
    return ([row[:] for row in parent1[:cut]]
            + [row[:] for row in parent2[cut:]])


def inversion_mutation(individual):
    size = len(individual)
    if size < 2:
        return
    row = random.randrange(size)
    first, second = sorted(random.sample(range(size), 2))
    individual[row][first:second + 1] = individual[row][first:second + 1][::-1]


def make_mu_plus_lambda(puzzle):
    def create_next_generation(population, fitness_values):
        saved_elite_count = genetic.ELITE_COUNT
        genetic.ELITE_COUNT = 0
        try:
            children = ORIGINAL_CREATE_NEXT_GENERATION(population, fitness_values)
        finally:
            genetic.ELITE_COUNT = saved_elite_count

        children_fitness = [
            genetic.calculate_fitness(puzzle, child) for child in children
        ]
        pool = population + children
        pool_fitness = list(fitness_values) + children_fitness
        best_first = sorted(range(len(pool)), key=lambda index: pool_fitness[index])
        return [
            genetic.copy_individual(pool[index])
            for index in best_first[:len(population)]
        ]

    return create_next_generation

def no_local_search_targets(puzzle, population, weights=None):
    return []

def build_experiments(puzzle):
    return [
        {
            "title": "Experiment 1: Parent Selection",
            "algorithm": "Genetic",
            "why": "Roulette Wheel selection gives every individual a chance of being "
                   "selected according to its fitness, unlike Tournament Selection.",
            "settings": [
                ("Baseline", f"Tournament selection (size {genetic.TOURNAMENT_SIZE})", []),
                ("Alternative", "Roulette Wheel selection",
                 [(genetic, "tournament_selection", roulette_selection)]),
            ],
        },
        {
            "title": "Experiment 2: Crossover",
            "algorithm": "Genetic",
            "why": "The normal crossover chooses each row from a random parent. "
                   "One-point crossover takes rows before and after one cut from the two parents.",
            "settings": [
                ("Baseline", "Row-wise crossover", []),
                ("Alternative", "One-point crossover on rows",
                 [(genetic, "row_crossover", one_point_row_crossover)]),
            ],
        },
        {
            "title": "Experiment 3: Mutation",
            "algorithm": "Genetic",
            "why": "Swap mutation exchanges two cells in one row. Inversion mutation "
                   "reverses a section of one row.",
            "settings": [
                ("Baseline", "Swap mutation", []),
                ("Alternative", "Inversion mutation (inside one row)",
                 [(genetic, "swap_mutation", inversion_mutation)]),
            ],
        },
        {
            "title": "Experiment 4: Population Size",
            "algorithm": "Genetic",
            "why": "A larger population explores more candidates, but each generation "
                   "requires more fitness evaluations.",
            "settings": [
                ("Baseline", f"Population size {genetic.POPULATION_SIZE}", []),
                ("Alternative", "Population size 50",
                 [(genetic, "POPULATION_SIZE", 50)]),
                ("Alternative", "Population size 300",
                 [(genetic, "POPULATION_SIZE", 300)]),
            ],
        },
        {
            "title": "Experiment 5: Local Search (Memetic Algorithm)",
            "algorithm": "Memetic",
            "why": "Local search is the main difference between MA and GA. Disabling it "
                   "shows its effect while keeping the other settings unchanged.",
            "settings": [
                ("Baseline",
                 f"Local search ON (rate {memetic.LOCAL_SEARCH_RATE}, "
                 f"max {memetic.MAX_LOCAL_SEARCH_STEPS} steps)", []),
                ("Alternative", "Local search OFF (no children selected)",
                 [(memetic, "choose_local_search_targets", no_local_search_targets)]),
            ],
        },
        {
            "title": "Experiment 6: Survivors Selection and Elitism",
            "algorithm": "Genetic",
            "why": "This experiment compares keeping selected best individuals, using no "
                   "elitism, and selecting the best individuals from parents and children together.",
            "settings": [
                ("Baseline",
                 f"Generational replacement, elitism = {genetic.ELITE_COUNT}", []),
                ("Alternative", "Generational replacement, no elitism",
                 [(genetic, "ELITE_COUNT", 0)]),
                ("Alternative", "Elitist mu + lambda selection",
                 [(genetic, "create_next_generation", make_mu_plus_lambda(puzzle))]),
            ],
        },
    ]


def run_setting(puzzle, solver, changes):
    limit = (genetic, "MAX_GENERATIONS", EXPERIMENT_MAX_GENERATIONS)
    runs = []
    with temporary_changes([limit] + changes):
        for seed in get_seeds():
            runs.append(run_once(puzzle, solver, seed))
    return runs


RESULT_COLUMNS = [
    "Experiment", "Role", "Setting", "Algorithm", "Puzzle", "Seed",
    "Valid Solution", "Time (s)", "Generations", "Final Best Fitness",
    "Local Search Improvements",
]


def make_result_rows(experiment, role, setting, algorithm, puzzle_id, runs):
    rows = []
    for run in runs:
        statistics = run["statistics"]
        rows.append({
            "Experiment": experiment,
            "Role": role,
            "Setting": setting,
            "Algorithm": algorithm,
            "Puzzle": puzzle_id,
            "Seed": run["seed"],
            "Valid Solution": "yes" if run["valid"] else "no",
            "Time (s)": f"{run['time']:.4f}",
            "Generations": statistics.get("generations"),
            "Final Best Fitness": statistics.get("best_fitness"),
            "Local Search Improvements": statistics.get("local_search_improvements", ""),
        })
    return rows


def describe_comparison(baseline, alternative_name, alternative):
    sentence = (
        f"'{alternative_name}' reached a success rate of {alternative['success_rate']:.1f}% "
        f"(baseline {baseline['success_rate']:.1f}%), an average final best fitness of "
        f"{format_number(alternative['averages']['best_fitness'])} "
        f"(baseline {format_number(baseline['averages']['best_fitness'])}) "
        f"and an average time of {alternative['average_time']:.2f} s "
        f"(baseline {baseline['average_time']:.2f} s). "
    )

    if alternative["success_rate"] != baseline["success_rate"]:
        higher = alternative["success_rate"] > baseline["success_rate"]
        sentence += f"Its success rate was {'higher' if higher else 'lower'} than the baseline."
    else:
        base_best = baseline["averages"]["best_fitness"]
        alt_best = alternative["averages"]["best_fitness"]
        if base_best is None or alt_best is None or alt_best == base_best:
            sentence += "The success rate and the final best fitness were the same as the baseline."
        else:
            direction = "lower (better)" if alt_best < base_best else "higher (worse)"
            sentence += (
                f"The success rate was the same, but the final best fitness was {direction} "
                "than the baseline."
            )

    return sentence


def write_experiment_summary(path, puzzle_id, experiment_reports):
    lines = [
        "# Experiment summary",
        "",
        "All numbers come from real runs of `python benchmark.py --experiments`.",
        "",
        "## Common conditions",
        "",
        f"- Puzzle: `{puzzle_id}`",
        f"- Runs per setting: {BENCHMARK_RUNS}, with the fixed seeds {get_seeds()} "
        "(every setting uses the same seeds).",
        f"- Generation limit for every setting: {EXPERIMENT_MAX_GENERATIONS} generations "
        f"(only inside the experiments; the algorithms keep their default of "
        f"{genetic.MAX_GENERATIONS}).",
        "- One factor at a time: only the factor named in the experiment changes; "
        "every other setting keeps its default value.",
        f"- Default settings: population {genetic.POPULATION_SIZE}, "
        f"tournament size {genetic.TOURNAMENT_SIZE}, crossover rate {genetic.CROSSOVER_RATE}, "
        f"mutation rate {genetic.MUTATION_RATE}, elitism {genetic.ELITE_COUNT}, "
        f"local search rate {memetic.LOCAL_SEARCH_RATE}, "
        f"max local search steps {memetic.MAX_LOCAL_SEARCH_STEPS}.",
        "- Experiments 1, 2, 3, 4 and 6 use the Genetic Algorithm. Experiment 5 uses "
        "the Memetic Algorithm.",
        "- A run is a success only if `validate_solution()` accepts its grid.",
        "- A failure means no solution was found within the generation limit. "
        "It does NOT mean the puzzle is impossible.",
        "- Average generations and average final best fitness include failed runs. "
        "A failed run counts as the generation limit. Fitness: lower is better, 0 = solution.",
        "- Average time = total time of the runs / number of runs, including failed runs.",
        "- With only a few runs per setting, a difference is an observation from these "
        "runs, not proof that one setting is always better.",
        "",
    ]

    for report in experiment_reports:
        is_memetic = report["algorithm"] == "Memetic"
        headers = [
            "Setting", "Success Rate", "Avg Time (s)", "Avg Generations",
            "Avg Final Best Fitness",
        ]
        if is_memetic:
            headers.append("Avg Local Search Improvements")

        rows = []
        for role, description, summary in report["results"]:
            averages = summary["averages"]
            row = [
                f"{role}: {description}",
                f"{summary['success_rate']:.1f}%",
                f"{summary['average_time']:.4f}",
                format_number(averages["generations"]),
                format_number(averages["best_fitness"]),
            ]
            if is_memetic:
                row.append(format_number(averages["local_search_improvements"]))
            rows.append(row)

        lines += [
            f"## {report['title']}",
            "",
            f"Algorithm: {report['algorithm']}. {report['why']}",
            "",
        ]
        lines += format_table(headers, rows)
        lines.append("")

        baseline_summary = report["results"][0][2]
        for role, description, summary in report["results"][1:]:
            lines.append("- " + describe_comparison(baseline_summary, description, summary))
        if report["notes"]:
            lines += [""] + [f"Note: {note}" for note in report["notes"]]
        lines.append("")

    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


EXPERIMENT_NOTES = {
    "Experiment 1: Parent Selection": [],
    "Experiment 5: Local Search (Memetic Algorithm)": [
        "Local search is disabled by selecting no children for local improvement. "
        "With local search off, MA uses the same genetic operations as GA."
    ],
    "Experiment 6: Survivors Selection and Elitism": [
        "Mu + lambda evaluates the children again during survivor selection, so its "
        "generations perform more fitness evaluations than the other settings."
    ],
}


def run_experiments(puzzles):
    puzzle = find_puzzle(puzzles, EXPERIMENT_PUZZLE_ID)
    if puzzle is None:
        print(
            f"Experiments stopped: puzzle '{EXPERIMENT_PUZZLE_ID}' was not found in puzzles.json."
        )
        return 1

    solvers = {name: solver for name, solver, _, _ in ALGORITHMS}
    keys = {name: stats for name, _, _, stats in ALGORITHMS}

    print("KenKen comparison experiments (one factor at a time)")
    print(f"Puzzle: {EXPERIMENT_PUZZLE_ID} | seeds: {get_seeds()} | "
          f"generation limit: {EXPERIMENT_MAX_GENERATIONS}")

    all_rows = []
    reports = []
    baselines = {}

    for experiment in build_experiments(puzzle):
        title = experiment["title"]
        algorithm = experiment["algorithm"]
        print()
        print(title)
        results = []

        for role, description, changes in experiment["settings"]:
            if role == "Baseline" and algorithm in baselines:
                runs, first_title = baselines[algorithm]
                print(f"  {description}: results reused from {first_title}")
            else:
                print(f"  running: {description} ...", flush=True)
                runs = run_setting(puzzle, solvers[algorithm], changes)
                if role == "Baseline":
                    baselines[algorithm] = (runs, title)

            summary = summarize(runs, keys[algorithm])
            for run in summary["problems"]:
                print(f"  PROBLEM (seed {run['seed']}): {run['problem']}")

            all_rows += make_result_rows(
                title, role, description, algorithm, EXPERIMENT_PUZZLE_ID, runs
            )
            results.append((role, description, summary))
            print(
                f"    success {summary['success_rate']:.1f}%, "
                f"avg time {summary['average_time']:.2f} s"
            )

        reports.append({
            "title": title,
            "algorithm": algorithm,
            "why": experiment["why"],
            "results": results,
            "notes": EXPERIMENT_NOTES.get(title, []),
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(RESULTS_DIR / "experiment_results.csv", RESULT_COLUMNS, all_rows)
    write_experiment_summary(
        RESULTS_DIR / "experiment_summary.md", EXPERIMENT_PUZZLE_ID, reports
    )
    print()
    print(f"saved {RESULTS_DIR / 'experiment_results.csv'}")
    print(f"saved {RESULTS_DIR / 'experiment_summary.md'}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="KenKen benchmark. No option: main comparison + generation plots. "
                    "--experiments: comparison of algorithm settings."
    )
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="run the one-factor-at-a-time experiments instead",
    )
    arguments = parser.parse_args()

    try:
        puzzles = load_puzzles(PUZZLES_PATH)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Could not load the puzzles from {PUZZLES_PATH}: {error}")
        return 1

    for puzzle_id, puzzle in puzzles:
        puzzle_ok, puzzle_message = validate_puzzle(puzzle)
        if not puzzle_ok:
            print(f"Invalid puzzle '{puzzle_id}': {puzzle_message}")
            print("Benchmark stopped.")
            return 1

    if arguments.experiments:
        return run_experiments(puzzles)

    print_settings()

    statistic_keys = {name: keys for name, _, _, keys in ALGORITHMS}
    main_rows = []
    for puzzle_id, puzzle in puzzles:
        print()
        print(f"Puzzle {puzzle_id}:")
        all_runs = run_puzzle(puzzle)
        summaries = {
            name: summarize(runs, statistic_keys[name])
            for name, runs in all_runs.items()
        }
        print_puzzle_results(puzzle_id, puzzle, summaries)
        main_rows += make_main_rows(puzzle_id, summaries)

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(RESULTS_DIR / "benchmark_results.csv", MAIN_COLUMNS, main_rows)
    print()
    print(f"saved {RESULTS_DIR / 'benchmark_results.csv'}")

    run_generation_plots(puzzles)
    return 0


if __name__ == "__main__":
    sys.exit(main())
