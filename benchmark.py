import json
import random
import sys
from pathlib import Path

import genetic
import memetic
from backtracking import solve_backtracking
from genetic import solve_genetic
from memetic import solve_memetic
from models import Cage, Puzzle
from validation import validate_puzzle, validate_solution


# Settings

BENCHMARK_RUNS = 3    # how many times every algorithm solves every puzzle
BASE_SEED = 2024      # run 1 uses seed 2024, run 2 uses 2025, run 3 uses 2026, ...

# The path is built from the location of this file, so the program works
# from any current directory.
PUZZLES_PATH = Path(__file__).resolve().parent / "data" / "puzzles.json"

# (name, solver function, uses randomness?, statistics to average)
ALGORITHMS = [
    ("Backtracking", solve_backtracking, False, ("nodes", "backtracks")),
    ("Genetic", solve_genetic, True, ("generations", "best_fitness")),
    ("Memetic", solve_memetic, True,
     ("generations", "best_fitness", "local_search_improvements")),
]


# Loading the puzzles

def load_puzzles(path):
    """Read puzzles.json and return a list of (puzzle_id, Puzzle) in file order."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    puzzles = []
    for puzzle_data in data["puzzles"]:
        cages = [
            Cage(
                target=cage_data["target"],
                operation=cage_data["operation"],
                cells=[tuple(cell) for cell in cage_data["cells"]],  # JSON lists -> tuples
            )
            for cage_data in puzzle_data["cages"]
        ]
        puzzles.append((puzzle_data["id"], Puzzle(size=puzzle_data["size"], cages=cages)))
    return puzzles


# Running the algorithms

def run_once(puzzle, solver, seed):
    """Run one algorithm once and check its answer independently.

    seed is None for Backtracking (it is deterministic). For GA and MA the global
    random generator is seeded here, never inside the algorithm files.
    """
    if seed is not None:
        random.seed(seed)

    result = solver(puzzle, on_progress=None)   # no callback: only the algorithm is timed

    valid = False
    problem = None
    if result.solved:
        if result.grid is None:
            problem = "the algorithm reported success but returned no grid"
        else:
            # Do not trust the solved flag: check the grid again
            is_valid, message = validate_solution(puzzle, result.grid)
            if is_valid:
                valid = True
            else:
                problem = f"the algorithm reported success but the grid is invalid: {message}"

    return {
        "seed": seed,
        "valid": valid,
        "time": result.elapsed_time,     # measured inside the algorithm (perf_counter)
        "statistics": result.statistics,
        "problem": problem,
    }


def run_puzzle(puzzle):
    """Run all algorithms BENCHMARK_RUNS times on one puzzle.

    Returns {algorithm name: list of run records}.
    GA and MA use the same seed for the same run number.
    """
    all_runs = {}
    for name, solver, uses_randomness, _ in ALGORITHMS:
        print(f"  running {name} ({BENCHMARK_RUNS} runs) ...", flush=True)
        runs = []
        for run_number in range(BENCHMARK_RUNS):
            seed = BASE_SEED + run_number if uses_randomness else None
            runs.append(run_once(puzzle, solver, seed))
        all_runs[name] = runs
    return all_runs


# Calculating the averages

def average(values):
    """Average of the numbers in values, or None if there is no number."""
    numbers = [
        value for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(numbers) / len(numbers) if numbers else None


def summarize(runs, statistic_keys):
    """Turn the run records of one algorithm on one puzzle into the final numbers."""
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
            # .get() because a result may not contain every key
            key: average(run["statistics"].get(key) for run in runs)
            for key in statistic_keys
        },
        "problems": [run for run in runs if run["problem"] is not None],
    }


# Printing the results

def format_table(headers, rows):
    """Return the lines of a simple table (Markdown style, easy to copy to the report)."""
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]

    def format_row(cells):
        formatted = [cells[0].ljust(widths[0])]
        formatted += [cells[i].rjust(widths[i]) for i in range(1, len(cells))]
        return "| " + " | ".join(formatted) + " |"

    separator = ["-" * widths[0]] + ["-" * (width - 1) + ":" for width in widths[1:]]
    return [format_row(headers), "| " + " | ".join(separator) + " |"] + [
        format_row(row) for row in rows
    ]


def format_number(value):
    return "n/a" if value is None else f"{value:.2f}"


def print_puzzle_results(puzzle_id, puzzle, summaries):
    """Print the comparison table and the specialised statistics of one puzzle."""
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

    # Comparison sentences (speed and success rate are reported separately)
    fastest = min(summaries, key=lambda name: summaries[name]["average_time"])
    best_rate = max(summary["success_rate"] for summary in summaries.values())
    best_names = [n for n, s in summaries.items() if s["success_rate"] == best_rate]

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
        text = ", ".join(
            f"{key} = {format_number(value)}" for key, value in summary["averages"].items()
        )
        print(f"  {name:<13}: {text}")

    for name, summary in summaries.items():
        for run in summary["problems"]:
            print(f"  PROBLEM - {name} (seed {run['seed']}): {run['problem']}")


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


# Main

def main():
    try:
        puzzles = load_puzzles(PUZZLES_PATH)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Could not load the puzzles from {PUZZLES_PATH}: {error}")
        return 1

    # Check every puzzle before starting the benchmark
    for puzzle_id, puzzle in puzzles:
        puzzle_ok, puzzle_message = validate_puzzle(puzzle)
        if not puzzle_ok:
            print(f"Invalid puzzle '{puzzle_id}': {puzzle_message}")
            print("Benchmark stopped.")
            return 1

    print_settings()

    statistic_keys = {name: keys for name, _, _, keys in ALGORITHMS}
    for puzzle_id, puzzle in puzzles:
        print()
        print(f"Puzzle {puzzle_id}:")
        all_runs = run_puzzle(puzzle)
        summaries = {
            name: summarize(runs, statistic_keys[name]) for name, runs in all_runs.items()
        }
        print_puzzle_results(puzzle_id, puzzle, summaries)

    return 0


if __name__ == "__main__":
    sys.exit(main())