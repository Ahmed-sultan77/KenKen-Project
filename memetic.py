import time

from models import SolverProgress, SolverResult
from validation import validate_puzzle, validate_solution


def solve_memetic(puzzle, on_progress=None):

    start_time = time.perf_counter()

    puzzle_ok, puzzle_message = validate_puzzle(puzzle)

    if not puzzle_ok:
        return SolverResult(
            solved=False,
            grid=None,
            elapsed_time=time.perf_counter() - start_time,
            statistics={},
            message=f"Invalid puzzle: {puzzle_message}"
        )

    solution_grid = None

    statistics = {
        "generations": 0,
        "best_fitness": None,
        "best_generation": None,
        "local_search_improvements": 0
    }

    def send_progress(event_type, message, grid=None, **details):

        if on_progress is None:
            return

        grid_copy = [row[:] for row in grid] if grid is not None else None

        progress = SolverProgress(
            event_type=event_type,
            message=message,
            grid=grid_copy,
            elapsed_time=time.perf_counter() - start_time,
            details=dict(details)
        )

        on_progress(progress)

    # ========== MEMETIC ALGORITHM LOGIC ==========
    # ==============================================

    pass

    solved = False
    final_grid = None

    if solution_grid is None:
        message = "No valid solution was found."

    else:
        solved, message = validate_solution(puzzle, solution_grid)

        if solved:
            final_grid = [row[:] for row in solution_grid]

            send_progress(
                "solution_found",
                "Solution found successfully.",
                final_grid
            )

    elapsed_time = time.perf_counter() - start_time

    return SolverResult(
        solved=solved,
        grid=final_grid,
        elapsed_time=elapsed_time,
        statistics=statistics,
        message=message
    )