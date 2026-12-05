import math
import time

from models import SolverProgress, SolverResult
from validation import cage_is_satisfied, validate_puzzle, validate_solution



def build_cage_lookup(puzzle):
    """Return a dictionary: cell (row, column) -> the Cage that contains it."""
    cage_of_cell = {}
    for cage in puzzle.cages:
        for row, column in cage.cells:
            cage_of_cell[(row, column)] = cage
    return cage_of_cell


def cage_can_still_work(cage, grid, size):
    """Partial pruning: return False only if the cage can NO LONGER be satisfied.

    The cage may be partly filled (empty cells are None in the grid).
    These checks are "necessary conditions": when one of them fails the cage
    is really impossible, so we never cut a branch that contains a solution.

    Note: the same number MAY appear twice inside a cage. Only row and column
    uniqueness is checked elsewhere (in get_candidates).
    """
    values = [
        grid[row][column]
        for row, column in cage.cells
        if grid[row][column] is not None
    ]
    remaining = len(cage.cells) - len(values)

    # Cage is full: use the shared helper from validation.py (no copied arithmetic)
    if remaining == 0:
        return cage_is_satisfied(cage.operation, cage.target, values)

    if cage.operation == "+":
        # Remaining cells add at least 1 each and at most `size` each
        smallest_total = sum(values) + remaining * 1
        largest_total = sum(values) + remaining * size
        return smallest_total <= cage.target <= largest_total

    if cage.operation == "*":
        product = math.prod(values)
        # The target must be divisible by the product we already have,
        # and the remaining cells must be able to make the missing factor.
        if cage.target % product != 0:
            return False
        return cage.target // product <= size ** remaining

    # "-" and "/" cages have exactly two cells. If one is filled, there must be
    # at least one partner value (1..size) that completes the cage.
    if remaining == 1:
        for partner in range(1, size + 1):
            if cage_is_satisfied(cage.operation, cage.target, values + [partner]):
                return True
        return False

    return True  # nothing is filled yet, nothing to check


def get_candidates(grid, row, column, cage, size):
    """Return all values (1..size) that can be placed in this empty cell now.

    A value is a candidate when:
      1. it is not already used in the same row,
      2. it is not already used in the same column,
      3. the cage of the cell can still work after placing it.
    """
    used_in_row = set(grid[row])
    used_in_column = {grid[r][column] for r in range(size)}

    candidates = []
    for value in range(1, size + 1):
        if value in used_in_row or value in used_in_column:
            continue

        grid[row][column] = value                      # try the value temporarily
        cage_ok = cage_can_still_work(cage, grid, size)
        grid[row][column] = None                       # undo the temporary try

        if cage_ok:
            candidates.append(value)

    return candidates


def choose_next_cell(grid, cage_of_cell, size):
    """MRV (Minimum Remaining Values): choose the empty cell with the fewest candidates.

    Returns (row, column, candidates), or None if the grid has no empty cell.
    If two cells have the same number of candidates, the first one
    (top-to-bottom, left-to-right) is used, so the result is always the same.
    """
    best = None

    for row in range(size):
        for column in range(size):
            if grid[row][column] is not None:
                continue

            candidates = get_candidates(
                grid, row, column, cage_of_cell[(row, column)], size
            )

            if best is None or len(candidates) < len(best[2]):
                best = (row, column, candidates)

            if not candidates:
                return best  # a cell with no value = dead end, nothing can be fewer

    return best


# Main solver

def solve_backtracking(puzzle, on_progress=None):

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
        "nodes": 0,
        "backtracks": 0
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

    # ========== BackTracking ALGORITHM LOGIC 

    size = puzzle.size
    grid = [[None] * size for _ in range(size)] 
    cage_of_cell = build_cage_lookup(puzzle)

    def search(filled_cells):
        """Fill the grid recursively. Return True when the grid is complete.

        statistics["nodes"]      = number of values placed in the grid
        statistics["backtracks"] = number of placed values that were removed again
        """
        chosen = choose_next_cell(grid, cage_of_cell, size)

        if chosen is None:
            return True  

        row, column, candidates = chosen

        if not candidates:
            # Dead end: this cell has no valid value, so the caller must go back
            send_progress(
                "conflict",
                f"Cell ({row}, {column}) has no valid value.",
                grid,
                row=row, column=column, depth=filled_cells
            )
            return False

        for value in candidates:
            grid[row][column] = value
            statistics["nodes"] += 1
            send_progress(
                "assign",
                f"Place {value} in cell ({row}, {column}).",
                grid,
                row=row, column=column, value=value, depth=filled_cells + 1
            )

            if search(filled_cells + 1):
                return True

            # The choice led to a dead end: remove it (backtrack)
            grid[row][column] = None
            statistics["backtracks"] += 1
            send_progress(
                "backtrack",
                f"Remove {value} from cell ({row}, {column}).",
                grid,
                row=row, column=column, value=value, depth=filled_cells
            )

        return False

    if search(0):
        solution_grid = [row[:] for row in grid]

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