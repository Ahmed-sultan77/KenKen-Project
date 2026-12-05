import math
from collections import deque
from typing import Any, Iterable, List, Optional, Tuple

from models import Cage, Puzzle

ALLOWED_OPERATIONS = ("+", "-", "*", "/")


def _is_int(value: Any) -> bool:
    """Return True for real integers (True/False are not accepted)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _are_cells_connected(cells: Iterable[Tuple[int, int]]) -> bool:
    """Check whether cells are connected using up/down/left/right moves."""
    cell_set = set(cells)
    if not cell_set:
        return False

    start = next(iter(cell_set))
    visited = {start}
    queue = deque([start])

    while queue:
        row, column = queue.popleft()
        neighbors = (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        )

        for neighbor in neighbors:
            if neighbor in cell_set and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return len(visited) == len(cell_set)


def cage_is_satisfied(operation: str, target: int, values: List[int]) -> bool:
    """Check the numbers of one cage against its operation and target.

    Public helper: also usable by the algorithms (e.g. for fitness).
    The values must be plain ints (no None).
    """
    if not _is_int(target) or target <= 0:
        return False

    if not isinstance(values, (list, tuple)) or not values:
        return False

    if any(not _is_int(value) for value in values):
        return False

    if operation == "+":
        return sum(values) == target
    if operation == "*":
        return math.prod(values) == target
    if operation == "-":
        # Subtraction uses exactly two cells: absolute difference
        return len(values) == 2 and abs(values[0] - values[1]) == target
    if operation == "/":
        # Division uses exactly two cells: bigger / smaller, no remainder
        if len(values) != 2:
            return False
        bigger = max(values)
        smaller = min(values)
        return smaller > 0 and bigger % smaller == 0 and bigger // smaller == target
    return False


def validate_puzzle(puzzle: Puzzle) -> Tuple[bool, str]:
    """Check that the puzzle data is valid before running any algorithm."""
    if not isinstance(puzzle, Puzzle):
        return False, "Puzzle must be a Puzzle object."

    size = puzzle.size
    if not _is_int(size) or size <= 0:
        return False, "Puzzle size must be a positive integer."

    if not isinstance(puzzle.cages, list) or len(puzzle.cages) == 0:
        return False, "Puzzle must contain at least one cage."

    used_cells = set()  # Every cell already assigned to a cage

    for number, cage in enumerate(puzzle.cages, start=1):
        if not isinstance(cage, Cage):
            return False, f"Cage {number} is not a Cage object."

        if not _is_int(cage.target) or cage.target <= 0:
            return False, f"Cage {number}: target must be a positive integer."

        if cage.operation not in ALLOWED_OPERATIONS:
            return False, f"Cage {number}: operation must be one of +, -, *, /."

        if not isinstance(cage.cells, (list, tuple)) or len(cage.cells) == 0:
            return False, f"Cage {number}: cage must contain at least one cell."

        # Single-cell cages must use addition
        if len(cage.cells) == 1:
            if cage.operation != "+":
                return False, (
                    f"Cage {number}: a single-cell cage must use '+' operation."
                )

            if cage.target > size:
                return False, (
                    f"Cage {number}: single-cell target must not exceed grid size."
                )

        # Usual KenKen rule: subtraction and division use two cells
        if cage.operation in ("-", "/") and len(cage.cells) != 2:
            return False, (
                f"Cage {number}: a '{cage.operation}' cage must have exactly 2 cells."
            )

        cells_in_this_cage = set()
        for cell in cage.cells:
            if (
                not isinstance(cell, (tuple, list))
                or len(cell) != 2
                or not _is_int(cell[0])
                or not _is_int(cell[1])
            ):
                return False, (
                    f"Cage {number}: cell {cell} must be (row, column) with two integers."
                )

            row, column = cell[0], cell[1]
            if not (0 <= row < size and 0 <= column < size):
                return False, (
                    f"Cage {number}: cell ({row}, {column}) is outside the {size}x{size} grid."
                )

            position = (row, column)
            if position in cells_in_this_cage:
                return False, f"Cage {number}: cell {position} appears more than once."
            if position in used_cells:
                return False, f"Cell {position} belongs to more than one cage."

            cells_in_this_cage.add(position)
            used_cells.add(position)

        if not _are_cells_connected(cells_in_this_cage):
            return False, (
                f"Cage {number}: cells must be connected horizontally or vertically."
            )

    # Every cell of the N x N grid must belong to a cage
    for row in range(size):
        for column in range(size):
            if (row, column) not in used_cells:
                return False, f"Cell ({row}, {column}) is not covered by any cage."

    return True, "Puzzle is valid."


def validate_solution(
    puzzle: Puzzle, grid: List[List[Optional[int]]]
) -> Tuple[bool, str]:
    """Check that the grid is a complete and correct solution of the puzzle."""
    puzzle_ok, puzzle_message = validate_puzzle(puzzle)
    if not puzzle_ok:
        return False, f"Invalid puzzle: {puzzle_message}"

    size = puzzle.size

    # 1. Grid shape must be N x N
    if not isinstance(grid, list) or len(grid) != size:
        return False, f"Grid must have exactly {size} rows."
    for row_index, row in enumerate(grid):
        if not isinstance(row, list) or len(row) != size:
            return False, f"Row {row_index} must have exactly {size} cells."

    # 2. Every cell must hold an integer from 1 to N
    for row_index in range(size):
        for column_index in range(size):
            value = grid[row_index][column_index]
            if value is None:
                return False, f"Cell ({row_index}, {column_index}) is empty."
            if not _is_int(value):
                return False, f"Cell ({row_index}, {column_index}) is not an integer."
            if value < 1 or value > size:
                return False, (
                    f"Cell ({row_index}, {column_index}) has value {value}, "
                    f"but values must be from 1 to {size}."
                )

    # 3. No repeated numbers in any row
    for row_index in range(size):
        if len(set(grid[row_index])) != size:
            return False, f"Row {row_index} contains repeated numbers."

    # 4. No repeated numbers in any column
    for column_index in range(size):
        column_values = [grid[row_index][column_index] for row_index in range(size)]
        if len(set(column_values)) != size:
            return False, f"Column {column_index} contains repeated numbers."

    # 5. Every cage must satisfy its operation and target
    for number, cage in enumerate(puzzle.cages, start=1):
        values = [grid[row][column] for row, column in cage.cells]
        if not cage_is_satisfied(cage.operation, cage.target, values):
            return False, (
                f"Cage {number} ({cage.target}{cage.operation}) is not satisfied: "
                f"its values are {values}."
            )

    return True, "Solution is valid."