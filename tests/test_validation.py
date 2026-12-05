import json
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_STR)

from models import Cage, Puzzle
from validation import cage_is_satisfied, validate_puzzle, validate_solution

PUZZLES_PATH = PROJECT_ROOT / "data" / "puzzles.json"


REFERENCE_SOLUTIONS = {
    "kenken_4x4_easy": [
        [2, 4, 1, 3],
        [4, 2, 3, 1],
        [3, 1, 2, 4],
        [1, 3, 4, 2],
    ],
    "kenken_4x4_medium": [
        [4, 3, 2, 1],
        [1, 4, 3, 2],
        [3, 2, 1, 4],
        [2, 1, 4, 3],
    ],
    "kenken_6x6_project_example": [
        [5, 6, 3, 4, 1, 2],
        [6, 1, 4, 5, 2, 3],
        [4, 5, 2, 3, 6, 1],
        [3, 4, 1, 2, 5, 6],
        [2, 3, 6, 1, 4, 5],
        [1, 2, 5, 6, 3, 4],
    ],
    "kenken_6x6_hard": [
        [5, 1, 4, 3, 2, 6],
        [2, 5, 3, 6, 1, 4],
        [6, 3, 2, 1, 4, 5],
        [1, 2, 6, 4, 5, 3],
        [4, 6, 1, 5, 3, 2],
        [3, 4, 5, 2, 6, 1],
    ],
}


def load_puzzles_from_json():
    """Load the project's ready puzzles and convert them to model objects."""
    with PUZZLES_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    puzzles = {}
    for puzzle_data in data["puzzles"]:
        cages = [
            Cage(
                target=cage_data["target"],
                operation=cage_data["operation"],
                cells=[tuple(cell) for cell in cage_data["cells"]],
            )
            for cage_data in puzzle_data["cages"]
        ]
        puzzles[puzzle_data["id"]] = Puzzle(size=puzzle_data["size"], cages=cages)
    return puzzles


def make_valid_puzzle():
    return Puzzle(
        size=3,
        cages=[
            Cage(3, "+", [(0, 0), (0, 1)]),
            Cage(2, "-", [(0, 2), (1, 2)]),
            Cage(6, "*", [(1, 0), (2, 0)]),
            Cage(3, "+", [(1, 1)]),
            Cage(2, "/", [(2, 1), (2, 2)]),
        ],
    )


def make_valid_grid():
    return [
        [1, 2, 3],
        [2, 3, 1],
        [3, 1, 2],
    ]


def make_two_by_two_puzzle(operation, target):
    return Puzzle(
        size=2,
        cages=[
            Cage(target, operation, [(0, 0), (0, 1), (1, 0)]),
            Cage(1, "+", [(1, 1)]),
        ],
    )


def make_valid_2x2_puzzle():
    """Return a valid 2x2 puzzle with one two-cell cage and two single cells."""
    return Puzzle(
        size=2,
        cages=[
            Cage(3, "+", [(0, 0), (0, 1)]),
            Cage(1, "+", [(1, 0)]),
            Cage(2, "+", [(1, 1)]),
        ],
    )


def make_single_cell_puzzle(target=1):
    """Return a 2x2 puzzle made entirely of single-cell cages."""
    return Puzzle(
        size=2,
        cages=[
            Cage(target, "+", [(0, 0)]),
            Cage(target, "+", [(0, 1)]),
            Cage(target, "+", [(1, 0)]),
            Cage(target, "+", [(1, 1)]),
        ],
    )


class ValidationTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready_puzzles = load_puzzles_from_json()

    def assertPuzzleValid(self, puzzle):
        is_valid, message = validate_puzzle(puzzle)
        self.assertTrue(is_valid, f"Expected a valid puzzle, got: {message}")
        self.assertIsInstance(message, str)

    def assertPuzzleInvalid(self, puzzle, keyword=None):
        is_valid, message = validate_puzzle(puzzle)
        self.assertFalse(is_valid, "Expected the puzzle to be rejected.")
        self.assertIsInstance(message, str)
        self.assertTrue(message)
        if keyword is not None:
            self.assertIn(keyword.lower(), message.lower())

    def assertSolutionValid(self, puzzle, grid):
        is_valid, message = validate_solution(puzzle, grid)
        self.assertTrue(is_valid, f"Expected a valid solution, got: {message}")
        self.assertIsInstance(message, str)

    def assertSolutionInvalid(self, puzzle, grid, keyword=None):
        is_valid, message = validate_solution(puzzle, grid)
        self.assertFalse(is_valid, "Expected the solution to be rejected.")
        self.assertIsInstance(message, str)
        self.assertTrue(message)
        if keyword is not None:
            self.assertIn(keyword.lower(), message.lower())


class TestValidatePuzzleAccepts(ValidationTestCase):

    def test_accepts_simple_valid_puzzle(self):
        self.assertPuzzleValid(make_valid_puzzle())

    def test_accepts_valid_2x2_puzzle(self):
        self.assertPuzzleValid(make_valid_2x2_puzzle())

    def test_accepts_all_four_puzzles_from_json(self):
        self.assertEqual(
            sorted(self.ready_puzzles),
            sorted(REFERENCE_SOLUTIONS),
            "puzzles.json must contain exactly the four agreed puzzles.",
        )
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                self.assertPuzzleValid(puzzle)

    def test_accepts_all_four_operations(self):
        puzzle = make_valid_puzzle()
        operations = {cage.operation for cage in puzzle.cages}
        self.assertEqual(operations, {"+", "-", "*", "/"})
        self.assertPuzzleValid(puzzle)

    def test_accepts_single_cell_cage_with_addition(self):
        puzzle = make_valid_puzzle()
        self.assertEqual(len(puzzle.cages[3].cells), 1)
        self.assertPuzzleValid(puzzle)

    def test_accepts_single_cell_target_equal_to_grid_size(self):
        puzzle = make_valid_puzzle()
        self.assertEqual(puzzle.cages[3].target, puzzle.size)
        self.assertPuzzleValid(puzzle)

    def test_accepts_cells_on_grid_borders(self):
        puzzle = make_valid_puzzle()
        positions = [cell for cage in puzzle.cages for cell in cage.cells]
        self.assertIn((0, 0), positions)
        self.assertIn((2, 2), positions)
        self.assertPuzzleValid(puzzle)

    def test_accepts_connected_l_shaped_cage(self):
        puzzle = Puzzle(
            2,
            [
                Cage(5, "+", [(0, 0), (0, 1), (1, 0)]),
                Cage(1, "+", [(1, 1)]),
            ],
        )
        self.assertPuzzleValid(puzzle)


class TestValidatePuzzleRejects(ValidationTestCase):

    def test_rejects_diagonally_touching_but_disconnected_cages(self):
        puzzle = Puzzle(
            2,
            [
                Cage(2, "+", [(0, 0), (1, 1)]),
                Cage(2, "+", [(0, 1), (1, 0)]),
            ],
        )
        self.assertPuzzleInvalid(puzzle, "connected")

    def test_rejects_value_that_is_not_a_puzzle(self):
        for bad_value in (None, "puzzle", 5, {"size": 3, "cages": []}):
            with self.subTest(value=bad_value):
                self.assertPuzzleInvalid(bad_value, "Puzzle object")

    def test_rejects_zero_or_negative_size(self):
        for bad_size in (0, -1, -4):
            with self.subTest(size=bad_size):
                puzzle = make_valid_puzzle()
                puzzle.size = bad_size
                self.assertPuzzleInvalid(puzzle, "size")

    def test_rejects_boolean_size(self):
        puzzle = make_valid_puzzle()
        puzzle.size = True
        self.assertPuzzleInvalid(puzzle, "size")

    def test_rejects_puzzle_without_cages(self):
        for bad_cages in ([], None):
            with self.subTest(cages=bad_cages):
                puzzle = make_valid_puzzle()
                puzzle.cages = bad_cages
                self.assertPuzzleInvalid(puzzle, "cage")

    def test_rejects_cage_that_is_not_a_cage_object(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[0] = {"target": 3, "operation": "+", "cells": [(0, 0)]}
        self.assertPuzzleInvalid(puzzle, "Cage object")

    def test_rejects_zero_or_negative_target(self):
        for bad_target in (0, -3):
            with self.subTest(target=bad_target):
                puzzle = make_valid_puzzle()
                puzzle.cages[0].target = bad_target
                self.assertPuzzleInvalid(puzzle, "target")

    def test_rejects_boolean_target(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[0].target = True
        self.assertPuzzleInvalid(puzzle, "target")

    def test_rejects_unknown_operation(self):
        for bad_operation in ("%", "x", "", None):
            with self.subTest(operation=bad_operation):
                puzzle = make_valid_puzzle()
                puzzle.cages[0].operation = bad_operation
                self.assertPuzzleInvalid(puzzle, "operation")

    def test_rejects_empty_cage(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[0].cells = []
        self.assertPuzzleInvalid(puzzle, "at least one cell")

    def test_rejects_subtraction_cage_with_three_cells(self):
        self.assertPuzzleInvalid(make_two_by_two_puzzle("-", 1), "exactly 2")

    def test_rejects_division_cage_with_three_cells(self):
        self.assertPuzzleInvalid(make_two_by_two_puzzle("/", 2), "exactly 2")

    def test_rejects_subtraction_and_division_with_one_cell(self):
        for operation in ("-", "/"):
            with self.subTest(operation=operation):
                puzzle = make_valid_puzzle()
                puzzle.cages[3].operation = operation
                self.assertPuzzleInvalid(puzzle, "single-cell")

    def test_rejects_malformed_coordinates(self):
        bad_cells = [
            (0,),
            (0, 1, 2),
            ("a", 1),
            (0.5, 1),
            (True, 1),
            "01",
        ]
        for bad_cell in bad_cells:
            with self.subTest(cell=bad_cell):
                puzzle = make_valid_puzzle()
                puzzle.cages[0].cells = [(0, 0), bad_cell]
                self.assertPuzzleInvalid(puzzle, "two integers")

    def test_rejects_coordinates_outside_the_grid(self):
        for bad_cell in ((0, 3), (3, 1), (-1, 1)):
            with self.subTest(cell=bad_cell):
                puzzle = make_valid_puzzle()
                puzzle.cages[0].cells = [(0, 0), bad_cell]
                self.assertPuzzleInvalid(puzzle, "outside")

    def test_rejects_duplicate_cell_inside_same_cage(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[0].cells = [(0, 0), (0, 0)]
        self.assertPuzzleInvalid(puzzle, "more than once")

    def test_rejects_cell_shared_by_two_cages(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[2].cells = [(1, 0), (0, 1)]
        self.assertPuzzleInvalid(puzzle, "more than one cage")

    def test_rejects_cell_not_covered_by_any_cage(self):
        puzzle = make_valid_puzzle()
        puzzle.cages.pop()
        self.assertPuzzleInvalid(puzzle, "not covered")

    def test_rejects_single_cell_cage_with_non_addition_operation(self):
        for operation in ("-", "*", "/"):
            with self.subTest(operation=operation):
                puzzle = make_valid_puzzle()
                puzzle.cages[3].operation = operation
                self.assertPuzzleInvalid(puzzle, "single-cell")

    def test_rejects_single_cell_target_larger_than_grid_size(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[3].target = puzzle.size + 1
        self.assertPuzzleInvalid(puzzle, "single-cell")


class TestValidateSolutionAccepts(ValidationTestCase):

    def check_reference_solution(self, puzzle_id):
        puzzle = self.ready_puzzles[puzzle_id]
        grid = [row[:] for row in REFERENCE_SOLUTIONS[puzzle_id]]
        self.assertSolutionValid(puzzle, grid)

    def test_accepts_4x4_easy_reference_solution(self):
        self.check_reference_solution("kenken_4x4_easy")

    def test_accepts_4x4_medium_reference_solution(self):
        self.check_reference_solution("kenken_4x4_medium")

    def test_accepts_6x6_project_example_reference_solution(self):
        self.check_reference_solution("kenken_6x6_project_example")

    def test_accepts_6x6_hard_reference_solution(self):
        self.check_reference_solution("kenken_6x6_hard")

    def test_accepts_solution_of_simple_puzzle(self):
        self.assertSolutionValid(make_valid_puzzle(), make_valid_grid())

    def test_accepts_solution_with_satisfied_single_cell_cages(self):
        puzzle = Puzzle(
            size=2,
            cages=[
                Cage(1, "+", [(0, 0)]),
                Cage(2, "+", [(0, 1)]),
                Cage(2, "+", [(1, 0)]),
                Cage(1, "+", [(1, 1)]),
            ],
        )

        grid = [
            [1, 2],
            [2, 1],
        ]

        self.assertSolutionValid(puzzle, grid)


class TestValidateSolutionRejects(ValidationTestCase):

    def test_rejects_invalid_puzzle(self):
        puzzle = make_valid_puzzle()
        puzzle.cages.pop()
        self.assertSolutionInvalid(puzzle, make_valid_grid(), "invalid puzzle")

    def test_rejects_value_that_is_not_a_puzzle(self):
        self.assertSolutionInvalid(None, make_valid_grid(), "invalid puzzle")

    def test_rejects_grid_that_is_not_a_list(self):
        puzzle = make_valid_puzzle()
        bad_grids = (None, "123", 5, tuple(make_valid_grid()))
        for bad_grid in bad_grids:
            with self.subTest(grid=bad_grid):
                self.assertSolutionInvalid(puzzle, bad_grid, "rows")

    def test_rejects_wrong_number_of_rows(self):
        puzzle = make_valid_puzzle()
        too_few = make_valid_grid()[:2]
        too_many = make_valid_grid() + [[1, 2, 3]]
        for bad_grid in (too_few, too_many):
            with self.subTest(rows=len(bad_grid)):
                self.assertSolutionInvalid(puzzle, bad_grid, "rows")

    def test_rejects_row_with_wrong_length(self):
        puzzle = make_valid_puzzle()
        too_short = make_valid_grid()
        too_short[0] = [1, 2]
        too_long = make_valid_grid()
        too_long[0] = [1, 2, 3, 1]
        for bad_grid in (too_short, too_long):
            with self.subTest(row=bad_grid[0]):
                self.assertSolutionInvalid(puzzle, bad_grid, "row 0")

    def test_rejects_empty_cell(self):
        grid = make_valid_grid()
        grid[1][1] = None
        self.assertSolutionInvalid(make_valid_puzzle(), grid, "empty")

    def test_rejects_values_that_are_not_integers(self):
        for bad_value in (True, False, 2.0, "2"):
            with self.subTest(value=bad_value):
                grid = make_valid_grid()
                grid[0][0] = bad_value
                self.assertSolutionInvalid(
                    make_valid_puzzle(), grid, "not an integer"
                )

    def test_rejects_value_smaller_than_one(self):
        for bad_value in (0, -1):
            with self.subTest(value=bad_value):
                grid = make_valid_grid()
                grid[0][0] = bad_value
                self.assertSolutionInvalid(
                    make_valid_puzzle(), grid, "from 1 to"
                )

    def test_rejects_value_larger_than_grid_size(self):
        for bad_value in (4, 10):
            with self.subTest(value=bad_value):
                grid = make_valid_grid()
                grid[0][0] = bad_value
                self.assertSolutionInvalid(
                    make_valid_puzzle(), grid, "from 1 to"
                )

    def test_rejects_repeated_number_in_row(self):
        grid = make_valid_grid()
        grid[0] = [1, 1, 3]
        self.assertSolutionInvalid(make_valid_puzzle(), grid, "row 0")

    def test_rejects_repeated_number_in_column(self):
        grid = [
            [1, 2, 3],
            [1, 3, 2],
            [2, 1, 3],
        ]
        self.assertSolutionInvalid(make_valid_puzzle(), grid, "column 0")

    def test_rejects_valid_latin_square_that_breaks_a_cage(self):
        grid = [
            [2, 3, 1],
            [1, 2, 3],
            [3, 1, 2],
        ]
        self.assertSolutionInvalid(make_valid_puzzle(), grid, "not satisfied")

    def test_rejects_wrong_value_in_single_cell_cage(self):
        grid = [[2, 1], [1, 2]]
        self.assertSolutionInvalid(make_single_cell_puzzle(1), grid, "cage 1")


class TestCageIsSatisfied(ValidationTestCase):

    def assertSatisfied(self, operation, target, values):
        self.assertIs(cage_is_satisfied(operation, target, values), True)

    def assertNotSatisfied(self, operation, target, values):
        self.assertIs(cage_is_satisfied(operation, target, values), False)

    def test_addition_correct(self):
        self.assertSatisfied("+", 6, [1, 2, 3])

    def test_addition_wrong(self):
        self.assertNotSatisfied("+", 7, [1, 2, 3])

    def test_addition_with_one_value(self):
        self.assertSatisfied("+", 3, [3])
        self.assertNotSatisfied("+", 3, [2])

    def test_multiplication_correct(self):
        self.assertSatisfied("*", 24, [2, 3, 4])

    def test_multiplication_wrong(self):
        self.assertNotSatisfied("*", 25, [2, 3, 4])

    def test_subtraction_correct_in_both_orders(self):
        self.assertSatisfied("-", 3, [5, 2])
        self.assertSatisfied("-", 3, [2, 5])

    def test_subtraction_wrong(self):
        self.assertNotSatisfied("-", 2, [5, 2])

    def test_subtraction_needs_exactly_two_values(self):
        self.assertNotSatisfied("-", 2, [1, 3, 2])
        self.assertNotSatisfied("-", 5, [5])

    def test_division_correct_in_both_orders(self):
        self.assertSatisfied("/", 2, [6, 3])
        self.assertSatisfied("/", 2, [3, 6])

    def test_division_with_equal_values(self):
        self.assertSatisfied("/", 1, [4, 4])

    def test_division_wrong(self):
        self.assertNotSatisfied("/", 3, [6, 3])

    def test_division_with_remainder_is_rejected(self):
        self.assertNotSatisfied("/", 3, [7, 2])

    def test_division_by_zero_is_rejected_without_crashing(self):
        self.assertNotSatisfied("/", 5, [5, 0])
        self.assertNotSatisfied("/", 1, [0, 0])

    def test_division_needs_exactly_two_values(self):
        self.assertNotSatisfied("/", 2, [8, 4, 2])
        self.assertNotSatisfied("/", 4, [4])

    def test_unknown_operation_returns_false(self):
        for operation in ("%", "^", "", None):
            with self.subTest(operation=operation):
                self.assertNotSatisfied(operation, 6, [2, 3])

    def test_rejects_invalid_targets_and_values(self):
        self.assertNotSatisfied("+", True, [1])
        self.assertNotSatisfied("+", 0, [1])
        self.assertNotSatisfied("+", -2, [1])
        self.assertNotSatisfied("+", 1, [True])
        self.assertNotSatisfied("+", 1, [])
        self.assertNotSatisfied("+", 1, None)


if __name__ == "__main__":
    unittest.main()