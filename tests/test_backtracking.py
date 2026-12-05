import sys
import unittest
from pathlib import Path
from unittest import mock

# Make "import backtracking" and "import test_validation" work however the tests are started
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, TESTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from backtracking import (
    build_cage_lookup,
    cage_can_still_work,
    choose_next_cell,
    solve_backtracking,
)
from models import Cage, Puzzle, SolverProgress, SolverResult
from validation import validate_solution

# Reuse the existing helpers instead of copying them
from test_validation import (
    REFERENCE_SOLUTIONS,
    load_puzzles_from_json,
    make_single_cell_puzzle,
    make_valid_puzzle,
)

EVENT_TYPES = {"assign", "conflict", "backtrack", "solution_found"}


def solve_and_collect_events(puzzle):
    """Run the solver and return (result, list of SolverProgress events)."""
    events = []
    result = solve_backtracking(puzzle, on_progress=events.append)
    return result, events


def count_filled_cells(grid):
    return sum(1 for row in grid for value in row if value is not None)


def has_no_row_or_column_duplicates(grid):
    """True if no row and no column repeats a number (None = empty, ignored)."""
    lines = [row for row in grid] + [list(column) for column in zip(*grid)]
    for line in lines:
        filled = [value for value in line if value is not None]
        if len(filled) != len(set(filled)):
            return False
    return True


def make_puzzle_with_repeated_number_in_cage():
    """3x3 puzzle with ONE solution where the L-shaped cage contains 1 twice.

    Solution: [[1, 2, 3],
               [3, 1, 2],
               [2, 3, 1]]
    Cells (0,0) and (1,1) are in the same cage and both hold 1.
    That is allowed because they are not in the same row or column.
    """
    return Puzzle(
        size=3,
        cages=[
            Cage(4, "+", [(0, 0), (0, 1), (1, 1)]),
            Cage(3, "+", [(0, 2)]),
            Cage(3, "+", [(1, 0)]),
            Cage(2, "+", [(1, 2)]),
            Cage(2, "+", [(2, 0)]),
            Cage(3, "*", [(2, 1), (2, 2)]),
        ],
    )


def make_unsolvable_puzzle_with_impossible_cage():
    """Valid puzzle structure, but the first cage can never reach 9 in a 3x3 grid."""
    return Puzzle(
        size=3,
        cages=[
            Cage(9, "+", [(0, 0), (0, 1)]),
            Cage(1, "+", [(0, 2)]),
            Cage(6, "*", [(1, 0), (1, 1), (1, 2)]),
            Cage(6, "*", [(2, 0), (2, 1), (2, 2)]),
        ],
    )


class BacktrackingTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready_puzzles = load_puzzles_from_json()


class TestSolvesReadyPuzzles(BacktrackingTestCase):

    def test_solves_all_four_ready_puzzles_with_a_valid_solution(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)
                self.assertTrue(result.solved, result.message)
                is_valid, message = validate_solution(puzzle, result.grid)
                self.assertTrue(is_valid, message)

    def test_solution_equals_reference_solution(self):
        # Each ready puzzle has exactly one solution (checked by exhaustive search),
        # so the solver must return exactly the reference solution.
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)
                self.assertEqual(result.grid, REFERENCE_SOLUTIONS[puzzle_id])

    def test_result_has_the_agreed_structure(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)
                self.assertIsInstance(result, SolverResult)
                self.assertIs(result.solved, True)
                self.assertIsInstance(result.grid, list)
                self.assertEqual(len(result.grid), puzzle.size)
                self.assertIsInstance(result.elapsed_time, float)
                self.assertGreaterEqual(result.elapsed_time, 0.0)
                self.assertIsInstance(result.statistics, dict)
                self.assertIsInstance(result.message, str)

    def test_statistics_have_only_the_agreed_keys(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)
                self.assertEqual(set(result.statistics), {"nodes", "backtracks"})

    def test_statistics_are_consistent(self):
        # Every placed value either stays in the final grid or is backtracked,
        # so: nodes - backtracks == number of cells (N * N).
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)
                nodes = result.statistics["nodes"]
                backtracks = result.statistics["backtracks"]
                self.assertEqual(nodes - backtracks, puzzle.size ** 2)
                self.assertGreaterEqual(backtracks, 0)

    def test_search_is_deterministic(self):
        puzzle = self.ready_puzzles["kenken_6x6_hard"]
        first = solve_backtracking(puzzle)
        second = solve_backtracking(puzzle)
        self.assertEqual(first.grid, second.grid)
        self.assertEqual(first.statistics, second.statistics)

    def test_works_without_progress_callback(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result = solve_backtracking(puzzle)  # on_progress=None by default
                self.assertTrue(result.solved)
                result_none = solve_backtracking(puzzle, on_progress=None)
                self.assertEqual(result.grid, result_none.grid)

    def test_callback_does_not_change_the_result(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                without_callback = solve_backtracking(puzzle)
                with_callback, _ = solve_and_collect_events(puzzle)
                self.assertEqual(without_callback.grid, with_callback.grid)
                self.assertEqual(without_callback.statistics, with_callback.statistics)


class TestRepeatedNumbersInsideCage(BacktrackingTestCase):

    def test_same_number_allowed_twice_in_a_cage_when_not_in_same_row_or_column(self):
        puzzle = make_puzzle_with_repeated_number_in_cage()
        result = solve_backtracking(puzzle)

        self.assertTrue(result.solved, result.message)
        self.assertEqual(result.grid, [[1, 2, 3], [3, 1, 2], [2, 3, 1]])
        # (0,0) and (1,1) belong to the same cage and hold the same number
        self.assertEqual(result.grid[0][0], result.grid[1][1])


class TestInvalidPuzzles(BacktrackingTestCase):

    def assertRejected(self, puzzle):
        result, events = solve_and_collect_events(puzzle)
        self.assertIsInstance(result, SolverResult)
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.statistics, {})
        self.assertTrue(result.message.startswith("Invalid puzzle"))
        self.assertEqual(events, [], "No progress must be sent for an invalid puzzle.")

    def test_rejects_puzzle_with_uncovered_cell(self):
        puzzle = make_valid_puzzle()
        puzzle.cages.pop()
        self.assertRejected(puzzle)

    def test_rejects_cell_shared_by_two_cages(self):
        puzzle = make_valid_puzzle()
        puzzle.cages[2].cells = [(1, 0), (0, 1)]
        self.assertRejected(puzzle)

    def test_rejects_value_that_is_not_a_puzzle(self):
        for bad_value in (None, "puzzle", 5):
            with self.subTest(value=bad_value):
                self.assertRejected(bad_value)

    def test_invalid_puzzle_works_without_callback(self):
        result = solve_backtracking(None)
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)


class TestNoSolution(BacktrackingTestCase):

    def assertNoSolution(self, puzzle):
        result, events = solve_and_collect_events(puzzle)
        self.assertIsInstance(result, SolverResult)
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, "No valid solution was found.")
        self.assertEqual(set(result.statistics), {"nodes", "backtracks"})
        # Everything that was placed must have been removed again
        self.assertEqual(result.statistics["nodes"], result.statistics["backtracks"])
        event_types = [event.event_type for event in events]
        self.assertNotIn("solution_found", event_types)
        self.assertIn("conflict", event_types)
        return result

    def test_cage_that_can_never_be_reached(self):
        result = self.assertNoSolution(make_unsolvable_puzzle_with_impossible_cage())
        # Partial pruning detects the impossible cage before placing any value
        self.assertEqual(result.statistics["nodes"], 0)

    def test_all_single_cells_equal_to_one_breaks_row_uniqueness(self):
        # Four single-cell cages that all require 1: rows/columns cannot hold two 1s
        result = self.assertNoSolution(make_single_cell_puzzle(1))
        self.assertGreater(result.statistics["backtracks"], 0)  # real backtracking happened

    def test_no_solution_works_without_callback(self):
        result = solve_backtracking(make_single_cell_puzzle(1))
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)


class TestProgressEvents(BacktrackingTestCase):

    def test_events_are_solver_progress_objects_with_agreed_types(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                _, events = solve_and_collect_events(puzzle)
                self.assertGreater(len(events), 0)
                for event in events:
                    self.assertIsInstance(event, SolverProgress)
                    self.assertIn(event.event_type, EVENT_TYPES)
                    self.assertIsInstance(event.message, str)
                    self.assertTrue(event.message)

    def test_event_counts_match_statistics(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result, events = solve_and_collect_events(puzzle)
                types = [event.event_type for event in events]
                self.assertEqual(types.count("assign"), result.statistics["nodes"])
                self.assertEqual(types.count("backtrack"), result.statistics["backtracks"])

    def test_solution_found_is_sent_once_and_last(self):
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                result, events = solve_and_collect_events(puzzle)
                types = [event.event_type for event in events]
                self.assertEqual(types.count("solution_found"), 1)
                self.assertEqual(types[-1], "solution_found")
                self.assertEqual(events[-1].grid, result.grid)

    def test_elapsed_time_never_goes_backwards(self):
        _, events = solve_and_collect_events(self.ready_puzzles["kenken_6x6_hard"])
        times = [event.elapsed_time for event in events]
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(times[0], 0.0)

    def test_every_snapshot_is_a_real_grid_state(self):
        # The "depth" detail must equal the number of filled cells in the snapshot,
        # and a snapshot must never contain a repeated number in a row or column.
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                _, events = solve_and_collect_events(puzzle)
                for event in events:
                    self.assertEqual(len(event.grid), puzzle.size)
                    for row in event.grid:
                        self.assertEqual(len(row), puzzle.size)
                    self.assertTrue(has_no_row_or_column_duplicates(event.grid))
                    if event.event_type != "solution_found":
                        self.assertEqual(count_filled_cells(event.grid), event.details["depth"])

    def test_event_details_match_the_snapshot(self):
        _, events = solve_and_collect_events(self.ready_puzzles["kenken_6x6_hard"])
        seen_types = set()
        for event in events:
            seen_types.add(event.event_type)
            if event.event_type == "assign":
                row, column = event.details["row"], event.details["column"]
                self.assertEqual(event.grid[row][column], event.details["value"])
            elif event.event_type in ("backtrack", "conflict"):
                row, column = event.details["row"], event.details["column"]
                self.assertIsNone(event.grid[row][column])
        # The hard puzzle really uses all three search events
        self.assertEqual(seen_types, EVENT_TYPES)

    def test_snapshots_are_independent_copies(self):
        _, events = solve_and_collect_events(self.ready_puzzles["kenken_4x4_easy"])
        first_grid = events[0].grid
        filled_before = count_filled_cells(first_grid)
        # Changing one snapshot must not change any other snapshot
        for row in events[1].grid:
            for index in range(len(row)):
                row[index] = 99
        self.assertEqual(count_filled_cells(first_grid), filled_before)
        self.assertIsNot(events[0].grid, events[1].grid)


class TestFinalValidation(BacktrackingTestCase):

    def test_success_requires_validate_solution_to_pass(self):
        # If validation says the grid is wrong, the solver must NOT report success.
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        events = []
        with mock.patch(
            "backtracking.validate_solution", return_value=(False, "forced failure")
        ) as fake_validation:
            result = solve_backtracking(puzzle, on_progress=events.append)

        fake_validation.assert_called_once()
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, "forced failure")
        self.assertNotIn("solution_found", [event.event_type for event in events])


class TestSearchHelpers(BacktrackingTestCase):

    def test_pruning_addition_cage(self):
        cage = Cage(10, "+", [(0, 0), (0, 1), (0, 2)])
        grid = [[1, None, None, None], [None] * 4, [None] * 4, [None] * 4]
        # 1 + two more cells can reach at most 1 + 4 + 4 = 9, never 10
        self.assertFalse(cage_can_still_work(cage, grid, 4))
        grid[0][0] = 2   # 2 + 4 + 4 = 10 is still possible
        self.assertTrue(cage_can_still_work(cage, grid, 4))

    def test_pruning_multiplication_cage(self):
        cage = Cage(6, "*", [(0, 0), (0, 1)])
        for first_value, expected in ((4, False), (1, False), (2, True), (3, True)):
            with self.subTest(first_value=first_value):
                grid = [[first_value, None, None, None]] + [[None] * 4 for _ in range(3)]
                self.assertEqual(cage_can_still_work(cage, grid, 4), expected)

    def test_pruning_subtraction_and_division_cages(self):
        subtraction = Cage(3, "-", [(0, 0), (0, 1)])
        division = Cage(2, "/", [(0, 0), (0, 1)])
        cases = (
            (subtraction, 1, True),   # partner 4
            (subtraction, 2, False),  # partner would be 5 or -1
            (division, 4, True),      # partner 2
            (division, 3, False),     # partner would be 6 or 1.5
        )
        for cage, first_value, expected in cases:
            with self.subTest(operation=cage.operation, first_value=first_value):
                grid = [[first_value, None, None, None]] + [[None] * 4 for _ in range(3)]
                self.assertEqual(cage_can_still_work(cage, grid, 4), expected)

    def test_full_cage_is_checked_with_the_shared_helper(self):
        cage = Cage(7, "+", [(0, 0), (0, 1)])
        self.assertTrue(cage_can_still_work(cage, [[3, 4], [None, None]], 4))
        self.assertFalse(cage_can_still_work(cage, [[3, 3], [None, None]], 4))

    def test_mrv_chooses_the_cell_with_fewest_candidates(self):
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        empty_grid = [[None] * 4 for _ in range(4)]
        cage_of_cell = build_cage_lookup(puzzle)
        # Single-cell cages leave exactly one candidate. The first one in
        # top-to-bottom order is cell (1, 0) whose cage is "4+".
        self.assertEqual(
            choose_next_cell(empty_grid, cage_of_cell, 4),
            (1, 0, [4]),
        )

    def test_mrv_returns_none_for_a_full_grid(self):
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        full_grid = [row[:] for row in REFERENCE_SOLUTIONS["kenken_4x4_easy"]]
        self.assertIsNone(choose_next_cell(full_grid, build_cage_lookup(puzzle), 4))


if __name__ == "__main__":
    unittest.main()