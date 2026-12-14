"""Tests for the three GA enhancements: fixed cells, cage weights, restart."""
import json
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import genetic
from backtracking import solve_backtracking
from models import Cage, Puzzle

DATA = Path(__file__).resolve().parent.parent / "data" / "puzzles.json"


def load(puzzle_id):
    with open(DATA, encoding="utf-8") as file:
        for item in json.load(file)["puzzles"]:
            if item["id"] == puzzle_id:
                cages = [Cage(c["target"], c["operation"], [tuple(x) for x in c["cells"]])
                         for c in item["cages"]]
                return Puzzle(item["size"], cages)


def break_one_cage(puzzle, grid):
    """Return a copy of `grid` where one swap inside a row makes at least one cage wrong."""
    for row in range(puzzle.size):
        for first in range(puzzle.size - 1):
            for second in range(first + 1, puzzle.size):
                changed = [line[:] for line in grid]
                changed[row][first], changed[row][second] = changed[row][second], changed[row][first]
                weights = [1] * len(puzzle.cages)
                genetic.increase_weights(puzzle, changed, weights)
                if sum(weights) > len(weights):
                    return changed
    raise AssertionError("no swap breaks a cage")


class FixedCellsTests(unittest.TestCase):
    def setUp(self):
        self.puzzle = load("kenken_4x4_easy")

    def test_fixed_cells_are_the_single_cell_cages(self):
        self.assertEqual(genetic.fixed_cells(self.puzzle), {(1, 0): 4, (2, 0): 3, (2, 2): 2})

    def test_apply_fixed_cells_sets_values_and_keeps_rows_valid(self):
        fixed = genetic.fixed_cells(self.puzzle)
        for _ in range(50):
            individual = genetic.create_individual(4)
            genetic.apply_fixed_cells(individual, fixed)
            for (row, column), value in fixed.items():
                self.assertEqual(individual[row][column], value)
            for row in individual:
                self.assertEqual(sorted(row), [1, 2, 3, 4])

    def test_puzzle_without_single_cells_has_no_fixed_cells(self):
        self.assertEqual(genetic.fixed_cells(load("kenken_6x6_hard")), {})


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.puzzle = load("kenken_4x4_easy")
        self.solution = solve_backtracking(self.puzzle).grid

    def test_correct_grid_does_not_change_weights(self):
        weights = [1] * len(self.puzzle.cages)
        genetic.increase_weights(self.puzzle, self.solution, weights)
        self.assertEqual(weights, [1] * len(self.puzzle.cages))

    def test_only_wrong_cages_get_heavier(self):
        grid = break_one_cage(self.puzzle, self.solution)
        weights = [1] * len(self.puzzle.cages)
        genetic.increase_weights(self.puzzle, grid, weights)
        self.assertGreater(sum(weights), len(weights))
        self.assertTrue(all(weight in (1, 2) for weight in weights))

    def test_weights_multiply_only_the_cage_penalty(self):
        grid = break_one_cage(self.puzzle, self.solution)
        plain = genetic.calculate_fitness(self.puzzle, grid)
        same = genetic.calculate_fitness(self.puzzle, grid, [1] * len(self.puzzle.cages))
        heavy = genetic.calculate_fitness(self.puzzle, grid, [3] * len(self.puzzle.cages))
        self.assertEqual(plain, same)
        self.assertGreater(heavy, plain)

    def test_zero_fitness_stays_zero_with_weights(self):
        weights = [5] * len(self.puzzle.cages)
        self.assertEqual(genetic.calculate_fitness(self.puzzle, self.solution, weights), 0)


class RestartTests(unittest.TestCase):
    def test_restart_creates_a_new_population(self):
        puzzle = load("kenken_6x6_hard")
        random.seed(1)
        with mock.patch.object(genetic, "MAX_GENERATIONS", 12), \
                mock.patch.object(genetic, "STALL_LIMIT", 1), \
                mock.patch.object(genetic, "create_population",
                                  wraps=genetic.create_population) as create:
            genetic.solve_genetic(puzzle)
        self.assertGreater(create.call_count, 1)

    def test_reported_best_fitness_never_gets_worse(self):
        puzzle = load("kenken_6x6_hard")
        best_values = []

        def keep(event):
            if event.event_type == "generation":
                best_values.append(event.details["best_fitness"])

        random.seed(2)
        with mock.patch.object(genetic, "MAX_GENERATIONS", 80), \
                mock.patch.object(genetic, "STALL_LIMIT", 5):
            genetic.solve_genetic(puzzle, on_progress=keep)
        self.assertEqual(len(best_values), 80)
        self.assertEqual(best_values, sorted(best_values, reverse=True))


if __name__ == "__main__":
    unittest.main()