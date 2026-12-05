import copy
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

# Make "import genetic" and "import test_validation" work however the tests are started
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, TESTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import genetic
from genetic import (
    calculate_fitness,
    copy_individual,
    create_individual,
    create_next_generation,
    create_population,
    row_crossover,
    solve_genetic,
    swap_mutation,
    tournament_selection,
)
from models import Cage, Puzzle, SolverProgress, SolverResult
from validation import validate_solution

# Reuse the existing helpers instead of copying them
from test_validation import (
    REFERENCE_SOLUTIONS,
    load_puzzles_from_json,
    make_valid_grid,
    make_valid_puzzle,
)

# A fixed seed is used ONLY inside the tests. The normal program does not seed.
TEST_SEED = 2024

EVENT_DETAIL_KEYS = {"generation", "best_fitness", "average_fitness", "best_generation"}


def make_puzzle_with_impossible_cage():
    """Valid puzzle structure, but the first cage can never reach 9 in a 3x3 grid.

    The GA cannot know this; it simply never reaches fitness 0 for this puzzle.
    """
    return Puzzle(
        size=3,
        cages=[
            Cage(9, "+", [(0, 0), (0, 1)]),
            Cage(1, "+", [(0, 2)]),
            Cage(6, "*", [(1, 0), (1, 1), (1, 2)]),
            Cage(6, "*", [(2, 0), (2, 1), (2, 2)]),
        ],
    )


def is_permutation_grid(grid):
    """True if every row of the grid is a permutation of 1..N."""
    size = len(grid)
    return all(sorted(row) == list(range(1, size + 1)) for row in grid)


def solve_and_collect_events(puzzle):
    events = []
    result = solve_genetic(puzzle, on_progress=events.append)
    return result, events


class GeneticTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready_puzzles = load_puzzles_from_json()

    def setUp(self):
        random.seed(TEST_SEED)  # reproducible tests


class TestInvalidPuzzles(GeneticTestCase):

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


class TestSolving(GeneticTestCase):

    def test_solves_small_3x3_puzzle_with_fixed_seed(self):
        puzzle = make_valid_puzzle()
        result = solve_genetic(puzzle)
        self.assertTrue(result.solved, result.message)
        is_valid, message = validate_solution(puzzle, result.grid)
        self.assertTrue(is_valid, message)

    def test_solves_4x4_easy_puzzle_with_fixed_seed(self):
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        result = solve_genetic(puzzle)
        self.assertTrue(result.solved, result.message)
        is_valid, message = validate_solution(puzzle, result.grid)
        self.assertTrue(is_valid, message)

    def test_every_successful_result_passes_validate_solution(self):
        # GA is random, so we do not demand success for every seed.
        # But whenever it reports success, the grid MUST be a real solution.
        puzzles = [make_valid_puzzle(), self.ready_puzzles["kenken_4x4_easy"]]
        solved_runs = 0
        for puzzle in puzzles:
            for seed in range(8):
                with self.subTest(size=puzzle.size, seed=seed):
                    random.seed(seed)
                    result = solve_genetic(puzzle)
                    if result.solved:
                        solved_runs += 1
                        is_valid, message = validate_solution(puzzle, result.grid)
                        self.assertTrue(is_valid, message)
                        self.assertEqual(result.statistics["best_fitness"], 0)
                    else:
                        self.assertIsNone(result.grid)
        self.assertGreater(solved_runs, 0)

    def test_result_has_the_agreed_structure(self):
        result = solve_genetic(make_valid_puzzle())
        self.assertIsInstance(result, SolverResult)
        self.assertIsInstance(result.solved, bool)
        self.assertIsInstance(result.grid, list)
        self.assertIsInstance(result.elapsed_time, float)
        self.assertGreaterEqual(result.elapsed_time, 0.0)
        self.assertIsInstance(result.statistics, dict)
        self.assertIsInstance(result.message, str)

    def test_statistics_have_exactly_the_three_agreed_keys(self):
        result = solve_genetic(make_valid_puzzle())
        self.assertEqual(
            set(result.statistics), {"generations", "best_fitness", "best_generation"}
        )
        statistics = result.statistics
        self.assertGreaterEqual(statistics["generations"], 1)
        self.assertEqual(statistics["best_fitness"], 0)           # solved puzzle
        self.assertGreaterEqual(statistics["best_generation"], 1)
        self.assertLessEqual(statistics["best_generation"], statistics["generations"])

    def test_same_seed_gives_same_result(self):
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        random.seed(7)
        first = solve_genetic(puzzle)
        random.seed(7)
        second = solve_genetic(puzzle)
        self.assertEqual(first.grid, second.grid)
        self.assertEqual(first.statistics, second.statistics)

    def test_works_when_on_progress_is_none(self):
        puzzle = make_valid_puzzle()
        random.seed(5)
        default_result = solve_genetic(puzzle)             # on_progress default
        random.seed(5)
        explicit_none_result = solve_genetic(puzzle, on_progress=None)
        self.assertTrue(default_result.solved)
        self.assertEqual(default_result.grid, explicit_none_result.grid)

    def test_callback_does_not_change_the_result(self):
        puzzle = self.ready_puzzles["kenken_4x4_easy"]
        random.seed(11)
        without_callback = solve_genetic(puzzle)
        random.seed(11)
        with_callback, _ = solve_and_collect_events(puzzle)
        self.assertEqual(without_callback.grid, with_callback.grid)
        self.assertEqual(without_callback.statistics, with_callback.statistics)


class TestProgressEvents(GeneticTestCase):

    def setUp(self):
        super().setUp()
        self.puzzle = self.ready_puzzles["kenken_4x4_easy"]
        self.result, self.events = solve_and_collect_events(self.puzzle)
        self.generation_events = [
            event for event in self.events if event.event_type == "generation"
        ]

    def test_solved_run_for_the_event_tests(self):
        # The event tests below need a run that finished with a solution
        self.assertTrue(self.result.solved, self.result.message)

    def test_event_types_are_generation_then_solution_found(self):
        for event in self.events:
            self.assertIsInstance(event, SolverProgress)
            self.assertIn(event.event_type, {"generation", "solution_found"})
            self.assertIsInstance(event.message, str)
            self.assertTrue(event.message)

    def test_generation_events_contain_the_required_data(self):
        self.assertGreater(len(self.generation_events), 0)
        for event in self.generation_events:
            self.assertEqual(set(event.details), EVENT_DETAIL_KEYS)
            self.assertEqual(len(event.grid), self.puzzle.size)
            self.assertTrue(is_permutation_grid(event.grid))

    def test_one_event_per_generation_in_order(self):
        numbers = [event.details["generation"] for event in self.generation_events]
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)))
        self.assertEqual(len(numbers), self.result.statistics["generations"])

    def test_event_data_is_truthful(self):
        previous_best = None
        previous_best_generation = 0
        for event in self.generation_events:
            details = event.details
            # grid = best individual of the generation; its fitness is best_fitness
            # (guaranteed by elitism, which never loses the best individual)
            self.assertEqual(
                calculate_fitness(self.puzzle, event.grid), details["best_fitness"]
            )
            self.assertGreaterEqual(details["average_fitness"], details["best_fitness"])
            self.assertLessEqual(details["best_generation"], details["generation"])
            if previous_best is not None:
                self.assertLessEqual(details["best_fitness"], previous_best)
                self.assertGreaterEqual(details["best_generation"], previous_best_generation)
            previous_best = details["best_fitness"]
            previous_best_generation = details["best_generation"]

    def test_elapsed_time_never_goes_backwards(self):
        times = [event.elapsed_time for event in self.events]
        self.assertEqual(times, sorted(times))

    def test_solution_found_is_sent_once_and_last(self):
        types = [event.event_type for event in self.events]
        self.assertEqual(types.count("solution_found"), 1)
        self.assertEqual(types[-1], "solution_found")
        self.assertEqual(self.events[-1].grid, self.result.grid)
        is_valid, message = validate_solution(self.puzzle, self.events[-1].grid)
        self.assertTrue(is_valid, message)

    def test_last_generation_event_is_the_solution(self):
        last_generation = self.generation_events[-1]
        self.assertEqual(last_generation.details["best_fitness"], 0)
        self.assertEqual(last_generation.grid, self.result.grid)

    def test_event_grids_are_independent_copies(self):
        # If the receiver changes a snapshot, the algorithm must not be affected.
        def vandal_callback(progress):
            for row in progress.grid:
                for index in range(len(row)):
                    row[index] = 99

        random.seed(TEST_SEED)
        clean_result = solve_genetic(self.puzzle)
        random.seed(TEST_SEED)
        vandal_result = solve_genetic(self.puzzle, on_progress=vandal_callback)

        self.assertTrue(vandal_result.solved)
        self.assertEqual(vandal_result.grid, clean_result.grid)
        self.assertEqual(vandal_result.statistics, clean_result.statistics)
        is_valid, message = validate_solution(self.puzzle, vandal_result.grid)
        self.assertTrue(is_valid, message)

        # Different events must also not share the same grid object
        self.assertIsNot(self.events[0].grid, self.events[1].grid)


class TestStoppingAtMaximumGenerations(GeneticTestCase):

    EXPECTED_MESSAGE = "No valid solution was found within the maximum generations."

    def assertNotSolvedWithinLimit(self, puzzle, max_generations):
        with mock.patch.object(genetic, "MAX_GENERATIONS", max_generations), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20):
            result, events = solve_and_collect_events(puzzle)

        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, self.EXPECTED_MESSAGE)
        # The message must not claim that the puzzle is impossible
        for forbidden in ("unsolvable", "impossible", "no solution exists"):
            self.assertNotIn(forbidden, result.message.lower())

        statistics = result.statistics
        self.assertEqual(statistics["generations"], max_generations)
        self.assertGreater(statistics["best_fitness"], 0)
        self.assertGreaterEqual(statistics["best_generation"], 1)
        self.assertLessEqual(statistics["best_generation"], max_generations)

        types = [event.event_type for event in events]
        self.assertNotIn("solution_found", types)
        self.assertEqual(types.count("generation"), max_generations)

    def test_puzzle_with_an_unreachable_cage_stops_at_the_limit(self):
        self.assertNotSolvedWithinLimit(make_puzzle_with_impossible_cage(), 10)

    def test_solvable_puzzle_with_too_few_generations_is_not_called_unsolvable(self):
        # 6x6 hard HAS a solution, but 3 generations are far too few for the GA.
        self.assertNotSolvedWithinLimit(self.ready_puzzles["kenken_6x6_hard"], 3)


class TestFinalValidation(GeneticTestCase):

    def test_success_requires_validate_solution_to_pass(self):
        events = []
        with mock.patch(
            "genetic.validate_solution", return_value=(False, "forced failure")
        ) as fake_validation:
            result = solve_genetic(make_valid_puzzle(), on_progress=events.append)

        fake_validation.assert_called_once()
        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, "forced failure")
        self.assertNotIn("solution_found", [event.event_type for event in events])


class TestPuzzleIsNotModified(GeneticTestCase):

    def test_solved_puzzle_is_not_changed(self):
        for puzzle in (make_valid_puzzle(), self.ready_puzzles["kenken_4x4_easy"]):
            with self.subTest(size=puzzle.size):
                original = copy.deepcopy(puzzle)
                solve_and_collect_events(puzzle)
                self.assertEqual(puzzle, original)

    def test_unsolved_puzzle_is_not_changed(self):
        puzzle = make_puzzle_with_impossible_cage()
        original = copy.deepcopy(puzzle)
        with mock.patch.object(genetic, "MAX_GENERATIONS", 5):
            solve_genetic(puzzle)
        self.assertEqual(puzzle, original)


class TestSharedHelpers(GeneticTestCase):
    """Small functions that the Memetic Algorithm will reuse."""

    def test_create_individual_rows_are_permutations(self):
        for size in (1, 2, 4, 6):
            with self.subTest(size=size):
                individual = create_individual(size)
                self.assertEqual(len(individual), size)
                self.assertTrue(is_permutation_grid(individual))

    def test_create_population_has_independent_valid_individuals(self):
        population = create_population(4, 10)
        self.assertEqual(len(population), 10)
        for individual in population:
            self.assertTrue(is_permutation_grid(individual))
        self.assertIsNot(population[0], population[1])
        self.assertIsNot(population[0][0], population[1][0])

    def test_fitness_of_a_valid_solution_is_zero(self):
        self.assertEqual(calculate_fitness(make_valid_puzzle(), make_valid_grid()), 0)
        for puzzle_id, puzzle in self.ready_puzzles.items():
            with self.subTest(puzzle=puzzle_id):
                self.assertEqual(
                    calculate_fitness(puzzle, REFERENCE_SOLUTIONS[puzzle_id]), 0
                )

    def test_fitness_counts_column_conflicts_and_unsatisfied_cages(self):
        # Every column holds the same value 3 times: 3 columns * (3 - 1) = 6 conflicts.
        # Cage check: "3+" is correct (1+2); the other 4 cages are wrong.
        grid = [[1, 2, 3], [1, 2, 3], [1, 2, 3]]
        self.assertEqual(calculate_fitness(make_valid_puzzle(), grid), 6 + 4)

    def test_fitness_is_zero_exactly_when_validate_solution_accepts(self):
        puzzle = make_valid_puzzle()
        for _ in range(300):
            individual = create_individual(puzzle.size)
            is_valid, _ = validate_solution(puzzle, individual)
            self.assertEqual(calculate_fitness(puzzle, individual) == 0, is_valid)

    def test_tournament_with_whole_population_returns_the_best(self):
        population = [[[1]], [[2]], [[3]], [[4]]]
        fitness_values = [5, 2, 9, 7]
        winner = tournament_selection(population, fitness_values, tournament_size=4)
        self.assertIs(winner, population[1])

    def test_tournament_returns_a_member_of_the_population(self):
        population = create_population(4, 10)
        fitness_values = list(range(10))
        for _ in range(20):
            winner = tournament_selection(population, fitness_values)
            self.assertTrue(any(winner is individual for individual in population))

    def test_row_crossover_takes_every_row_from_a_parent(self):
        parent1 = create_individual(6)
        parent2 = create_individual(6)
        child = row_crossover(parent1, parent2)
        self.assertTrue(is_permutation_grid(child))
        for row_index, row in enumerate(child):
            self.assertIn(row, (parent1[row_index], parent2[row_index]))

    def test_row_crossover_returns_independent_rows(self):
        parent1 = create_individual(4)
        parent2 = create_individual(4)
        saved1, saved2 = copy_individual(parent1), copy_individual(parent2)
        child = row_crossover(parent1, parent2)
        for row in child:
            row[0] = 99
        self.assertEqual(parent1, saved1)
        self.assertEqual(parent2, saved2)

    def test_swap_mutation_changes_exactly_two_cells_and_keeps_permutations(self):
        for _ in range(50):
            individual = create_individual(5)
            before = copy_individual(individual)
            swap_mutation(individual)
            self.assertTrue(is_permutation_grid(individual))
            changed_cells = sum(
                1
                for row in range(5)
                for column in range(5)
                if individual[row][column] != before[row][column]
            )
            self.assertEqual(changed_cells, 2)

    def test_swap_mutation_on_a_1x1_individual_does_nothing(self):
        individual = [[1]]
        swap_mutation(individual)
        self.assertEqual(individual, [[1]])

    def test_next_generation_keeps_size_validity_and_elites(self):
        puzzle = self.ready_puzzles["kenken_6x6_hard"]
        population = create_population(puzzle.size, 30)
        fitness_values = [calculate_fitness(puzzle, ind) for ind in population]

        new_population = create_next_generation(population, fitness_values)

        self.assertEqual(len(new_population), len(population))
        for individual in new_population:
            self.assertTrue(is_permutation_grid(individual))

        # Elitism: the two best old individuals are the first two new ones
        ranked = sorted(range(len(population)), key=lambda i: fitness_values[i])
        self.assertEqual(new_population[0], population[ranked[0]])
        self.assertEqual(new_population[1], population[ranked[1]])
        # ... as copies, not the same objects
        self.assertIsNot(new_population[0], population[ranked[0]])

        # So the best fitness can never get worse
        new_fitness = [calculate_fitness(puzzle, ind) for ind in new_population]
        self.assertLessEqual(min(new_fitness), min(fitness_values))

    def test_next_generation_does_not_change_the_old_population(self):
        puzzle = self.ready_puzzles["kenken_4x4_medium"]
        population = create_population(puzzle.size, 20)
        saved = copy.deepcopy(population)
        fitness_values = [calculate_fitness(puzzle, ind) for ind in population]
        create_next_generation(population, fitness_values)
        self.assertEqual(population, saved)


if __name__ == "__main__":
    unittest.main()