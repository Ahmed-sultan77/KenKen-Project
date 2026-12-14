import copy
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

# Make "import memetic" and "import test_validation" work however the tests are started
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, TESTS_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import genetic
import memetic
from memetic import choose_local_search_targets, hill_climbing, solve_memetic
from models import Cage, Puzzle, SolverProgress, SolverResult
from validation import validate_solution

# Reuse the existing helpers instead of copying them
from test_validation import (
    REFERENCE_SOLUTIONS,
    load_puzzles_from_json,
    make_valid_puzzle,
)

# A fixed seed is used ONLY inside the tests. The normal program does not seed.
TEST_SEED = 2024

EASY = "kenken_4x4_easy"
MEDIUM = "kenken_4x4_medium"
HARD = "kenken_6x6_hard"

GENERATION_KEYS = {"generation", "best_fitness", "average_fitness", "best_generation"}
LOCAL_SEARCH_KEYS = {"generation", "fitness_before", "fitness_after", "steps"}
STATISTICS_KEYS = {
    "generations", "best_fitness", "best_generation", "local_search_improvements"
}
FAILURE_MESSAGE = "No valid solution was found within the maximum generations."


# Helpers for the tests

def make_puzzle_with_impossible_cage():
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


def swap_cells(grid, swaps):
    """Return a copy of the grid after the swaps [(row, column1, column2), ...]."""
    result = [row[:] for row in grid]
    for row, first, second in swaps:
        result[row][first], result[row][second] = result[row][second], result[row][first]
    return result


def is_permutation_grid(grid):
    size = len(grid)
    return all(sorted(row) == list(range(1, size + 1)) for row in grid)


def solve_and_collect_events(puzzle):
    events = []
    result = solve_memetic(puzzle, on_progress=events.append)
    return result, events


def best_neighbor_fitness(puzzle, individual):
    """Independent brute-force check: best fitness among all in-row swaps."""
    size = puzzle.size
    best = None
    for row in range(size):
        for first in range(size - 1):
            for second in range(first + 1, size):
                neighbor = swap_cells(individual, [(row, first, second)])
                fitness = genetic.calculate_fitness(puzzle, neighbor)
                if best is None or fitness < best:
                    best = fitness
    return best


class MemeticTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready_puzzles = load_puzzles_from_json()
        cls.easy = cls.ready_puzzles[EASY]
        cls.reference = REFERENCE_SOLUTIONS[EASY]
        # One swap away from the unique solution of 4x4 easy (rows 0: values 2 and 4 swapped)
        cls.near_solution = swap_cells(cls.reference, [(0, 0, 1)])

    def setUp(self):
        random.seed(TEST_SEED)  # reproducible tests

    def assertEventsAreTruthful(self, puzzle, result, events):
        """Checks every rule about generation / local_search / solution_found events."""
        statistics = result.statistics
        last_generation = 0
        previous_best = None
        local_search_steps = 0
        generation_events = 0

        for event in events:
            self.assertIsInstance(event, SolverProgress)
            self.assertIn(event.event_type, {"generation", "local_search", "solution_found"})
            self.assertTrue(event.message)

            if event.event_type == "generation":
                generation_events += 1
                details = event.details
                self.assertEqual(set(details), GENERATION_KEYS)
                self.assertEqual(details["generation"], last_generation + 1)
                last_generation = details["generation"]
                self.assertTrue(is_permutation_grid(event.grid))
                # Fitness values must really belong to the grid that was sent
                self.assertEqual(
                    genetic.calculate_fitness(puzzle, event.grid), details["best_fitness"]
                )
                self.assertGreaterEqual(details["average_fitness"], details["best_fitness"])
                self.assertLessEqual(details["best_generation"], details["generation"])
                if previous_best is not None:
                    self.assertLessEqual(details["best_fitness"], previous_best)
                previous_best = details["best_fitness"]

            elif event.event_type == "local_search":
                details = event.details
                self.assertEqual(set(details), LOCAL_SEARCH_KEYS)
                # "generation" = the generation these children are about to enter
                self.assertEqual(details["generation"], last_generation + 1)
                self.assertLess(details["fitness_after"], details["fitness_before"])
                self.assertGreaterEqual(details["steps"], 1)
                self.assertTrue(is_permutation_grid(event.grid))
                self.assertEqual(
                    genetic.calculate_fitness(puzzle, event.grid), details["fitness_after"]
                )
                local_search_steps += details["steps"]

        self.assertEqual(generation_events, statistics["generations"])
        self.assertEqual(local_search_steps, statistics["local_search_improvements"])

        times = [event.elapsed_time for event in events]
        self.assertEqual(times, sorted(times))

        types = [event.event_type for event in events]
        if result.solved:
            self.assertEqual(types.count("solution_found"), 1)
            self.assertEqual(types[-1], "solution_found")
            self.assertEqual(events[-1].grid, result.grid)
        else:
            self.assertNotIn("solution_found", types)


class TestInvalidPuzzles(MemeticTestCase):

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


class TestSolvingWithFixedSeed(MemeticTestCase):

    def test_solves_small_3x3_puzzle(self):
        puzzle = make_valid_puzzle()
        result = solve_memetic(puzzle)
        self.assertTrue(result.solved, result.message)
        is_valid, message = validate_solution(puzzle, result.grid)
        self.assertTrue(is_valid, message)

    def test_solves_4x4_easy_puzzle(self):
        result = solve_memetic(self.easy)
        self.assertTrue(result.solved, result.message)
        is_valid, message = validate_solution(self.easy, result.grid)
        self.assertTrue(is_valid, message)

    def test_every_successful_result_passes_validate_solution(self):
        # MA is random, so success is not demanded for every seed.
        # But whenever it reports success, the grid MUST be a real solution.
        puzzles = [make_valid_puzzle(), self.easy, self.ready_puzzles[MEDIUM]]
        solved_runs = 0
        for puzzle in puzzles:
            for seed in range(5):
                with self.subTest(size=puzzle.size, seed=seed):
                    random.seed(seed)
                    result = solve_memetic(puzzle)
                    if result.solved:
                        solved_runs += 1
                        is_valid, message = validate_solution(puzzle, result.grid)
                        self.assertTrue(is_valid, message)
                        self.assertEqual(result.statistics["best_fitness"], 0)
                    else:
                        self.assertIsNone(result.grid)
        self.assertGreater(solved_runs, 0)

    def test_result_has_the_agreed_structure(self):
        result = solve_memetic(make_valid_puzzle())
        self.assertIsInstance(result, SolverResult)
        self.assertIsInstance(result.solved, bool)
        self.assertIsInstance(result.grid, list)
        self.assertIsInstance(result.elapsed_time, float)
        self.assertGreaterEqual(result.elapsed_time, 0.0)
        self.assertIsInstance(result.statistics, dict)
        self.assertIsInstance(result.message, str)

    def test_statistics_have_exactly_the_four_agreed_keys(self):
        result = solve_memetic(self.easy)
        statistics = result.statistics
        self.assertEqual(set(statistics), STATISTICS_KEYS)
        self.assertGreaterEqual(statistics["generations"], 1)
        self.assertGreaterEqual(statistics["best_generation"], 1)
        self.assertLessEqual(statistics["best_generation"], statistics["generations"])
        self.assertIsInstance(statistics["local_search_improvements"], int)
        self.assertGreaterEqual(statistics["local_search_improvements"], 0)

    def test_same_seed_gives_same_result(self):
        random.seed(7)
        first = solve_memetic(self.easy)
        random.seed(7)
        second = solve_memetic(self.easy)
        self.assertEqual(first.grid, second.grid)
        self.assertEqual(first.statistics, second.statistics)

    def test_works_when_on_progress_is_none(self):
        random.seed(5)
        default_result = solve_memetic(make_valid_puzzle())      # default on_progress
        random.seed(5)
        explicit_none_result = solve_memetic(make_valid_puzzle(), on_progress=None)
        self.assertTrue(default_result.solved)
        self.assertEqual(default_result.grid, explicit_none_result.grid)
        self.assertEqual(default_result.statistics, explicit_none_result.statistics)

    def test_callback_does_not_change_the_result(self):
        random.seed(11)
        without_callback = solve_memetic(self.ready_puzzles[MEDIUM])
        random.seed(11)
        with_callback, _ = solve_and_collect_events(self.ready_puzzles[MEDIUM])
        self.assertEqual(without_callback.grid, with_callback.grid)
        self.assertEqual(without_callback.statistics, with_callback.statistics)

    def test_events_of_a_seeded_run_are_truthful(self):
        result, events = solve_and_collect_events(self.ready_puzzles[MEDIUM])
        self.assertTrue(result.solved, result.message)
        self.assertEventsAreTruthful(self.ready_puzzles[MEDIUM], result, events)

    def test_callback_cannot_change_the_algorithm_with_its_grid_copies(self):
        # If the receiver damages a snapshot, the algorithm must not be affected.
        def vandal_callback(progress):
            for row in progress.grid:
                for index in range(len(row)):
                    row[index] = 99

        random.seed(TEST_SEED)
        clean_result = solve_memetic(self.ready_puzzles[MEDIUM])
        random.seed(TEST_SEED)
        vandal_result = solve_memetic(self.ready_puzzles[MEDIUM], on_progress=vandal_callback)

        self.assertTrue(vandal_result.solved)
        self.assertEqual(vandal_result.grid, clean_result.grid)
        self.assertEqual(vandal_result.statistics, clean_result.statistics)


class TestKnownSuccessPaths(MemeticTestCase):
    """Reproducible success paths built from a KNOWN solution (no luck involved)."""

    def test_known_solution_in_first_population_is_found_in_generation_1(self):
        population = [genetic.copy_individual(self.reference)] + [
            genetic.copy_individual(self.near_solution) for _ in range(9)
        ]
        events = []
        with mock.patch.object(genetic, "create_population", return_value=population), \
                mock.patch.object(
                    genetic, "create_next_generation", wraps=genetic.create_next_generation
                ) as next_generation:
            result = solve_memetic(self.easy, on_progress=events.append)

        self.assertTrue(result.solved, result.message)
        self.assertEqual(result.grid, self.reference)
        self.assertEqual(result.statistics["generations"], 1)
        self.assertEqual(result.statistics["best_generation"], 1)
        self.assertEqual(result.statistics["best_fitness"], 0)
        self.assertEqual(result.statistics["local_search_improvements"], 0)
        next_generation.assert_not_called()
        self.assertEqual(
            [event.event_type for event in events], ["generation", "solution_found"]
        )

    def test_local_search_can_complete_the_solution(self):
        # Every individual is one swap away from the solution and mutation is off,
        # so the children are exact copies of it. Hill climbing must repair them.
        population = [genetic.copy_individual(self.near_solution) for _ in range(10)]
        near_fitness = genetic.calculate_fitness(self.easy, self.near_solution)
        self.assertGreater(near_fitness, 0)

        events = []
        with mock.patch.object(genetic, "create_population", return_value=population), \
                mock.patch.object(genetic, "MUTATION_RATE", 0.0), \
                mock.patch.object(
                    memetic, "validate_solution", wraps=memetic.validate_solution
                ) as validation:
            result = solve_memetic(self.easy, on_progress=events.append)

        self.assertTrue(result.solved, result.message)
        self.assertEqual(result.grid, self.reference)
        validation.assert_called_once()   # success is verified, not assumed

        statistics = result.statistics
        self.assertEqual(statistics["generations"], 2)
        self.assertEqual(statistics["best_generation"], 2)
        self.assertEqual(statistics["best_fitness"], 0)
        self.assertGreaterEqual(statistics["local_search_improvements"], 1)

        types = [event.event_type for event in events]
        self.assertEqual(types[0], "generation")
        self.assertEqual(types[-2:], ["generation", "solution_found"])
        local_search_events = [e for e in events if e.event_type == "local_search"]
        self.assertGreaterEqual(len(local_search_events), 1)

        first = local_search_events[0]
        self.assertEqual(first.details["generation"], 2)   # the generation they enter
        self.assertEqual(first.details["fitness_before"], near_fitness)
        self.assertEqual(first.details["fitness_after"], 0)
        self.assertEqual(first.details["steps"], 1)
        self.assertEqual(first.grid, self.reference)

        self.assertEventsAreTruthful(self.easy, result, events)

    def test_fitness_zero_is_not_enough_validation_must_pass(self):
        population = [genetic.copy_individual(self.reference)] * 3
        events = []
        with mock.patch.object(genetic, "create_population", return_value=population), \
                mock.patch.object(
                    memetic, "validate_solution", return_value=(False, "forced failure")
                ):
            result = solve_memetic(self.easy, on_progress=events.append)

        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, "forced failure")
        self.assertNotIn("solution_found", [event.event_type for event in events])


class TestHillClimbing(MemeticTestCase):
    """The Hill Climbing helper, tested alone on known cases."""

    def test_repairs_a_grid_that_is_one_swap_away(self):
        grid = genetic.copy_individual(self.near_solution)
        before = genetic.calculate_fitness(self.easy, grid)
        steps, fitness_before, fitness_after = hill_climbing(self.easy, grid, 5)
        self.assertEqual((steps, fitness_before, fitness_after), (1, before, 0))
        self.assertEqual(grid, self.reference)            # changed in place

    def test_repairs_two_wrong_rows_in_two_steps(self):
        grid = swap_cells(self.reference, [(0, 0, 1), (2, 1, 3)])
        before = genetic.calculate_fitness(self.easy, grid)
        steps, fitness_before, fitness_after = hill_climbing(self.easy, grid, 5)
        self.assertEqual((steps, fitness_before, fitness_after), (2, before, 0))
        self.assertEqual(grid, self.reference)

    def test_stops_after_max_steps(self):
        grid = swap_cells(self.reference, [(0, 0, 1), (2, 1, 3)])
        before = genetic.calculate_fitness(self.easy, grid)
        steps, fitness_before, fitness_after = hill_climbing(self.easy, grid, 1)
        self.assertEqual(steps, 1)
        self.assertEqual(fitness_before, before)
        self.assertLess(fitness_after, fitness_before)
        self.assertGreater(fitness_after, 0)               # not finished yet
        self.assertEqual(fitness_after, genetic.calculate_fitness(self.easy, grid))

    def test_zero_max_steps_changes_nothing(self):
        grid = genetic.copy_individual(self.near_solution)
        steps, fitness_before, fitness_after = hill_climbing(self.easy, grid, 0)
        self.assertEqual(steps, 0)
        self.assertEqual(fitness_before, fitness_after)
        self.assertEqual(grid, self.near_solution)

    def test_a_solution_is_left_unchanged(self):
        grid = genetic.copy_individual(self.reference)
        steps, fitness_before, fitness_after = hill_climbing(self.easy, grid, 5)
        self.assertEqual((steps, fitness_before, fitness_after), (0, 0, 0))
        self.assertEqual(grid, self.reference)

    def test_every_accepted_step_is_a_strict_improvement(self):
        puzzle = self.ready_puzzles[HARD]
        for _ in range(10):
            original = genetic.create_individual(puzzle.size)
            previous_steps, previous_fitness = 0, genetic.calculate_fitness(puzzle, original)
            for max_steps in range(1, 8):
                grid = genetic.copy_individual(original)
                steps, fitness_before, fitness_after = hill_climbing(puzzle, grid, max_steps)
                self.assertEqual(fitness_before, genetic.calculate_fitness(puzzle, original))
                self.assertEqual(fitness_after, genetic.calculate_fitness(puzzle, grid))
                self.assertLessEqual(steps, max_steps)
                if steps > previous_steps:
                    self.assertLess(fitness_after, previous_fitness)   # strictly better
                else:
                    self.assertEqual(fitness_after, previous_fitness)  # stopped: no change
                previous_steps, previous_fitness = steps, fitness_after

    def test_stops_only_at_a_real_local_optimum_and_never_accepts_equal_moves(self):
        puzzle = self.ready_puzzles[HARD]
        for _ in range(10):
            grid = genetic.create_individual(puzzle.size)
            steps, _, fitness_after = hill_climbing(puzzle, grid, 1000)
            # Brute force: no neighbor is better than the result
            if fitness_after > 0:
                self.assertGreaterEqual(best_neighbor_fitness(puzzle, grid), fitness_after)
            # A second run must change nothing (equal-fitness swaps are NOT accepted)
            saved = genetic.copy_individual(grid)
            second_steps, _, second_after = hill_climbing(puzzle, grid, 1000)
            self.assertEqual(second_steps, 0)
            self.assertEqual(second_after, fitness_after)
            self.assertEqual(grid, saved)

    def test_rows_stay_permutations(self):
        puzzle = self.ready_puzzles[HARD]
        for _ in range(10):
            grid = genetic.create_individual(puzzle.size)
            hill_climbing(puzzle, grid, 5)
            self.assertTrue(is_permutation_grid(grid))

    def test_first_step_checks_exactly_90_neighbors_in_6x6(self):
        puzzle = self.ready_puzzles[HARD]
        grid = genetic.create_individual(puzzle.size)
        with mock.patch.object(
            genetic, "calculate_fitness", wraps=genetic.calculate_fitness
        ) as fitness_function:
            hill_climbing(puzzle, grid, 1)
        # 1 call for the current grid + 6 rows * 15 pairs = 90 neighbors
        self.assertEqual(fitness_function.call_count, 1 + 90)


class TestChoosingLocalSearchTargets(MemeticTestCase):

    def test_elites_are_never_chosen_even_when_they_are_the_best(self):
        elite_count = genetic.ELITE_COUNT
        elites = [genetic.copy_individual(self.reference) for _ in range(elite_count)]
        children = [genetic.create_individual(4) for _ in range(20)]
        population = elites + children
        targets = choose_local_search_targets(self.easy, population)
        self.assertGreater(len(targets), 0)
        for index in targets:
            self.assertGreaterEqual(index, elite_count)

    def test_best_children_are_chosen(self):
        elite_count = genetic.ELITE_COUNT
        population = genetic.create_population(4, elite_count + 30)
        targets = choose_local_search_targets(self.easy, population)

        children_fitness = sorted(
            genetic.calculate_fitness(self.easy, individual)
            for individual in population[elite_count:]
        )
        chosen_fitness = sorted(
            genetic.calculate_fitness(self.easy, population[index]) for index in targets
        )
        self.assertEqual(chosen_fitness, children_fitness[: len(targets)])
        self.assertEqual(len(set(targets)), len(targets))      # no duplicates

    def test_number_of_targets_is_a_rounded_fraction_with_at_least_one(self):
        elite_count = genetic.ELITE_COUNT
        # (number of children, expected targets) for LOCAL_SEARCH_RATE = 0.20
        for children, expected in ((98, 20), (10, 2), (3, 1), (1, 1), (0, 0)):
            with self.subTest(children=children):
                population = genetic.create_population(4, elite_count + children)
                targets = choose_local_search_targets(self.easy, population)
                self.assertEqual(len(targets), expected)

    def test_uses_the_elite_count_of_genetic(self):
        with mock.patch.object(genetic, "ELITE_COUNT", 5):
            population = genetic.create_population(4, 30)
            for index in choose_local_search_targets(self.easy, population):
                self.assertGreaterEqual(index, 5)


class TestLocalSearchEvents(MemeticTestCase):

    def test_no_event_and_no_count_when_nothing_is_accepted(self):
        # hill_climbing finds no improvement: steps = 0
        events = []
        with mock.patch.object(memetic, "hill_climbing", return_value=(0, 5, 5)) as helper, \
                mock.patch.object(genetic, "MAX_GENERATIONS", 4), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20):
            result = solve_memetic(self.ready_puzzles[HARD], on_progress=events.append)

        self.assertGreater(helper.call_count, 0)              # local search did run
        self.assertEqual(result.statistics["local_search_improvements"], 0)
        types = [event.event_type for event in events]
        self.assertNotIn("local_search", types)
        self.assertEqual(types.count("generation"), 4)

    def test_zero_local_search_steps_gives_no_improvements_and_no_events(self):
        events = []
        with mock.patch.object(memetic, "MAX_LOCAL_SEARCH_STEPS", 0), \
                mock.patch.object(genetic, "MAX_GENERATIONS", 4), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20):
            result = solve_memetic(self.ready_puzzles[HARD], on_progress=events.append)

        self.assertEqual(result.statistics["local_search_improvements"], 0)
        self.assertNotIn("local_search", [event.event_type for event in events])

    def test_improvements_count_only_accepted_swaps(self):
        # The helper reports 3 accepted swaps but the neighbors it tried are not counted
        events = []
        with mock.patch.object(memetic, "hill_climbing", return_value=(3, 6, 3)), \
                mock.patch.object(genetic, "MAX_GENERATIONS", 2), \
                mock.patch.object(genetic, "POPULATION_SIZE", 12):
            result = solve_memetic(self.ready_puzzles[HARD], on_progress=events.append)

        local_search_events = [e for e in events if e.event_type == "local_search"]
        # 10 children, 20% = 2 targets, each reported with steps = 3
        self.assertEqual(len(local_search_events), 2)
        self.assertEqual(result.statistics["local_search_improvements"], 6)
        for event in local_search_events:
            self.assertEqual(event.details["steps"], 3)
            self.assertEqual(event.details["generation"], 2)


class TestElitismAndPermutations(MemeticTestCase):

    def test_local_search_never_touches_elites_and_all_individuals_stay_permutations(self):
        puzzle = self.ready_puzzles[HARD]
        real_next_generation = genetic.create_next_generation
        real_hill_climbing = memetic.hill_climbing
        recorded_populations = []       # (population, snapshot of its elites)
        climbed_individuals = []

        def next_generation_spy(population, fitness_values):
            new_population = real_next_generation(population, fitness_values)
            elite_snapshot = copy.deepcopy(new_population[: genetic.ELITE_COUNT])
            recorded_populations.append((new_population, elite_snapshot))
            return new_population

        def hill_climbing_spy(puzzle_arg, individual, max_steps, *args):
            climbed_individuals.append(individual)
            return real_hill_climbing(puzzle_arg, individual, max_steps)

        with mock.patch.object(genetic, "create_next_generation", side_effect=next_generation_spy), \
                mock.patch.object(memetic, "hill_climbing", side_effect=hill_climbing_spy), \
                mock.patch.object(genetic, "MAX_GENERATIONS", 5), \
                mock.patch.object(genetic, "POPULATION_SIZE", 30):
            solve_memetic(puzzle)

        self.assertEqual(len(recorded_populations), 4)        # 5 generations -> 4 new ones
        self.assertGreater(len(climbed_individuals), 0)

        for population, elite_snapshot in recorded_populations:
            # Elites still have exactly the content they had when they were created
            self.assertEqual(population[: genetic.ELITE_COUNT], elite_snapshot)
            for elite in population[: genetic.ELITE_COUNT]:
                self.assertFalse(any(elite is climbed for climbed in climbed_individuals))
            # Crossover, mutation and local search kept every row a permutation
            for individual in population:
                self.assertTrue(is_permutation_grid(individual))


class TestStoppingAtMaximumGenerations(MemeticTestCase):

    def assertNotSolvedWithinLimit(self, puzzle, max_generations):
        events = []
        with mock.patch.object(genetic, "MAX_GENERATIONS", max_generations), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20), \
                mock.patch.object(
                    genetic, "create_next_generation", wraps=genetic.create_next_generation
                ) as next_generation:
            result = solve_memetic(puzzle, on_progress=events.append)

        self.assertFalse(result.solved)
        self.assertIsNone(result.grid)
        self.assertEqual(result.message, FAILURE_MESSAGE)
        for forbidden in ("unsolvable", "impossible", "no solution exists"):
            self.assertNotIn(forbidden, result.message.lower())

        statistics = result.statistics
        self.assertEqual(set(statistics), STATISTICS_KEYS)
        self.assertEqual(statistics["generations"], max_generations)
        self.assertGreater(statistics["best_fitness"], 0)
        self.assertGreaterEqual(statistics["best_generation"], 1)
        self.assertLessEqual(statistics["best_generation"], max_generations)

        # No extra generation is created after the last one
        self.assertEqual(next_generation.call_count, max_generations - 1)
        self.assertEventsAreTruthful(puzzle, result, events)

    def test_puzzle_with_an_unreachable_cage_stops_at_the_limit(self):
        self.assertNotSolvedWithinLimit(make_puzzle_with_impossible_cage(), 8)

    def test_solvable_puzzle_with_too_few_generations_is_not_called_unsolvable(self):
        # 6x6 hard HAS a solution, but 3 generations are far too few for the MA.
        self.assertNotSolvedWithinLimit(self.ready_puzzles[HARD], 3)

    def test_one_generation_limit_never_creates_a_new_generation(self):
        with mock.patch.object(genetic, "MAX_GENERATIONS", 1), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20), \
                mock.patch.object(genetic, "create_next_generation") as next_generation:
            result = solve_memetic(self.ready_puzzles[HARD])
        next_generation.assert_not_called()
        self.assertEqual(result.statistics["generations"], 1)
        self.assertEqual(result.statistics["local_search_improvements"], 0)


class TestPuzzleIsNotModified(MemeticTestCase):

    def test_solved_puzzle_is_not_changed(self):
        for puzzle in (make_valid_puzzle(), self.easy):
            with self.subTest(size=puzzle.size):
                original = copy.deepcopy(puzzle)
                solve_and_collect_events(puzzle)
                self.assertEqual(puzzle, original)

    def test_unsolved_puzzle_is_not_changed(self):
        puzzle = make_puzzle_with_impossible_cage()
        original = copy.deepcopy(puzzle)
        with mock.patch.object(genetic, "MAX_GENERATIONS", 5), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20):
            solve_memetic(puzzle)
        self.assertEqual(puzzle, original)


class TestReusesGeneticHelpers(MemeticTestCase):

    GENETIC_FUNCTIONS = (
        "copy_individual", "create_individual", "create_population",
        "calculate_fitness", "tournament_selection", "row_crossover",
        "swap_mutation", "create_next_generation",
    )
    GENETIC_CONSTANTS = (
        "POPULATION_SIZE", "MAX_GENERATIONS", "ELITE_COUNT",
        "TOURNAMENT_SIZE", "CROSSOVER_RATE", "MUTATION_RATE",
    )

    def test_memetic_does_not_define_its_own_copies(self):
        self.assertIs(memetic.genetic, genetic)
        for name in self.GENETIC_FUNCTIONS + self.GENETIC_CONSTANTS:
            with self.subTest(name=name):
                self.assertFalse(
                    hasattr(memetic, name),
                    f"memetic.py must use genetic.{name}, not its own copy.",
                )

    def test_genetic_does_not_import_memetic(self):
        self.assertFalse(hasattr(genetic, "memetic"))   # no circular import

    def test_memetic_calls_the_genetic_functions(self):
        with mock.patch.object(genetic, "MAX_GENERATIONS", 3), \
                mock.patch.object(genetic, "POPULATION_SIZE", 20), \
                mock.patch.object(genetic, "create_population",
                                  wraps=genetic.create_population) as create_population, \
                mock.patch.object(genetic, "calculate_fitness",
                                  wraps=genetic.calculate_fitness) as calculate_fitness, \
                mock.patch.object(genetic, "create_next_generation",
                                  wraps=genetic.create_next_generation) as next_generation:
            solve_memetic(self.ready_puzzles[HARD])

        create_population.assert_called_once()
        self.assertGreater(calculate_fitness.call_count, 0)
        self.assertEqual(next_generation.call_count, 2)

    def test_memetic_uses_the_constants_of_genetic(self):
        with mock.patch.object(genetic, "MAX_GENERATIONS", 4), \
                mock.patch.object(genetic, "POPULATION_SIZE", 7), \
                mock.patch.object(genetic, "create_next_generation",
                                  wraps=genetic.create_next_generation) as next_generation:
            result = solve_memetic(self.ready_puzzles[HARD])

        self.assertEqual(result.statistics["generations"], 4)
        first_population = next_generation.call_args_list[0].args[0]
        self.assertEqual(len(first_population), 7)


if __name__ == "__main__":
    unittest.main()