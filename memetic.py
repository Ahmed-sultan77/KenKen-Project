import time

import genetic  # GA functions and constants are always used as genetic.xxx
from models import SolverProgress, SolverResult
from validation import validate_puzzle, validate_solution


LOCAL_SEARCH_RATE = 0.20       # fraction of the NEW CHILDREN that receive local search
MAX_LOCAL_SEARCH_STEPS = 5     # maximum accepted swaps for one individual


def hill_climbing(puzzle, individual, max_steps, weights=None):
    """Best-improvement Hill Climbing on one individual (changed IN PLACE).

    Neighbors: every swap of two cells inside one row (a row stays a permutation).
    In a 6x6 grid this gives 6 rows * 15 pairs = 90 neighbors.

    Each step:
      1. Try all neighbors and compute their fitness.
      2. Take the best neighbor, but ONLY if its fitness is lower (better)
         than the current fitness. Equal or worse neighbors are never accepted.
      3. Stop when no neighbor is better, when fitness is 0,
         or when max_steps swaps have been accepted.

    Returns (steps, fitness_before, fitness_after), where steps is the number
    of ACCEPTED swaps.
    """
    size = puzzle.size
    fitness_before = genetic.calculate_fitness(puzzle, individual, weights)
    current_fitness = fitness_before
    steps = 0

    while steps < max_steps and current_fitness > 0:
        best_move = None
        best_neighbor_fitness = current_fitness

        for row in range(size):
            for first in range(size - 1):
                for second in range(first + 1, size):
                    # Build the neighbor by swapping, evaluate it, then swap back
                    cells = individual[row]
                    cells[first], cells[second] = cells[second], cells[first]
                    neighbor_fitness = genetic.calculate_fitness(puzzle, individual, weights)
                    cells[first], cells[second] = cells[second], cells[first]

                    if neighbor_fitness < best_neighbor_fitness:
                        best_neighbor_fitness = neighbor_fitness
                        best_move = (row, first, second)

        if best_move is None:
            break  # no neighbor is better: a local optimum was reached

        row, first, second = best_move
        cells = individual[row]
        cells[first], cells[second] = cells[second], cells[first]
        current_fitness = best_neighbor_fitness
        steps += 1

    return steps, fitness_before, current_fitness


def choose_local_search_targets(puzzle, population, weights=None):
    """Return the indexes of the individuals that will receive local search.

    genetic.create_next_generation() puts the elite individuals first and the
    new children after them. Elites are never touched: only the children are
    ranked by fitness and the best LOCAL_SEARCH_RATE of them are chosen
    (at least one, if there is any child).
    """
    child_indexes = list(range(genetic.ELITE_COUNT, len(population)))
    if not child_indexes:
        return []

    target_count = int(len(child_indexes) * LOCAL_SEARCH_RATE + 0.5)  # round
    target_count = max(1, min(target_count, len(child_indexes)))

    # sort() is stable: children with equal fitness keep their original order
    child_indexes.sort(
        key=lambda index: genetic.calculate_fitness(puzzle, population[index], weights)
    )
    return child_indexes[:target_count]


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

    # ========== MEMETIC ALGORITHM LOGIC 

    fixed = genetic.fixed_cells(puzzle)
    weights = [1] * len(puzzle.cages)
    population = genetic.create_population(puzzle.size, genetic.POPULATION_SIZE)
    for individual in population:
        genetic.apply_fixed_cells(individual, fixed)
    stall = 0                 # generations without improvement
    restart_best = None       # best fitness since the last restart

    best_fitness = None       # best fitness found in ALL generations so far
    best_generation = None    # generation where that best fitness first appeared

    for generation in range(1, genetic.MAX_GENERATIONS + 1):

        # Evaluate every individual of this generation
        fitness_values = [
            genetic.calculate_fitness(puzzle, individual) for individual in population
        ]

        generation_best_fitness = min(fitness_values)
        generation_best = population[fitness_values.index(generation_best_fitness)]
        average_fitness = sum(fitness_values) / len(fitness_values)

        if best_fitness is None or generation_best_fitness < best_fitness:
            best_fitness = generation_best_fitness
            best_generation = generation

        statistics["generations"] = generation
        statistics["best_fitness"] = best_fitness
        statistics["best_generation"] = best_generation

        if restart_best is None or generation_best_fitness < restart_best:
            restart_best = generation_best_fitness
            stall = 0
        else:
            stall += 1

        send_progress(
            "generation",
            f"Generation {generation}: best fitness = {best_fitness}.",
            generation_best,
            generation=generation,
            best_fitness=best_fitness,
            average_fitness=average_fitness,
            best_generation=best_generation
        )

        # Fitness 0 = possible solution (it is verified by validate_solution below)
        if generation_best_fitness == 0:
            solution_grid = genetic.copy_individual(generation_best)
            break

        if generation == genetic.MAX_GENERATIONS:
            break  # do not create an extra generation after the last one

        # Same GA step as in genetic.py: elitism + selection + crossover + mutation.
        # The first genetic.ELITE_COUNT individuals are the elites, the rest are new children.
        if stall >= genetic.STALL_LIMIT:
            # Stuck in a local optimum: start again with new individuals
            population = genetic.create_population(puzzle.size, genetic.POPULATION_SIZE)
            for individual in population:
                genetic.apply_fixed_cells(individual, fixed)
            weights = [1] * len(puzzle.cages)
            stall, restart_best = 0, None
            continue

        if generation % genetic.WEIGHT_EVERY == 0:
            genetic.increase_weights(puzzle, generation_best, weights)
        selection_fitness = [
            genetic.calculate_fitness(puzzle, individual, weights)
            for individual in population
        ]
        population = genetic.create_next_generation(population, selection_fitness)
        for individual in population:
            genetic.apply_fixed_cells(individual, fixed)

        # The only difference from GA: local search on the best new children.
        # The improved individual replaces the original one (Lamarckian approach).
        for index in choose_local_search_targets(puzzle, population, weights):
            individual = population[index]
            steps, fitness_before, fitness_after = hill_climbing(
                puzzle, individual, MAX_LOCAL_SEARCH_STEPS, weights
            )

            if steps > 0:  # only a real improvement is counted and reported
                statistics["local_search_improvements"] += steps

                # "generation" here is the generation that these children are about
                # to enter, i.e. the one that will be evaluated next (generation + 1).
                send_progress(
                    "local_search",
                    f"Local search improved an individual from fitness "
                    f"{fitness_before} to {fitness_after} in {steps} step(s).",
                    individual,
                    generation=generation + 1,
                    fitness_before=fitness_before,
                    fitness_after=fitness_after,
                    steps=steps
                )

    solved = False
    final_grid = None

    if solution_grid is None:
        message = "No valid solution was found within the maximum generations."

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