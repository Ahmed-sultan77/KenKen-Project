import random
import time

from models import SolverProgress, SolverResult
from validation import cage_is_satisfied, validate_puzzle, validate_solution


# GA parameters (initial values: they will be tuned later using benchmark tests)
# These values do NOT guarantee that a solution is found.

POPULATION_SIZE = 100    # number of individuals in every generation
MAX_GENERATIONS = 500    # the algorithm stops after this many generations
TOURNAMENT_SIZE = 3      # individuals compared in one tournament selection
CROSSOVER_RATE = 0.8     # probability that two parents are combined
MUTATION_RATE = 0.5      # probability that a child receives one swap mutation
ELITE_COUNT = 2          # best individuals copied unchanged to the next generation
STALL_LIMIT = 50         # generations without improvement before a restart
WEIGHT_EVERY = 3         # how often unsatisfied cages get a bigger penalty



def copy_individual(individual):
    """Return an independent copy of an individual (rows are copied too)."""
    return [row[:] for row in individual]


def create_individual(size):
    """Create one random individual: every row is a shuffled list of 1..size."""
    return [random.sample(range(1, size + 1), size) for _ in range(size)]


def create_population(size, population_size):
    """Create the first generation: a list of random individuals."""
    return [create_individual(size) for _ in range(population_size)]


def fixed_cells(puzzle):
    """Single-cell cages: their value is already known."""
    return {tuple(cage.cells[0]): cage.target
            for cage in puzzle.cages if len(cage.cells) == 1}


def apply_fixed_cells(individual, fixed):
    """Move every known value into its cell by swapping inside the row."""
    for (row, column), value in fixed.items():
        other = individual[row].index(value)
        individual[row][column], individual[row][other] = (
            value, individual[row][column])


def increase_weights(puzzle, individual, weights):
    """Make the cages that are still wrong more expensive."""
    for index, cage in enumerate(puzzle.cages):
        values = [individual[row][column] for row, column in cage.cells]
        if not cage_is_satisfied(cage.operation, cage.target, values):
            weights[index] += 1


def calculate_fitness(puzzle, individual, weights=None):
    """Penalty-based fitness: lower is better, 0 means a possible solution.

    fitness = column_conflicts + unsatisfied_cages

    column_conflicts : for every column, (size - number of different values).
    unsatisfied_cages: number of cages that do not match their target.

    Rows need no penalty because every row is already a permutation.
    """
    size = puzzle.size

    column_conflicts = 0
    for column in range(size):
        column_values = {individual[row][column] for row in range(size)}
        column_conflicts += size - len(column_values)

    unsatisfied_cages = 0
    for index, cage in enumerate(puzzle.cages):
        values = [individual[row][column] for row, column in cage.cells]
        if not cage_is_satisfied(cage.operation, cage.target, values):
            unsatisfied_cages += 1 if weights is None else weights[index]

    return column_conflicts + unsatisfied_cages


def tournament_selection(population, fitness_values, tournament_size=None):
    """Pick random individuals and return the best one of them (lowest fitness)."""
    if tournament_size is None:
        tournament_size = TOURNAMENT_SIZE  # read when the function runs
    tournament_size = min(tournament_size, len(population))
    contestants = random.sample(range(len(population)), tournament_size)
    winner = min(contestants, key=lambda index: fitness_values[index])
    return population[winner]


def row_crossover(parent1, parent2):
    """Row-wise crossover: each row of the child is copied from one random parent.

    Rows are never cut in the middle, so every row stays a valid permutation.
    """
    child = []
    for row_index in range(len(parent1)):
        chosen_parent = parent1 if random.random() < 0.5 else parent2
        child.append(chosen_parent[row_index][:])
    return child


def swap_mutation(individual):
    """Swap two cells inside one random row (the individual is changed in place).

    A swap keeps the row a permutation. The caller decides, using
    MUTATION_RATE, whether to call this function.
    """
    size = len(individual)
    if size < 2:
        return  # a row with one cell cannot be swapped

    row = random.randrange(size)
    first, second = random.sample(range(size), 2)
    individual[row][first], individual[row][second] = (
        individual[row][second],
        individual[row][first],
    )


def create_next_generation(population, fitness_values):
    """Build the next generation: elitism, then selection + crossover + mutation.

    The returned list has the same length as `population`.
    """
    # 1. Elitism: copy the best individuals unchanged
    ranked_indexes = sorted(range(len(population)), key=lambda i: fitness_values[i])
    new_population = [
        copy_individual(population[index]) for index in ranked_indexes[:ELITE_COUNT]
    ]

    # 2. Fill the rest with children
    while len(new_population) < len(population):
        parent1 = tournament_selection(population, fitness_values)
        parent2 = tournament_selection(population, fitness_values)

        if random.random() < CROSSOVER_RATE:
            child = row_crossover(parent1, parent2)
        else:
            child = copy_individual(parent1)

        if random.random() < MUTATION_RATE:
            swap_mutation(child)

        new_population.append(child)

    return new_population


# Main solver

def solve_genetic(puzzle, on_progress=None):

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
        "best_generation": None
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

    # ========== Genetic ALGORITHM LOGIC 

    fixed = fixed_cells(puzzle)
    weights = [1] * len(puzzle.cages)
    population = create_population(puzzle.size, POPULATION_SIZE)
    for individual in population:
        apply_fixed_cells(individual, fixed)
    stall = 0                 # generations without improvement
    restart_best = None       # best fitness since the last restart

    best_fitness = None       # best fitness found in ALL generations so far
    best_generation = None    # generation where that best fitness first appeared

    for generation in range(1, MAX_GENERATIONS + 1):

        # Evaluate every individual of this generation
        fitness_values = [
            calculate_fitness(puzzle, individual) for individual in population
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
            solution_grid = copy_individual(generation_best)
            break

        if generation < MAX_GENERATIONS:
            if stall >= STALL_LIMIT:
                # Stuck in a local optimum: start again with new individuals
                population = create_population(puzzle.size, POPULATION_SIZE)
                weights = [1] * len(puzzle.cages)
                stall, restart_best = 0, None
            else:
                if generation % WEIGHT_EVERY == 0:
                    increase_weights(puzzle, generation_best, weights)
                selection_fitness = [
                    calculate_fitness(puzzle, individual, weights)
                    for individual in population
                ]
                population = create_next_generation(population, selection_fitness)
            for individual in population:
                apply_fixed_cells(individual, fixed)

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