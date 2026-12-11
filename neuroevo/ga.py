"""Genetic algorithm operators for neuroevolution."""
import numpy as np


def tournament_select(fitness, k=4, rng=None):
    rng = rng or np.random.default_rng()
    idx = rng.integers(0, len(fitness), size=k)
    return int(idx[np.argmax(fitness[idx])])


def crossover(a, b, rate=0.7, rng=None):
    rng = rng or np.random.default_rng()
    if rng.random() > rate:
        return a.copy()
    mask = rng.random(len(a)) < 0.5
    child = a.copy()
    child[mask] = b[mask]
    return child


def mutate(genome, rate=0.1, sigma=0.3, rng=None):
    rng = rng or np.random.default_rng()
    g = genome.copy()
    mask = rng.random(len(g)) < rate
    g[mask] += rng.normal(0, sigma, size=mask.sum())
    return g


def evolve(pop, fitness, elite=5, tournament=4, crossover_rate=0.7,
           mut_rate=0.1, mut_sigma=0.3, immigrants=0.05, rng=None):
    """Create next generation. pop is (N, G) array, fitness is (N,)."""
    rng = rng or np.random.default_rng()
    N, G = pop.shape
    order = np.argsort(-fitness)
    next_pop = np.empty_like(pop)

    # elitism
    for i in range(min(elite, N)):
        next_pop[i] = pop[order[i]]

    n_imm = int(N * immigrants)
    for i in range(elite, N - n_imm):
        p1 = tournament_select(fitness, tournament, rng)
        p2 = tournament_select(fitness, tournament, rng)
        child = crossover(pop[p1], pop[p2], crossover_rate, rng)
        child = mutate(child, mut_rate, mut_sigma, rng)
        next_pop[i] = child

    for i in range(N - n_imm, N):
        next_pop[i] = rng.normal(0, 0.5, size=G)

    return next_pop
