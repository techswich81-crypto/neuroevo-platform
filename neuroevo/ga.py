"""Genetic algorithm: elitism + tournament selection + crossover + gaussian mutation
+ random immigrants + simple self-adapting mutation strength. Pure evolution, no gradients."""
import numpy as np


class Evolver:
    def __init__(self, n_params, pop_size=200, elite=5, tournament=4, crossover_rate=0.7,
                 mut_rate=0.1, mut_sigma=0.3, immigrants=0.05, init_fn=None, seed=None,
                 sigma_min=0.02, sigma_max=1.0):
        self.n = n_params
        self.pop_size = pop_size
        self.elite = min(elite, pop_size)
        self.k = max(1, tournament)
        self.cr = crossover_rate
        self.mut_rate = mut_rate
        self.sigma = mut_sigma
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        self.immigrants = immigrants
        self.init_fn = init_fn
        self.rng = np.random.default_rng(seed)
        self.best_seen = -np.inf
        self.stagnation = 0

    def _crossover(self, a, b):
        if self.rng.random() < 0.5:                      # uniform
            m = self.rng.random(self.n) < 0.5
            return np.where(m, a, b)
        alpha = self.rng.random()                        # arithmetic blend
        return alpha * a + (1 - alpha) * b

    def _mutate(self, g):
        m = self.rng.random(self.n) < self.mut_rate
        g[m] += self.rng.normal(0.0, self.sigma, int(m.sum()))
        return g

    def _adapt(self, best):
        if best > self.best_seen:
            self.best_seen, self.stagnation = best, 0
            self.sigma = max(self.sigma_min, self.sigma * 0.97)
        else:
            self.stagnation += 1
            if self.stagnation >= 8:                     # stuck -> explore more
                self.sigma = min(self.sigma_max, self.sigma * 1.15)
                self.stagnation = 0

    def evolve(self, pop, fit):
        fit = np.nan_to_num(np.asarray(fit, dtype=np.float64), nan=-1e18)
        order = np.argsort(-fit)
        pop, fit = pop[order], fit[order]               # sorted: lower index = fitter
        self._adapt(float(fit[0]))
        n = len(pop)
        new = np.empty_like(pop)
        e = self.elite
        new[:e] = pop[:e]                                # elitism (unmutated)
        n_imm = int(n * self.immigrants) if self.init_fn else 0
        for i in range(e, n - n_imm):
            a = int(self.rng.integers(0, n, self.k).min())   # tournament winner
            b = int(self.rng.integers(0, n, self.k).min())
            child = self._crossover(pop[a], pop[b]) if self.rng.random() < self.cr else pop[a].copy()
            new[i] = self._mutate(np.array(child, dtype=np.float64))
        for i in range(n - n_imm, n):
            new[i] = self.init_fn()
        return new
