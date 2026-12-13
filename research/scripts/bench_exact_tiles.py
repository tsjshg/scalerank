"""Time exact searches and short fits with the installed ScaleRank build."""
from statistics import median
from time import perf_counter

import numpy as np
from scalerank import ScaleRank, knn


def measure(fn):
    samples = []
    for _ in range(5):
        start = perf_counter()
        result = fn()
        samples.append(perf_counter() - start)
        del result
    return median(samples) * 1000


def main():
    print("n d k exact_ms")
    for d in (2, 8, 32, 50, 64, 128, 512):
        n = 4000 if d == 512 else 8000
        k = 100 if d == 32 else 30
        x = np.random.default_rng(1).normal(size=(n, d))
        elapsed = measure(lambda: knn(x, k, method="exact"))
        print(n, d, k, round(elapsed, 2))

    print("n d kmax fit_30_epochs_ms")
    for d in (32, 128):
        x = np.random.default_rng(1).normal(size=(8000, d))
        model = ScaleRank(random_state=42, n_epochs=30, kmax=30)
        print(8000, d, 30, round(measure(lambda: model.fit_transform(x)), 2))

    model = ScaleRank(random_state=42, n_epochs=30, kmax=30, dens_lambda=1,
                      dens_own=True, dens_frac=1, dens_refresh=3)
    x = np.random.default_rng(1).normal(size=(8000, 32))
    print("fit with 10 density refreshes (ms)", round(measure(lambda: model.fit_transform(x)), 2))


if __name__ == "__main__":
    main()
