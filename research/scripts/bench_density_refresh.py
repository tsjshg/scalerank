"""Time complete density-enabled fits, including graph construction."""
from hashlib import sha256
from statistics import median
from time import perf_counter

import numpy as np
from scalerank import ScaleRank


def main():
    print("points epochs refreshes median_ms output_sha256")
    for n, epochs, frac, interval in [(2048, 12, 1, 1), (8000, 12, 1, 1),
                                      (16000, 12, 1, 1), (8000, 100, 0.3, 10)]:
        x = np.random.default_rng(1).normal(size=(n, 12))
        times = []
        for _ in range(5):
            model = ScaleRank(random_state=42, n_epochs=epochs, kmax=30, dens_lambda=1,
                              dens_own=True, dens_frac=frac, dens_refresh=interval)
            start = perf_counter()
            y = model.fit_transform(x)
            times.append(perf_counter() - start)
        digest = sha256(y.tobytes())
        digest.update(np.asarray(model.loss_history_).tobytes())
        digest.update(np.float64(model.dens_corr_).tobytes())
        print(n, epochs, int(epochs * frac / interval), round(median(times) * 1000, 2),
              digest.hexdigest())


if __name__ == "__main__":
    main()
