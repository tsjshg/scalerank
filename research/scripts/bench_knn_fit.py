"""Compare initial neighbour recall and full fit time on synthetic data."""
from argparse import ArgumentParser
from statistics import median
from time import perf_counter

import numpy as np
from scalerank import ScaleRank, knn


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=32000)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--gaussian", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    if args.gaussian:
        x = rng.normal(size=(args.n, args.d))
    else:
        x = rng.normal(size=(args.n, 8)) @ rng.normal(size=(8, args.d))
    methods = ("exact", "nndescent")
    exact, approx = [knn(x, args.k, method=m, seed=0)[0] for m in methods]
    hits = sum(len(set(a) & set(b)) for a, b in zip(exact, approx))
    print(f"recall@{args.k} = {hits / exact.size:.6f}", flush=True)
    del exact, approx

    times = {m: [] for m in methods}
    for trial in range(args.repeat):
        for method in methods[::(-1) ** trial]:
            model = ScaleRank(knn_method=method, kmax=args.k, random_state=0,
                              n_epochs=args.epochs)
            start = perf_counter()
            y = model.fit_transform(x)
            times[method].append(perf_counter() - start)
            assert np.isfinite(y).all()
    for method, samples in times.items():
        print(f"{method} median fit = {median(samples):.3f}s")


if __name__ == "__main__":
    main()
