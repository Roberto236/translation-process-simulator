import argparse
import json
from pathlib import Path

import numpy as np

from .translation import calibrate, make_margin, simulate


def diagnostics(values, latent, margins):
    return {
        "observed_pearson": np.atleast_2d(np.corrcoef(values, rowvar=False)).tolist(),
        "observed_lag1": [float(np.corrcoef(x[1:], x[:-1])[0, 1]) for x in values.T],
        "latent_lag1": [float(np.corrcoef(x[1:], x[:-1])[0, 1]) for x in latent.T],
        "marginal_quantiles": {
            str(q): {
                "sample": np.quantile(values, q, axis=0).tolist(),
                "requested": [float(margin.ppf(q)) for margin in margins],
            }
            for q in (0.1, 0.5, 0.9, 0.99)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=407)
    parser.add_argument("--order", type=int, default=32, help="Gauss-Hermite quadrature order")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.size < 3:
        parser.error("at least three observations required for diagnostics")
    spec = json.loads(args.config.read_text())
    names = list(spec["margins"])
    try:
        margins = [make_margin(spec["margins"][name]) for name in names]
        latent_corr, bounds = calibrate(margins, spec["observed_pearson"], order=args.order)
        values, latent = simulate(margins, latent_corr, spec["latent_ar"], args.size, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    report = diagnostics(values, latent, margins)
    report.update(
        seed=args.seed,
        size=args.size,
        quadrature_order=args.order,
        latent_ar=spec["latent_ar"],
        names=names,
        target_pearson=spec["observed_pearson"],
        latent_correlation=latent_corr.tolist(),
        pairwise_bounds=bounds,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.out / "series.csv",
        np.column_stack((np.arange(args.size), values)),
        delimiter=",",
        header="step," + ",".join(names),
        comments="",
        fmt=["%d"] + ["%.9g"] * len(names),
    )
    (args.out / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(np.round(report["observed_pearson"], 3))
