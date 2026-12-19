# Translation process simulator

The [three-channel example](examples/three_channel.json) pairs a gamma flow series with a lognormal load series and a normal offset. It asks for a Pearson correlation of 0.35 between flow and load at the same time step.

```sh
python -m pip install -e .
python simulate.py examples/three_channel.json --size 20000 --seed 407 --out results
```

This run gives a sample correlation of 0.359. The simulated values are in `results/series.csv`. See `results/diagnostics.json` for the correlations and marginal quantiles.

Two settings in the JSON refer to different scales. `observed_pearson` applies to the output series. `latent_ar` controls the Gaussian AR(1) processes before the quantile transformation. For example, load has a latent coefficient of 0.61 and a sample lag-one correlation of about 0.55 after transformation.

## Two requests that fail

- [infeasible.json](examples/infeasible.json) asks for a correlation of −0.8 between two lognormal variables. With these margins the lowest possible correlation is about −0.368.
- [jointly_infeasible.json](examples/jointly_infeasible.json) asks for −0.30 between each pair of three lognormal variables. Each pair works on its own. Together they require a Gaussian correlation matrix with a negative eigenvalue.

Calibration uses Gauss–Hermite quadrature for each pair, then checks the full correlation matrix and the innovation covariance. If the quadrature misses too much variance in a heavy tail, try increasing `--order`.

## Long runs

The command keeps the entire series for diagnostics. `simulate_blocks` carries the last Gaussian state from one block to the next. This example uses a standardized Student t margin, which requires more than two degrees of freedom.

```python
from translation_series import make_margin, simulate_blocks

margins = [make_margin({"family": "student_t", "df": 5})]
for observations, states in simulate_blocks(margins, [[1]], [0.5], 100000, seed=407):
    print(len(observations), observations.mean())
```

## Data and references

`python air_check.py` summarizes the 1973 [New York air quality data](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html) included here. Lag calculations skip gaps in the daily records. Add `--refresh` to download the CSV from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv).

For a spatial application, see [Richardson (2022)](https://doi.org/10.1007/s13253-021-00458-y). The [MIT license](LICENSE) covers the code and excludes the air quality data.

The package requires Python 3.9+ and installs `translation-process-simulator`. Run the tests with `python -m unittest discover -v`.
