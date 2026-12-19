# Translation process simulator

Simulate stationary time series with different marginal distributions and specified simultaneous Pearson correlations. Each channel follows a latent Gaussian AR(1) process and a monotone quantile transformation.

## Run a simulation

```sh
python -m pip install -e .
python simulate.py examples/three_channel.json --size 20000 --seed 407 --out results
python -m unittest discover -v
```

Use Python 3.9 or later. The installed command is `translation-process-simulator`. The [configuration](examples/three_channel.json) lists the margins in column order. Available families are normal, lognormal, gamma and standardized Student t with more than two degrees of freedom.

- `observed_pearson` specifies correlations after transformation.
- `latent_ar` specifies lag-one coefficients before transformation.
- `results/series.csv` contains the simulated channels. `results/diagnostics.json` compares requested and empirical quantiles and reports both kinds of correlations.

## Why a correlation request can fail

The solver uses Gauss–Hermite quadrature and scalar root finding for each pair. It checks the resulting Gaussian correlation matrix and then the innovation covariance needed for stationarity. A poor marginal variance check stops calibration. Increase `--order` for difficult tails. Passing the check alone does not bound the remaining integration error.

[One example](examples/infeasible.json) requests an impossible pair. [Another](examples/jointly_infeasible.json) requests three lognormal correlations of −0.30. Every pair works in isolation, but the required Gaussian correlation matrix has a negative eigenvalue. Both inputs should produce an error.

## Work in blocks

The CLI keeps the full series for diagnostics. For long runs use the block iterator, which carries the last latent state across blocks.

```python
from translation_series import make_margin, simulate_blocks

margins = [make_margin({"family": "student_t", "df": 5})]
for observations, states in simulate_blocks(margins, [[1]], [0.5], 100000, seed=407):
    print(len(observations), observations.mean())
```

An open question is how to request lag correlations on the observed scale while keeping the innovation matrix feasible.

## Data and attribution

The simulation uses synthetic inputs. The optional `python air_check.py` summarizes the bundled [New York air quality readings](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html) from the R datasets collection. Adjacent-day statistics skip missing pairs. Only `--refresh` fetches a fresh copy from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv).

Background reading includes Richardson, *Spatial generalized linear models with non-Gaussian translation processes* (2022). The [MIT license](LICENSE) covers the code. The third-party air quality data are excluded.
