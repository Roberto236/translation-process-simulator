# Translation series

```sh
python -m pip install -r requirements.txt
python simulate.py examples/three_channel.json
python air_check.py
python -m unittest
```

- JSON specifies same-time Pearson correlations on the observed scale and AR coefficients on the latent scale.
- `examples/infeasible.json` checks rejection of an unattainable correlation.
- `python air_check.py --refresh` downloads the [1973 New York air-quality data](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/airquality.html). Lag summaries skip gaps between observations.
- Next: calibrate observed lag correlations and simulate in chunks.

Background: Richardson, _Spatial generalized linear models with non-Gaussian translation processes_ (2022).
