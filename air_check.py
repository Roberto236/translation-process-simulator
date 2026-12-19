import argparse
import csv
from datetime import date
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

URL = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv"
CHANNELS = ("Ozone", "Wind", "Temp")


def read_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    days = [date(1973, int(row["Month"]), int(row["Day"])).toordinal() for row in rows]
    values = [
        [float(row[c]) if row[c].strip() not in {"", "NA", "NaN"} else np.nan for c in CHANNELS]
        for row in rows
    ]
    order = np.argsort(days)
    return np.array(days)[order], np.array(values)[order]


def summaries(days, values):
    complete = np.isfinite(values).all(axis=1)
    print(f"Complete same-day rows: {complete.sum()} / {len(days)}")
    print("Same-day Pearson correlations (complete rows)")
    print(np.round(np.corrcoef(values[complete], rowvar=False), 3))
    for channel, series in zip(CHANNELS, values.T):
        present = np.isfinite(series)
        scores = np.full(len(days), np.nan)
        rank = rankdata(series[present])
        scores[present] = ndtri((rank - 0.5) / len(rank))
        adjacent = (np.diff(days) == 1) & present[1:] & present[:-1]
        raw = np.corrcoef(series[:-1][adjacent], series[1:][adjacent])[0, 1]
        normal = np.corrcoef(scores[:-1][adjacent], scores[1:][adjacent])[0, 1]
        print(
            f"{channel:>5}: {adjacent.sum():3d} adjacent pairs; raw {raw:+.3f}, normal scores {normal:+.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "translation_series/data/airquality.csv",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        with urlopen(URL, timeout=25) as response:
            body = response.read()
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_bytes(body)
    summaries(*read_rows(args.data))
