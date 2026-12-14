"""Rebuild the study or audit its published aggregate tables."""

import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd

from sleepstudy import download, lifesnaps, plot, run
from sleepstudy.features import OUT, ROOT, prepare


def inputs(fetch):
    for entry in Path("inputs.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        path = Path("data") / name
        if not path.is_file() and fetch:
            print("Downloading", name, flush=True)
            for attempt in range(3):
                try:
                    if path == lifesnaps.DAILY:
                        lifesnaps.download()
                    else:
                        download.fetch(ROOT, path.relative_to(ROOT).as_posix())
                    break
                except (OSError, ValueError) as exc:
                    if attempt == 2:
                        raise RuntimeError(
                            f"Could not retrieve {name}. See README for manual setup."
                        ) from exc
                    time.sleep(3 * (attempt + 1))
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Use python reproduce.py --download or see README.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(
                f"Unexpected file contents: {path}. Check source version and line endings."
            )


def check(folder):
    def frame(key):
        return pd.read_csv(folder / (key + ".csv"))

    def row(key, name):
        f = frame(key)
        if key == "intervals":
            f = f[f.level == 0.8]
        return f.set_index("model").loc[name]

    for key, name, col, value in [
        ("duration", "original_offset", "mae", 50.95),
        ("quality", "original_pooled_offsets", "brier", 0.1739),
        ("quality", "original_pooled_offsets", "within_auc", 0.4442),
        ("duration", "life_harmonized", "mae", 64.17),
        ("intervals", "life_shrink30", "coverage", 0.8022),
        ("thresholds", "original_offset", "within_30", 107),
        ("thresholds", "weekly", "within_30", 91),
    ]:
        actual = row(key, name)[col]
        if round(actual, 2 if col == "mae" else 4) != value:
            raise ValueError((key, name, col, value, actual))
        print(f"{name} {col}: {actual:.4f}")
    if folder == OUT:
        for expected in sorted(Path("reference").glob("*.csv")):
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / expected.name),
                pd.read_csv(expected),
                rtol=1e-5,
                atol=1e-6,
                check_exact=False,
            )
        print("Aggregate CSVs match reference tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--download", action="store_true", help="Download missing inputs before running"
    )
    options.add_argument(
        "--check-reference", action="store_true", help="Check stored summary values only"
    )
    args = parser.parse_args()
    if args.check_reference:
        check(Path("reference"))
    else:
        inputs(args.download)
        OUT.mkdir(exist_ok=True)
        prepare().to_csv(OUT / "cohort.csv", index=False)
        run.report()
        plot.figure()
        check(OUT)
