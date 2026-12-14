"""Construct one forecast per eligible evening and split by label availability."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

QUESTIONS = ["stress", "fatigue", "mood", "readiness", "soreness"]


def timestamp(value, zone):
    t = pd.Timestamp(str(value).replace(" T", "T").replace(" Z", "Z"))
    if pd.isna(t):
        raise ValueError("Missing timestamp")
    return t.tz_localize(zone) if t.tzinfo is None else t.tz_convert(zone)


def sleeps(path, zone):
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        raw = raw["sleep"]
    nights = {}
    for r in raw:
        if str(r.get("mainSleep", r.get("isMainSleep", False))).lower() not in ("true", "1"):
            continue
        start, end = [timestamp(r[k], zone) for k in ("startTime", "endTime")]
        minutes = float(r["minutesAsleep"])
        if not (0 < minutes <= (end - start).total_seconds() / 60 + 1):
            continue
        if start.hour >= 18 or start.hour < 6:
            day = (start.tz_localize(None) - pd.Timedelta(hours=6)).date()
            # Never resolve duplicate main episodes using their outcome.
            nights[day] = (start, end, minutes) if day not in nights else None
    return {d: v for d, v in nights.items() if v is not None}


ZONE = "Europe/Oslo"
FEATURES = [
    "last",
    "mean3",
    "mean7",
    "sd7",
    "count",
    "weekend",
    "rating_mean",
    "good_fraction",
    "rating_count",
    "last_rating",
]
LEVELS = [0.5, 0.8, 0.9]


def features(minutes, ratings, weekday):
    if len(minutes) != 7 or len(ratings) != 7 or not minutes[0] or weekday not in range(7):
        raise ValueError("Provide seven newest-first slots, including last night and weekday 0-6")
    m = [v for v in minutes if v is not None]
    q = [v for v, t in zip(ratings, minutes) if t is not None and v is not None]
    if not all(0 < v <= 1440 for v in m) or not all(v in range(1, 6) for v in q):
        raise ValueError("Invalid sleep history")
    return np.asarray(
        [
            minutes[0],
            np.mean([v for v in minutes[:3] if v is not None]),
            np.mean(m),
            np.std(m),
            len(m),
            int(weekday >= 5),
            np.mean(q) if q else 3,
            np.mean(np.asarray(q) >= 4) if q else 0,
            len(q),
            ratings[0] or 3,
        ],
        float,
    )


def dataset(root):
    rows = []
    for path in sorted(Path(root).glob("p*/fitbit/sleep.json")):
        folder = path.parents[1]
        nights = sleeps(path, ZONE)
        reports = {}
        for r in pd.read_csv(folder / "pmsys/wellness.csv").itertuples():
            t = timestamp(r.effective_time_frame, ZONE)
            day = t.date() - pd.Timedelta(days=1)
            if day not in nights or not 5 <= t.hour < 18 or r.sleep_quality not in range(1, 6):
                continue
            if nights[day][1] <= t and (day not in reports or t < reports[day][0]):
                reports[day] = (t, int(r.sleep_quality))
        for day, (start, end, y) in nights.items():
            cutoff = pd.Timestamp(str(day) + " 18:00", tz=ZONE)
            if start < cutoff:
                continue
            minutes, ratings = [], []
            for lag in range(1, 8):
                past = day - pd.Timedelta(days=lag)
                available = past in nights and nights[past][1] <= cutoff
                minutes.append(nights[past][2] if available else None)
                ratings.append(
                    reports[past][1]
                    if available and past in reports and reports[past][0] < cutoff
                    else None
                )
            if not minutes[0]:
                continue
            t, q = reports.get(day, (pd.NaT, None))
            x = features(minutes, ratings, day.weekday())
            rows.append(
                dict(
                    user=folder.name,
                    time=cutoff,
                    end=end,
                    report=t,
                    minutes=y,
                    quality=q,
                    **dict(zip(FEATURES, x)),
                )
            )
    return pd.DataFrame(rows).sort_values(["time", "user"]).reset_index(drop=True)


def partition(d):
    dates = sorted(d.time.unique())
    a, b = [dates[int(len(dates) * v)] for v in (0.6, 0.8)]

    def split(g, label):
        return (g[g[label] < a], g[(g.time >= a) & (g[label] < b)], g[g.time >= b])

    return split(d, "end"), split(d[d.quality.notna()], "report")


def quality_metrics(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    bins = np.minimum((p * 5).astype(int), 4)
    reliability = []
    for i in range(5):
        ix = bins == i
        if ix.any():
            reliability.append(
                dict(bin=i, n=int(ix.sum()), predicted=p[ix].mean(), observed=y[ix].mean())
            )
    return dict(
        brier=np.mean((p - y) ** 2),
        auc=roc_auc_score(y, p) if len(set(y)) > 1 else None,
        logloss=log_loss(y, p, labels=[0, 1]),
        mean_probability=p.mean(),
        ece=sum(r["n"] * abs(r["observed"] - r["predicted"]) for r in reliability) / len(y),
        bins=reliability,
    )
