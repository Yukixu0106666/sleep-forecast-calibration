"""Attach observed context to the original, fixed 18:00 forecast cohort."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import FEATURES, QUESTIONS, ZONE, dataset, sleeps, timestamp

ROOT = Path("data/pmdata")
OUT = Path("outputs")
GROUPS = {
    "history": [c for c in FEATURES if c != "weekend"],
    "calendar": ["weekend", "day_sin", "day_cos"],
    "sleep_detail": ["awake", "efficiency", "deep", "rem", "bed_hour"],
    "wellness": QUESTIONS,
    "cardiac": ["rhr", "rhr_change"],
    "activity": ["steps", "step_records", "calories", "active_yesterday"],
}
DAILY = ["resting_heart_rate", "moderately_active_minutes", "very_active_minutes"]
EXTRA = DAILY + ["steps", "calories"]


def absent(uid, name):
    # Both files return 404 on the public PMData mirror.
    return uid in {"p12", "p13"} and name == "resting_heart_rate"


def intraday(path):
    # The PMData exports use local wall-clock timestamps, one row per minute.
    frame = pd.read_json(path, convert_dates=False)
    if frame.empty:
        return {}, {}
    times = pd.to_datetime(frame.dateTime, format="mixed")
    if times.dt.tz is not None:
        times = times.dt.tz_convert(ZONE).dt.tz_localize(None)
    v = pd.to_numeric(frame.value, errors="coerce")
    v.index = times
    v = v[(times.dt.hour < 18).to_numpy()]
    v = v[~v.index.duplicated()]
    # Step streams are sparse. Measure recorded volume and track sampling density.
    groups = v.groupby(v.index.normalize())
    minimum = 1 if path.stem == "steps" else 720
    return groups.sum(min_count=minimum).to_dict(), groups.count().to_dict()


def load_sensor(folder):
    daily = {}
    for name in DAILY:
        if absent(folder.parent.name, name):
            daily[name] = {}
            continue
        values = {}
        for r in json.loads((folder / (name + ".json")).read_text()):
            day = timestamp(r["dateTime"], ZONE).tz_localize(None).normalize()
            x = r["value"]
            if isinstance(x, dict):
                x = x.get("value")
            if x is not None:
                values[day] = float(x)
        daily[name] = values
    for name in ["steps", "calories"]:
        daily[name], daily[name + "_count"] = intraday(folder / (name + ".json"))
    return daily


def context(folder, cutoffs):
    sensor = load_sensor(folder / "fitbit")
    reports = {}
    for r in pd.read_csv(folder / "pmsys/wellness.csv").itertuples():
        t = timestamp(r.effective_time_frame, ZONE)
        if 5 <= t.hour < 18 and (t.date() not in reports or reports[t.date()][0] < t):
            reports[t.date()] = t, {key: float(getattr(r, key)) for key in QUESTIONS}
    path = folder / "fitbit/sleep.json"
    nights = sleeps(path, ZONE)
    raw = json.loads(path.read_text())
    details = {}
    for r in raw if isinstance(raw, list) else raw["sleep"]:
        if str(r.get("mainSleep", r.get("isMainSleep", False))).lower() not in ("1", "true"):
            continue
        t = timestamp(r["startTime"], ZONE)
        summary = r.get("levels", {}).get("summary", {})
        details[t] = dict(
            awake=r.get("minutesAwake"),
            efficiency=r.get("efficiency"),
            deep=summary.get("deep", {}).get("minutes"),
            rem=summary.get("rem", {}).get("minutes"),
            bed_hour=(t.hour - 18) % 24 + t.minute / 60,
        )
    for ix, cut in cutoffs.items():
        day = cut.tz_localize(None).normalize()
        prev = day - pd.Timedelta(days=1)
        start, end, _ = nights[prev.date()]
        assert end <= cut and start < cut
        angle = 2 * np.pi * day.weekday() / 7
        recent = sensor["resting_heart_rate"]
        rhr = recent.get(prev, np.nan)
        window = [recent[d] for d in pd.date_range(end=prev, periods=7) if d in recent]
        row = dict(
            day_sin=np.sin(angle),
            day_cos=np.cos(angle),
            rhr=rhr,
            rhr_change=rhr - np.mean(window) if window else np.nan,
            active_yesterday=sum(sensor[k].get(prev, np.nan) for k in DAILY[1:]),
            steps=sensor["steps"].get(day),
            step_records=sensor["steps_count"].get(day),
            calories=sensor["calories"].get(day),
        )
        row.update(details[start])
        if day.date() in reports:
            when, answers = reports[day.date()]
            assert when < cut
            row.update(answers)
        yield ix, row


def prepare(root=ROOT):
    d = dataset(root)
    rows = {}
    for uid, g in d.groupby("user"):
        rows.update(context(root / uid, g.time))
    add = pd.DataFrame.from_dict(rows, orient="index")
    return d.join(add, validate="one_to_one")
