"""Chronological, held-out participant and external sleep forecasting experiments."""

import numpy as np
import pandas as pd

from .cohort import FEATURES, LEVELS, ZONE, features, partition, quality_metrics
from .features import GROUPS, OUT
from .intervals import radius, score
from .lifesnaps import DAILY
from .models import calibrate, intervals, linear, transferred_radii

FULL = sum(GROUPS.values(), [])
SHARED = GROUPS["history"][:5]


def load():
    d = pd.read_csv(OUT / "cohort.csv")
    for key in ["time", "end", "report"]:
        d[key] = pd.to_datetime(d[key], utc=True, format="mixed").dt.tz_convert(ZONE)
    return d


def external_panel(path=DAILY):
    data = pd.read_csv(path, usecols=["id", "date", "minutesAsleep"], parse_dates=["date"])
    if data.duplicated(["id", "date"]).any():
        raise ValueError("Expected unique daily records")
    rows = []
    for u, g in data[data.minutesAsleep.between(1, 1440)].groupby("id"):
        obs = g.set_index("date").minutesAsleep.to_dict()
        for day, y in sorted(obs.items()):
            lag = [obs.get(day - pd.Timedelta(days=j)) for j in range(1, 8)]
            if lag[0] is None:
                continue
            rows.append(
                dict(
                    user=u,
                    time=day,
                    minutes=y,
                    **dict(zip(SHARED, features(lag, [None] * 7, 0)[:5])),
                )
            )
    return pd.DataFrame(rows)


def pairs(test, p):
    y = (test.quality >= 4).to_numpy()
    u = test.user.to_numpy()
    match = u[y, None] == u[None, ~y]
    delta = p[y, None] - p[None, ~y]
    win = (delta > 0) + 0.5 * (delta == 0)
    per = [win[match & (u[y, None] == uid)].mean() for uid in sorted(set(u[y]) & set(u[~y]))]
    return dict(
        within_pairs=match.sum(),
        total_pairs=match.size,
        within_auc=win[match].mean(),
        between_auc=win[~match].mean(),
        macro_auc=np.mean(per),
        mixed_users=len(per),
    )


def bootstrap(users, delta):
    """Paired, cluster-resampled difference in night-weighted losses."""
    g = pd.DataFrame(dict(user=np.asarray(users), diff=delta)).groupby("user")["diff"]
    idx = np.random.default_rng(680).integers(0, g.ngroups, (5000, g.ngroups))
    sims = g.sum().to_numpy()[idx].sum(axis=1) / g.size().to_numpy()[idx].sum(axis=1)
    lo, hi = np.quantile(sims, [0.025, 0.975])
    return dict(delta=np.mean(delta), lower=lo, upper=hi, users=g.ngroups)


def fit(parts, cols, binary, mode="global", holdout=False):
    train, cal, test = parts
    if holdout:
        pred, adjust = (
            pd.Series(index=test.index, dtype=float),
            pd.Series(index=test.index, dtype=float),
        )
        for user, g in test.groupby("user"):
            independent = (train[train.user != user], cal[cal.user != user], g)
            z, w = fit(independent, cols, binary)
            if binary:
                pred.loc[g.index] = calibrate(independent[1], g, z, w)["platt"]
            else:
                pred.loc[g.index] = w
                adjust.loc[g.index] = radius(abs(independent[1].minutes.to_numpy() - z), 0.8)
        return pred.to_numpy(), adjust.to_numpy()
    fitted = linear(train, pd.concat([cal, test]), cols, binary, mode)
    return np.split(fitted, [len(cal)])


def report():
    d = load()
    dur, qual = partition(d)
    tr, cal, te = dur
    qt, qc, qe = qual
    y = (qe.quality >= 4).to_numpy(int)
    pd.DataFrame(
        [
            dict(
                outcome=outcome,
                split=stage,
                n=len(g),
                participants=g.user.nunique(),
                first=g.time.min().date(),
                last=g.time.max().date(),
            )
            for outcome, parts in [("duration", dur), ("quality", qual)]
            for stage, g in zip(["train", "calibration", "test"], parts)
        ]
    ).to_csv(OUT / "splits.csv", index=False)
    prior = (qt.quality >= 4).mean()
    base = ((qe.good_fraction * qe.rating_count + 3 * prior) / (qe.rating_count + 3)).to_numpy()
    dm, qm, im, ci, bins, per = [], [], [], [], [], []
    saved = te[["user", "time", "minutes", "quality"]].copy()

    def duration(name, g, p):
        e = abs(g.minutes.to_numpy() - p)
        dm.append(
            dict(
                model=name,
                n=len(g),
                users=g.user.nunique(),
                mae=e.mean(),
                rmse=np.sqrt(np.mean(e**2)),
                macro_mae=pd.Series(e).groupby(g.user.to_numpy()).mean().mean(),
            )
        )
        if g is te:
            saved[name + "_minutes"] = p
        return e

    def quality(name, p):
        m = quality_metrics(y, p)
        bins.extend(dict(model=name, **r) for r in m.pop("bins"))
        qm.append(dict(model=name, **m, **pairs(qe, p)))
        saved.loc[qe.index, name + "_prob"] = p
        return (p - y) ** 2

    def interval(name, g, e, r, l=0.8):
        hits = e <= r
        coverage = pd.Series(hits).groupby(g.user.to_numpy()).mean()
        im.append(
            dict(
                model=name,
                level=l,
                n=len(e),
                coverage=hits.mean(),
                width=2 * np.mean(r),
                score=score(e, r, l).mean(),
                macro_gap=abs(coverage - l).mean(),
            )
        )

    def compare(label, g, delta):
        ci.append(dict(comparison=label, **bootstrap(g.user, delta)))

    weekly = duration("weekly", te, te.mean7.to_numpy())
    quality("prevalence", np.full(len(qe), prior))
    history = quality("frequency", base)
    specs = [("original", FEATURES, "global"), ("history", GROUPS["history"], "global")]
    specs += [("minus_" + k, [c for c in FULL if c not in GROUPS[k]], "global") for k in GROUPS]
    specs += [
        ("full", FULL, "global"),
        ("original_offset", FEATURES, "pooled_offsets"),
        ("offset", FULL, "pooled_offsets"),
        ("individual", FULL, "individual"),
    ]
    losses = {}
    for name, cols, mode in specs:
        z, w = fit(dur, cols, False, mode)
        e = duration(name, te, w)
        err = abs(cal.minutes.to_numpy() - z)
        s, t = fit(qual, cols, True, mode)
        probabilities = calibrate(qc, qe, s, t)
        q = quality(name + "_platt", probabilities["platt"])
        losses[name] = (e, q)
        if name in ("original", "original_offset", "full", "offset", "individual"):
            for method, p in probabilities.items():
                if method != "platt":
                    loss = quality(name + "_" + method, p)
                    compare(name + "_" + method + " vs platt", qe, loss - q)
                    if method == "pooled_offsets":
                        compare(name + "_" + method + " vs frequency", qe, loss - history)
            for l in LEVELS:
                radii = intervals(cal, te, err, e, l)
                for method, r in radii.items():
                    interval(name + "_" + method, te, e, r, l)
                    if l == 0.8:
                        saved[name + "_" + method + "_radius80"] = r
                        if method != "global":
                            compare(
                                name + "_" + method + " vs global IS80",
                                te,
                                score(e, r, l) - score(e, radii["global"], l),
                            )
        compare(name + " vs weekly MAE", te, e - weekly)
        compare(name + " platt vs frequency Brier", qe, q - history)
    for name, (e, q) in losses.items():
        compare(name + " vs full MAE", te, e - losses["full"][0])
        compare(name + " vs full Brier", qe, q - losses["full"][1])
    compare(
        "original_offset vs original MAE", te, losses["original_offset"][0] - losses["original"][0]
    )
    compare("offset vs original MAE", te, losses["offset"][0] - losses["original"][0])
    compare("offset vs original_offset MAE", te, losses["offset"][0] - losses["original_offset"][0])
    for name, cols in [("original", FEATURES), ("full", FULL)]:
        p, r = fit(dur, cols, False, holdout=True)
        e = duration("loso_" + name, te, p)
        interval("loso_" + name, te, e, r)
        p, _ = fit(qual, cols, True, holdout=True)
        quality("loso_" + name, p)
    for uid, g in saved.groupby("user"):
        h = g.dropna(subset=["quality"])
        row = dict(user=uid, n=len(g), rated=len(h), good=(h.quality >= 4).sum())
        for name in ("weekly", "original", "original_offset", "full", "offset", "individual"):
            row[name + "_mae"] = abs(g.minutes - g[name + "_minutes"]).mean()
        for name in (
            "frequency",
            "original_platt",
            "original_pooled_offsets",
            "full_platt",
            "full_pooled_offsets",
            "offset_platt",
        ):
            row[name + "_brier"] = ((h[name + "_prob"] - (h.quality >= 4).astype(int)) ** 2).mean()
        for name in ("global", "personal", "shrink10", "rolling30_shrink10"):
            row[name + "_coverage"] = (
                abs(g.minutes - g.full_minutes) <= g["full_" + name + "_radius80"]
            ).mean()
        per.append(row)
    # Fit a separate model and the initial radius exclusively on PMData.
    external = external_panel()
    z = linear(tr, pd.concat([cal, te, external], ignore_index=True), SHARED, False)
    rc = abs(cal.minutes.to_numpy() - z[: len(cal)])
    for g, p, source in [
        (te, z[len(cal) : len(cal) + len(te)], "pm"),
        (external, z[-len(external) :], "life"),
    ]:
        e = duration(source + "_harmonized", g, p)
        f = abs(g.minutes.to_numpy() - g.mean7.to_numpy())
        if source == "life":
            duration("life_weekly", g, g.mean7.to_numpy())
        compare(source + " harmonized vs weekly MAE", g, e - f)
        for l in LEVELS:
            interval(source + "_harmonized", g, e, radius(rc, l), l)
            if source == "life":
                transfer = transferred_radii(g, e, rc, l)
                if l == 0.8:
                    # Sensitivity runs are descriptive. They never tune the primary tau.
                    for tau in (2, 5, 20, 50):
                        alternate = transferred_radii(g, e, rc, l, tau)["shrink30"]
                        interval("life_sensitivity_tau" + str(tau), g, e, alternate, l)
                    compare(
                        "life shrink30 vs local30 IS80",
                        g,
                        score(e, transfer["shrink30"], l) - score(e, transfer["local30"], l),
                    )
                for method, r in transfer.items():
                    interval("life_" + method, g, e, r, l)
                    if l == 0.8:
                        compare(
                            "life " + method + " vs frozen IS80",
                            g,
                            score(e, r, l) - score(e, radius(rc, l), l),
                        )
                        compare(
                            "life " + method + " vs frozen coverage80",
                            g,
                            (e <= r).astype(float) - (e <= radius(rc, l)).astype(float),
                        )
    # The practical 30-minute criterion in section 8 uses unrounded forecasts.
    thresholds = []
    for model in ("weekly", "original", "original_offset", "full", "offset", "individual"):
        error = (saved[model + "_minutes"] - saved.minutes).abs()
        thresholds.append(
            dict(
                model=model,
                n=len(error),
                within_30=int((error <= 30).sum()),
                fraction_30=(error <= 30).mean(),
                within_60=int((error <= 60).sum()),
            )
        )
    for key, rows in dict(
        thresholds=thresholds,
        duration=dm,
        quality=qm,
        intervals=im,
        contrasts=ci,
        reliability=bins,
        participants=per,
    ).items():
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False)
    d[FULL].notna().sum().rename("observed").to_csv(OUT / "availability.csv")
    saved.to_csv(OUT / "predictions.csv", index=False)
    for parts in (dur, qual):
        print([(len(g), g.user.nunique(), g.time.min().date(), g.time.max().date()) for g in parts])
    print(
        "Single class training users",
        qt.groupby("user").quality.apply(lambda x: (x >= 4).nunique() == 1).sum(),
    )
    print("Unknown IDs", set(te.user) - set(tr.user), set(qe.user) - set(qt.user))


if __name__ == "__main__":
    report()
