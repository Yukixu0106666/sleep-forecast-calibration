"""Frozen point models, probability recalibration and duration intervals."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .intervals import radius, shrink_radius


def indicators(train, target):
    users = np.asarray(train.user.unique())
    return [g.user.to_numpy()[:, None] == users[None, :] for g in (train, target)]


def linear(train, target, cols, binary, mode="global"):
    """Fit only on train. Return logits or minutes, ordered as target."""
    if mode == "individual":
        result = pd.Series(index=target.index, dtype=float)
        for u, group in target.groupby("user"):
            local = train[train.user == u]
            if len(local) == 0:
                result.loc[group.index] = linear(train, group, cols, binary)
            elif binary and (local.quality >= 4).nunique() == 1:
                result.loc[group.index] = logit(((local.quality >= 4).sum() + 1) / (len(local) + 2))
            else:
                result.loc[group.index] = linear(local, group, cols, binary)
        return result.to_numpy()
    fill = train[cols].median().fillna(0)

    def design(g):
        x = g[cols]
        return np.c_[x.fillna(fill).to_numpy(float), x.isna().to_numpy(float)]

    scaler = StandardScaler().fit(design(train))
    a, b = [scaler.transform(design(g)) for g in (train, target)]
    if mode == "pooled_offsets":
        ia, ib = indicators(train, target)
        a, b = np.c_[a, 2 * ia], np.c_[b, 2 * ib]
    elif mode != "global":
        raise ValueError(mode)
    if binary:
        return (
            LogisticRegression(C=0.2, max_iter=2000).fit(a, train.quality >= 4).decision_function(b)
        )
    return Ridge(alpha=10).fit(a, train.minutes).predict(b)


def calibrate(cal, test, z, w):
    y = (cal.quality >= 4).to_numpy(int)

    def logistic(a, b):
        return LogisticRegression(C=1, max_iter=2000).fit(a, y).predict_proba(b)[:, 1]

    out = dict(raw=expit(w), platt=logistic(z[:, None], w[:, None]))
    out["isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(expit(z), y).predict(expit(w))

    def beta_x(s):
        return np.c_[-np.logaddexp(0, -s), np.logaddexp(0, s), np.ones(len(s))]

    x = beta_x(z)

    def objective(v):
        a = x @ v
        return (
            np.sum(np.logaddexp(0, a) - y * a) + 0.5 * v[:2] @ v[:2],
            x.T @ (expit(a) - y) + np.r_[v[:2], 0],
        )

    fit = minimize(
        objective, [1.0, 1.0, 0.0], jac=True, bounds=[(0, None), (0, None), (None, None)]
    )
    if not fit.success:
        raise ValueError(fit.message)
    out["beta"] = expit(beta_x(w) @ fit.x)
    ia, ib = indicators(cal, test)
    out["pooled_offsets"] = logistic(np.c_[z, ia], np.c_[w, ib])
    return out


def intervals(cal, test, errors, test_errors, level):
    """Rolling uses prior *revealed* errors only. All other radii are frozen."""
    global_r = radius(errors, level)
    out = {"global": np.full(len(test), global_r)}
    personal, shrink, rolling = [], [], []
    past = pd.concat(
        [cal[["user", "end"]].assign(err=errors), test[["user", "end"]].assign(err=test_errors)]
    ).sort_values("end")
    history = {u: g for u, g in past.groupby("user")}
    for row in test.itertuples():
        local = errors[cal.user.to_numpy() == row.user]
        personal.append(
            radius(local, level) if np.ceil((len(local) + 1) * level) <= len(local) else global_r
        )
        shrink.append(shrink_radius(local, global_r, level, tau=10))
        g = history[row.user]
        recent = g.loc[g.end < row.time, "err"].tail(30).to_numpy()
        rolling.append(shrink_radius(recent, global_r, level, tau=10))
    return {
        **out,
        "personal": np.array(personal),
        "shrink10": np.array(shrink),
        "rolling30_shrink10": np.array(rolling),
    }


def transferred_radii(g, errors, source, level, tau=10):
    """Apply the frozen source radius or adapt after observing previous target dates."""
    global_r = radius(source, level)
    personal, shrunk = np.full(len(g), global_r), np.full(len(g), global_r)
    for ids in g.groupby("user").indices.values():
        ordered = ids[np.argsort(g.time.to_numpy()[ids])]
        for i, idx in enumerate(ordered):
            past = errors[ordered[max(0, i - 30) : i]]
            if np.ceil((len(past) + 1) * level) <= len(past):
                personal[idx] = radius(past, level)
            shrunk[idx] = shrink_radius(past, global_r, level, tau)
    return {"local30": personal, "shrink30": shrunk}
