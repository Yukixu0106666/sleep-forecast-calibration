import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import OUT


def figure():
    q = pd.read_csv(OUT / "reliability.csv")
    d = pd.read_csv(OUT / "intervals.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.65))
    fig.subplots_adjust(left=0.093, right=0.97, top=0.835, bottom=0.18, wspace=0.36)
    for ax, title in [(a, "A   Duration in LifeSnaps"), (b, "B   Sleep quality in PMData")]:
        ax.set_title(title, fontsize=13, pad=15, loc="left", weight="bold", color="black")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10, colors="black")
    # A common vertical scale for deviations makes small coverage differences legible.
    a.axhline(0, ls=":", lw=1, color="black", zorder=0)
    for i, (key, label, mark, fill) in enumerate(
        [
            ("harmonized", "Fixed", "s", "white"),
            ("local30", "Local", "^", "white"),
            ("shrink30", "Shrinkage", "o", "black"),
        ]
    ):
        v = d[d.model == "life_" + key].sort_values("level")
        a.plot(
            np.arange(len(v)) + 0.16 * (i - 1),
            100 * (v.coverage - v.level),
            marker=mark,
            markerfacecolor=fill,
            color="black",
            ls="none",
            label=label,
            markersize=7,
        )
    a.set(
        xlim=(-0.5, 2.5),
        ylim=(-10.5, 2.2),
        xlabel="Target coverage",
        ylabel="Coverage minus target (percentage points)",
    )
    a.set_xticks([0, 1, 2], ["50%", "80%", "90%"])
    a.legend(frameon=False, loc="lower right", fontsize=10)
    b.plot([0, 1], [0, 1], ls=":", color="black", lw=1, zorder=0)
    for key, label, mark, style in [
        ("platt", "Platt", "s", "--"),
        ("pooled_offsets", "Personal offsets", "o", "-"),
    ]:
        v = q[q.model == "original_" + key]
        h = v[v.n > 1]
        b.plot(h.predicted, h.observed, marker=mark, ls=style, color="black", label=label, lw=1.3)
        for x in v.itertuples():
            if x.n == 1:
                b.scatter(
                    x.predicted, x.observed, marker=mark, facecolor="white", edgecolor="black"
                )
    b.set(
        xlim=(0, 1), ylim=(-0.04, 1), xlabel="Predicted probability", ylabel="Fraction rated 4 or 5"
    )
    b.legend(frameon=False, loc="upper left", fontsize=10)
    fig.savefig(OUT / "calibration.png", dpi=200, facecolor="white")
    plt.close(fig)
