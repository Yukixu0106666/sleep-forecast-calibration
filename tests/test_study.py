import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sleepstudy.features import intraday
from sleepstudy.models import intervals, linear, transferred_radii
from sleepstudy.run import FEATURES, external_panel, fit, load, pairs, partition


class StudyTests(unittest.TestCase):
    def test_sensor_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.json"
            path.write_text(
                json.dumps(
                    [
                        dict(dateTime="2020-02-01 " + t, value=v)
                        for t, v in [("17:59:00", 3), ("18:00:00", 999), ("18:15:00", 9)]
                    ]
                )
            )
            self.assertEqual(list(intraday(path)[0].values()), [3])

    def test_lag_across_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "life.csv"
            path.write_text(
                "id,date,minutesAsleep\na,2021-02-01,400\na,2021-02-03,500\na,2021-02-04,300\n"
            )
            panel = external_panel(path)
            self.assertEqual(len(panel), 1)
            self.assertEqual(panel.iloc[0][["last", "mean7", "minutes"]].tolist(), [500, 450, 300])

    def test_revealed_errors(self):
        g = pd.DataFrame(dict(time=pd.date_range("2020-01-01", periods=9), user=["u"] * 9))
        g["end"] = g.time + pd.Timedelta(hours=12)
        past = g.iloc[:5]
        test = g.iloc[5:]
        a = intervals(past, test, np.ones(5), np.ones(4), 0.8)
        b = intervals(past, test, np.ones(5), np.array([90, 90, 90, 90]), 0.8)
        self.assertEqual(a["rolling30_shrink10"][0], b["rolling30_shrink10"][0])
        self.assertGreater(b["rolling30_shrink10"][-1], 1)
        for key in ("global", "personal", "shrink10"):
            np.testing.assert_equal(a[key], b[key])

    def test_transfer_no_future_or_cross_user(self):
        d = pd.DataFrame(
            dict(time=pd.date_range("2021-01-01", periods=10), user=["u"] * 5 + ["v"] * 5)
        )
        x = transferred_radii(d, np.array([3.0] * 4 + [90.0] + [1.0] * 5), np.ones(20), 0.8)
        np.testing.assert_allclose(x["shrink30"], [1] * 4 + [22 / 14] + [1] * 5)

    @unittest.skipUnless(Path("outputs/cohort.csv").exists(), "Run the experiment for cohort tests")
    def test_unseen_subject(self):
        tr, cal, test = partition(load())[0]
        g = test[test.user == test.user.iloc[0]]
        a, b = fit((tr, cal, g), FEATURES, False, holdout=True)
        for frame in (tr.copy(), cal.copy()):
            frame.loc[frame.user == g.user.iloc[0], "minutes"] += 1000
            other = (frame, cal, g) if len(frame) == len(tr) else (tr, frame, g)
            np.testing.assert_allclose([a, b], fit(other, FEATURES, False, holdout=True))

    def test_offsets_and_ordering(self):
        g = pd.DataFrame(dict(user=["a", "a", "b", "b"], quality=[4, 2, 5, 1]))
        x = pairs(g, np.array([0.4, 0.5, 0.8, 0.7]))
        self.assertEqual(x["within_auc"], 0.5)
        self.assertEqual(x["within_pairs"], 2)
        self.assertEqual(x["total_pairs"], 4)

    @unittest.skipUnless(Path("outputs/cohort.csv").exists(), "Run the experiment for cohort tests")
    def test_test_labels_do_not_affect_fit(self):
        tr, _, te = partition(load())[0]
        test = te.copy()
        v = linear(tr, test, FEATURES, False, "pooled_offsets")
        test.minutes += 10000
        np.testing.assert_allclose(v, linear(tr, test, FEATURES, False, "pooled_offsets"))

    @unittest.skipUnless(Path("outputs/cohort.csv").exists(), "Run the experiment for cohort tests")
    def test_label_cutoffs(self):
        for groups, label in zip(partition(load()), ["end", "report"]):
            train, cal, test = groups
            self.assertLess(train[label].max(), cal.time.min())
            self.assertLess(cal[label].max(), test.time.min())
