import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from comparison import make_groups, windows, metrics, dates, load_stocks

class PipelineChecks(unittest.TestCase):
    def test_five_disjoint_groups_cover_exact_universe(self):
        symbols = [f"S{i:02}" for i in range(50)]
        g = make_groups(symbols, 42)
        small = [set(g[f"Group_{i}_10"]) for i in range(1, 6)]
        self.assertTrue(all(len(s) == 10 for s in small))
        self.assertEqual(set.union(*small), set(symbols))
        self.assertEqual(sum(map(len, small)), len(set.union(*small)))
        self.assertEqual(g, make_groups(symbols, 42))

    def test_history_excludes_own_target(self):
        values = np.arange(120).reshape(30, 4)
        x, target = windows(values, 20)
        self.assertEqual(x.shape, (10, 20, 4))
        self.assertEqual(target.tolist(), list(range(20, 30)))
        np.testing.assert_array_equal(x[0], values[:20])
        np.testing.assert_array_equal(x[-1], values[9:29])
        self.assertFalse(np.any(x[0, :, 0] == values[20, 0]))

    def test_dates_day_first_and_iso(self):
        result = dates(["02/03/2017", "2017-03-02"])
        self.assertTrue(result.eq(pd.Timestamp("2017-03-02")).all())

    def test_metrics_known_errors(self):
        out = metrics(np.array([10., 20.]), np.array([12., 18.]),
                      np.array([9., 21.]))
        self.assertEqual(out["MAE"], 2)
        self.assertEqual(out["RMSE"], 2)
        self.assertEqual(out["Direction_percent"], 100)

    def test_reject_wrong_company_count(self):
        with self.assertRaises(ValueError):
            make_groups(["A"] * 50, 42)

    def test_original_arff_and_duplicate_rejection(self):
        text = ("\n".join("@ATTRIBUTE " + c + " STRING" for c in
                          ["SYMBOL","SERIES","OPEN","HIGH","LOW","CLOSE","TIMESTAMP"])
                + "\n@DATA\nA,EQ,10,12,9,11,2017-03-02\n")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "dataset.txt"
            p.write_text(text, encoding="utf-8")
            frame, invalid = load_stocks(p)
            self.assertEqual(len(frame), 1)
            self.assertEqual(invalid, 0)
            self.assertEqual(frame.DATE.iloc[0], pd.Timestamp("2017-03-02"))
            p.write_text(text + "A,EQ,10,12,9,11,2017-03-02\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_stocks(p)

if __name__ == "__main__":
    unittest.main()

