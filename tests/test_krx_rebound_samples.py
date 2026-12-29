"""표본·정답 계약: 신호는 그날까지의 데이터만 쓰고, 정답은 결과가 확정된 표본에만 붙는다."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from krx_rebound_samples import ENTRY_LAG, HORIZON, build_samples, find_rebounds

FALL = 300   # 이 날까지 200 -> 100 하락
EVENT = 305  # 하루 2%씩 올라 저점 대비 10%를 처음 넘는 날


def _stock(after, n=600):
    """200에서 100까지 떨어진 뒤 10.4% 반등하고, 이후 가격은 after가 정한다."""
    close = np.concatenate([np.linspace(200, 100, FALL + 1), 100 * 1.02 ** np.arange(1, 6)])
    close = np.concatenate([close, np.full(n - len(close), float(after))])
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0},
        index=pd.bdate_range("2021-01-04", periods=n),
    )


class TestKrxReboundSamples(unittest.TestCase):
    def _only(self, samples):
        self.assertEqual(len(samples), 1)
        return samples.iloc[0]

    def test_rebound_is_found_on_the_day_it_first_qualifies(self):
        self.assertEqual(find_rebounds(_stock(after=110)), [EVENT])

    def test_signal_does_not_change_when_the_future_is_removed(self):
        df = _stock(after=300)
        self.assertEqual(find_rebounds(df.iloc[: EVENT + 1]), [EVENT])
        self.assertEqual(find_rebounds(df.iloc[:EVENT]), [])

    def test_same_stock_gives_one_sample_per_outcome_window(self):
        df = _stock(after=110)
        df.iloc[EVENT + 10 : EVENT + 13, :4] = 95.0  # 신저가 후 재반등
        self.assertEqual(find_rebounds(df), [EVENT])

    def test_breaking_the_high_known_at_signal_is_a_success(self):
        self.assertEqual(self._only(build_samples(_stock(after=250), delisted=False))["y"], 1)

    def test_rebound_that_falls_short_is_a_failure(self):
        self.assertEqual(self._only(build_samples(_stock(after=130), delisted=False))["y"], 0)

    def test_unfinished_window_has_no_answer_even_if_it_already_broke_out(self):
        # 성공만 먼저 확정하면 최근 구간의 성공률이 부풀려진다
        row = self._only(build_samples(_stock(after=250, n=EVENT + 50), delisted=False))
        self.assertEqual(row["status"], "PENDING")
        self.assertTrue(pd.isna(row["y"]))
        self.assertTrue(pd.isna(row["net_return"]))

    def test_delisted_stock_stays_as_a_failure_with_its_real_loss(self):
        row = self._only(build_samples(_stock(after=20, n=EVENT + 50), delisted=True))
        self.assertEqual(row["status"], "DONE")
        self.assertEqual(row["y"], 0)
        df = _stock(after=130, n=EVENT + 50).assign(
            close=lambda d: d["close"].where(np.arange(len(d)) < EVENT + 49, 13.0)
        )
        row2 = self._only(build_samples(df, delisted=True))
        self.assertLess(row2["net_return"], -0.89)

    def test_entry_is_the_open_after_the_data_is_published(self):
        df = _stock(after=130)
        df.iloc[EVENT + ENTRY_LAG, df.columns.get_loc("open")] = 125.0
        row = self._only(build_samples(df, delisted=False))
        self.assertEqual(row["entry_date"], df.index[EVENT + ENTRY_LAG])
        self.assertAlmostEqual(row["net_return"], 130 / 125 - 1 - 0.005, places=7)

    def test_window_ends_after_the_fixed_horizon(self):
        df = _stock(after=130)
        end = EVENT + ENTRY_LAG + HORIZON
        df.iloc[end, df.columns.get_loc("high")] = 999.0  # 기간이 끝난 다음 날의 돌파
        self.assertEqual(self._only(build_samples(df, delisted=False))["y"], 0)
        df.iloc[end - 1, df.columns.get_loc("high")] = 999.0
        self.assertEqual(self._only(build_samples(df, delisted=False))["y"], 1)

    def test_unfillable_entry_halted_is_recorded_but_not_traded(self):
        df = _stock(after=130)
        e = EVENT + ENTRY_LAG
        df.iloc[e, df.columns.get_loc("volume")] = 0.0
        row = self._only(build_samples(df, delisted=False))
        self.assertEqual(row["status"], "UNFILLED")
        self.assertTrue(pd.isna(row["net_return"]))

    def test_unfillable_entry_limit_up_is_recorded_but_not_traded(self):
        df = _stock(after=130)
        e = EVENT + ENTRY_LAG
        df.iloc[e, df.columns.get_loc("open")] = df["close"].iloc[e - 1] * 1.30
        row = self._only(build_samples(df, delisted=False))
        self.assertEqual(row["status"], "UNFILLED")
        self.assertTrue(pd.isna(row["net_return"]))

    def test_short_history_gives_no_samples(self):
        self.assertTrue(build_samples(_stock(after=130).iloc[:200], delisted=False).empty)


if __name__ == "__main__":
    unittest.main()
