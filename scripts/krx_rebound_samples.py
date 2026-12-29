"""Rebound samples and their answers for one stock.

Definitions are frozen in docs/superpowers/specs/2026-12-29-krx-rebound-52w-design.md.
Migrated from gjhVV/krx-rebound-research (research-only; never wired into KIS trading).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = 252             # 52주
LOW_WITHIN = 20        # 52주 저점이 최근 20거래일 안에 있어야 함
MIN_DRAWDOWN = 0.30    # 그 저점이 52주 고점보다 30% 이상 낮아야 함
MIN_REBOUND = 0.10     # 저점 대비 종가 10% 이상 상승
HORIZON = 120          # 진입일을 포함한 결과 확인 기간
ENTRY_LAG = 2          # 신호일 t의 데이터가 t+1 시가 이후 공개된다고 보고 t+2 시가에 진입
ROUND_TRIP_COST = 0.005
LIMIT_UP = 0.295       # 가격제한폭 30%, 호가 단위 반올림 감안

COLUMNS = ["signal_date", "entry_date", "end_date", "high_52w", "status", "y", "net_return"]


def find_rebounds(df: pd.DataFrame) -> list[int]:
    """Row positions of rebound signals. Row t is decided from rows <= t only."""
    high = df["high"].rolling(YEAR).max()
    low = df["low"].rolling(YEAR).min()
    recent_low = df["low"].rolling(LOW_WITHIN).min()
    on = (
        (recent_low <= low)
        & (low <= high * (1 - MIN_DRAWDOWN))
        & (df["close"] >= low * (1 + MIN_REBOUND))
        & (df["volume"] > 0)
    ).to_numpy()
    events: list[int] = []
    for t in np.flatnonzero(on & ~np.concatenate(([False], on[:-1]))):
        # 앞 표본의 결과 기간과 겹치면 같은 상승을 두 번 세게 된다
        if not events or t >= events[-1] + ENTRY_LAG + HORIZON:
            events.append(int(t))
    return events


def build_samples(df: pd.DataFrame, delisted: bool) -> pd.DataFrame:
    """One row per rebound of a split-adjusted daily OHLCV frame that ends today or at delisting.

    status: DONE (answer known), PENDING (window still open), UNFILLED (could not buy at the entry open).
    """
    high52 = df["high"].rolling(YEAR).max()
    rows = []
    for t in find_rebounds(df):
        entry, end = t + ENTRY_LAG, t + ENTRY_LAG + HORIZON - 1
        row = dict.fromkeys(COLUMNS)
        row.update(signal_date=df.index[t], high_52w=float(high52.iloc[t]), y=np.nan, net_return=np.nan)
        if entry >= len(df):
            row["status"] = "UNFILLED" if delisted else "PENDING"
        else:
            row["entry_date"] = df.index[entry]
            price = float(df["open"].iloc[entry])
            if df["volume"].iloc[entry] <= 0 or price >= df["close"].iloc[entry - 1] * (1 + LIMIT_UP):
                row["status"] = "UNFILLED"
            elif end >= len(df) and not delisted:
                row["status"] = "PENDING"
            else:
                window = df.iloc[entry : end + 1]
                row.update(
                    status="DONE",
                    end_date=window.index[-1],
                    y=int(window["high"].max() > row["high_52w"]),
                    net_return=float(window["close"].iloc[-1]) / price - 1 - ROUND_TRIP_COST,
                )
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)
