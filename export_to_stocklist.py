import json
import os
import pandas as pd


DEFAULT_OUTPUT_PATH = os.path.join("data", "latest_flow.json")

OUTPUT_COLUMNS = [
    "code",
    "name",
    "market",
    "close",
    "diff",
    "change_pct",
    "market_value",
    "foreign_streak",
    "inst_streak",
    "indiv_streak",
    "foreign_5d",
    "inst_5d",
    "indiv_5d",
    "sparkline",
]


def _to_float(value, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        num = float(value)
        return default if pd.isna(num) else num
    except (TypeError, ValueError):
        return default


def _to_int(value, default: int = 0) -> int:
    return int(_to_float(value, float(default)))


def export_flow_for_stocklist(df: pd.DataFrame, output_path: str = DEFAULT_OUTPUT_PATH) -> str:
    """
    종목별 수급/연속순매수 집계 DataFrame을 stockList(index.html)가 읽는 JSON으로 내보냅니다.
    """
    abs_out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)

    safe_df = df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    if safe_df.empty:
        safe_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        safe_df = safe_df.reset_index(drop=True)

    records = []
    for idx, row in safe_df.iterrows():
        market_raw = str(row.get("market", "KOSPI") or "KOSPI").upper()
        market_code = (
            "KOSDAQ"
            if ("KQ" in market_raw or "코스닥" in market_raw or "KOSDAQ" in market_raw)
            else "KOSPI"
        )
        market_label = "코스닥" if market_code == "KOSDAQ" else "코스피"

        code_raw = str(row.get("code", "") or "").strip()
        code = code_raw.zfill(6) if code_raw else ""

        f_5d = _to_float(row.get("foreign_5d", row.get("foreign5d", row.get("foreignNet", 0))), 0.0)
        i_5d = _to_float(row.get("inst_5d", row.get("inst5d", row.get("instNet", 0))), 0.0)
        p_5d = _to_float(row.get("indiv_5d", row.get("indiv5d", row.get("indivNet", 0))), 0.0)

        sparkline = row.get("sparkline", [])
        if not isinstance(sparkline, list):
            sparkline = []

        records.append(
            {
                "rank": _to_int(row.get("rank", idx + 1), idx + 1),
                "code": code,
                "name": str(row.get("name", "") or "").strip(),
                "market": market_label,
                "marketCode": market_code,
                "price": _to_float(row.get("close", row.get("price", 0)), 0.0),
                "diff": _to_float(row.get("diff", 0), 0.0),
                "changePct": _to_float(row.get("change_pct", row.get("changePct", 0)), 0.0),
                "marketValue": _to_float(row.get("market_value", row.get("marketValue", 0)), 0.0),
                "foreignStreak": _to_int(row.get("foreign_streak", row.get("foreignStreak", 0)), 0),
                "instStreak": _to_int(row.get("inst_streak", row.get("instStreak", 0)), 0),
                "indivStreak": _to_int(row.get("indiv_streak", row.get("indivStreak", 0)), 0),
                "foreign5d": f_5d,
                "inst5d": i_5d,
                "indiv5d": p_5d,
                "foreignNet": _to_float(row.get("foreignNet", f_5d), f_5d),
                "instNet": _to_float(row.get("instNet", i_5d), i_5d),
                "indivNet": _to_float(row.get("indivNet", p_5d), p_5d),
                "sparkline": sparkline,
                "scanned": True,
            }
        )

    payload = {
        "updatedAt": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S KST"),
        "count": len(records),
        "stocks": records,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return output_path


def _build_from_existing_signals() -> pd.DataFrame:
    """외부 DataFrame 없이 단독 실행될 때 기존 signals JSON에서 최소 종목 목록을 구성합니다."""
    rows_by_code = {}
    for path in ("data/low52_signals.json", "data/high52_backtest.json"):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        candidates = []
        if isinstance(data, dict):
            for key in ("candidates", "upperLimitSamples", "items", "similarStocks"):
                if isinstance(data.get(key), list):
                    candidates.extend(data[key])
        for item in candidates:
            if not isinstance(item, dict):
                continue
            code_raw = str(item.get("code", "") or "").strip()
            if not code_raw:
                continue
            code = code_raw.zfill(6)
            if code in rows_by_code:
                continue
            ew = item.get("eventWindow") or {}
            sparkline = item.get("sparkline", [])
            rows_by_code[code] = {
                "code": code,
                "name": str(item.get("name", "") or "").strip(),
                "market": item.get("market", "KOSPI"),
                "close": _to_float(item.get("price", 0), 0.0),
                "diff": 0.0,
                "change_pct": _to_float(item.get("changePct", 0), 0.0),
                "market_value": 0.0,
                "foreign_streak": _to_int(ew.get("preForeignBuyDays", 0), 0),
                "inst_streak": _to_int(ew.get("preInstBuyDays", 0), 0),
                "indiv_streak": 0,
                "foreign_5d": 0.0,
                "inst_5d": 0.0,
                "indiv_5d": 0.0,
                "sparkline": sparkline if isinstance(sparkline, list) else [],
            }
    if not rows_by_code:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.DataFrame(list(rows_by_code.values()))


if __name__ == "__main__":
    df_fallback = _build_from_existing_signals()
    out = export_flow_for_stocklist(df_fallback, DEFAULT_OUTPUT_PATH)
    print(f"Exported {len(df_fallback)} rows -> {out}")
