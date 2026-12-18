import json
import os
import pandas as pd


DEFAULT_OUTPUT_PATH = os.path.join("data", "latest_flow.json")


def export_flow_for_stocklist(df: pd.DataFrame, output_path: str = DEFAULT_OUTPUT_PATH) -> str:
    """
    종목별 수급/연속순매수 집계 DataFrame을 stockList(index.html)가 읽는 JSON으로 내보냅니다.
    """
    abs_out = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)

    records = []
    for idx, row in df.reset_index(drop=True).iterrows():
        market_raw = str(row.get("market", "KOSPI")).upper()
        market_code = "KOSDAQ" if ("KQ" in market_raw or "코스닥" in market_raw or "KOSDAQ" in market_raw) else "KOSPI"
        market_label = "코스닥" if market_code == "KOSDAQ" else "코스피"

        f_5d = float(row.get("foreign_5d", row.get("foreign5d", row.get("foreignNet", 0))) or 0)
        i_5d = float(row.get("inst_5d", row.get("inst5d", row.get("instNet", 0))) or 0)
        p_5d = float(row.get("indiv_5d", row.get("indiv5d", row.get("indivNet", 0))) or 0)

        records.append(
            {
                "rank": int(row.get("rank", idx + 1)),
                "code": str(row.get("code", "")).strip().zfill(6),
                "name": str(row.get("name", "")).strip(),
                "market": market_label,
                "marketCode": market_code,
                "price": float(row.get("close", row.get("price", 0)) or 0),
                "diff": float(row.get("diff", 0) or 0),
                "changePct": float(row.get("change_pct", row.get("changePct", 0)) or 0),
                "marketValue": float(row.get("market_value", row.get("marketValue", 0)) or 0),
                "foreignStreak": int(row.get("foreign_streak", row.get("foreignStreak", 0)) or 0),
                "instStreak": int(row.get("inst_streak", row.get("instStreak", 0)) or 0),
                "indivStreak": int(row.get("indiv_streak", row.get("indivStreak", 0)) or 0),
                "foreign5d": f_5d,
                "inst5d": i_5d,
                "indiv5d": p_5d,
                "foreignNet": float(row.get("foreignNet", f_5d) or 0),
                "instNet": float(row.get("instNet", i_5d) or 0),
                "indivNet": float(row.get("indivNet", p_5d) or 0),
                "sparkline": row.get("sparkline", []),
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
            code = str(item.get("code", "")).strip().zfill(6)
            if not code or code in rows_by_code:
                continue
            ew = item.get("eventWindow") or {}
            rows_by_code[code] = {
                "code": code,
                "name": item.get("name", ""),
                "market": item.get("market", "KOSPI"),
                "close": item.get("price", 0),
                "diff": 0,
                "change_pct": item.get("changePct", 0),
                "foreign_streak": ew.get("preForeignBuyDays", 0),
                "inst_streak": ew.get("preInstBuyDays", 0),
                "indiv_streak": 0,
                "foreign_5d": 0,
                "inst_5d": 0,
                "indiv_5d": 0,
                "sparkline": item.get("sparkline", []),
            }
    return pd.DataFrame(list(rows_by_code.values()))


if __name__ == "__main__":
    df_fallback = _build_from_existing_signals()
    out = export_flow_for_stocklist(df_fallback, DEFAULT_OUTPUT_PATH)
    print(f"Exported {len(df_fallback)} rows -> {out}")
