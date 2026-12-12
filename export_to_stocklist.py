import json
import os
import pandas as pd


def export_flow_for_stocklist(df: pd.DataFrame, output_path: str = "../stockList/data/latest_flow.json") -> str:
    """
    종목별 수급/연속순매수 집계 DataFrame을 stockList(index.html)가 바로 읽는 JSON으로 내보냅니다.
    기대 컬럼 예시: code, name, market, close, diff, change_pct, market_value,
                 foreign_streak, inst_streak, indiv_streak, foreign_5d, inst_5d, indiv_5d
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    records = []
    for idx, row in df.reset_index(drop=True).iterrows():
        market_raw = str(row.get("market", "KOSPI")).upper()
        market_code = "KOSDAQ" if "KQ" in market_raw or "코스닥" in market_raw or "KOSDAQ" in market_raw else "KOSPI"
        market_label = "코스닥" if market_code == "KOSDAQ" else "코스피"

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
                "foreign5d": float(row.get("foreign_5d", row.get("foreign5d", 0)) or 0),
                "inst5d": float(row.get("inst_5d", row.get("inst5d", 0)) or 0),
                "indiv5d": float(row.get("indiv_5d", row.get("indiv5d", 0)) or 0),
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

