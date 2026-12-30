"""Tell the workflow whether tonight's data update already ran. Standard library only, so no install step."""
import json
import os

from quant_execution_core import latest_closed_session

FINAL_FROM = "20:30:00"  # KST; investor flows can still change before this


def is_done(track, flow, now_kst=None):
    """True when Track A was built from a late enough download that already held the session's own investor flows."""
    session = latest_closed_session(now_kst)
    stamp = str(flow.get("updatedAt") or "")
    stocks = flow.get("stocks") or []
    fresh = sum(r.get("priceDate") == session.replace("-", "") for r in stocks)
    return (stamp >= f"{session} {FINAL_FROM}" and track.get("latestFlowUpdatedAt") == stamp
            and bool(stocks) and fresh >= 0.9 * len(stocks))


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main():
    flow = load("data/latest_flow.json")
    done = is_done(load("data/low52_t0_similarity.json"), flow)
    print(f"flow={flow.get('updatedAt')} skip={done}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        f.write(f"skip={str(done).lower()}\n")


if __name__ == "__main__":
    main()
