"""Tell the workflow whether tonight's data update already ran. Standard library only, so no install step."""
import json
import os

from quant_execution_core import latest_closed_session

FINAL_FROM = "21:00:00"  # KST; investor flows can still change before this


def is_done(source_updated_at, now_kst=None):
    """source_updated_at: 'YYYY-MM-DD HH:MM:SS KST'. Missing or older data means the update must run."""
    return str(source_updated_at or "") >= f"{latest_closed_session(now_kst)} {FINAL_FROM}"


def main():
    try:
        with open("data/low52_t0_similarity.json", encoding="utf-8") as f:
            stamp = json.load(f).get("sourceUpdatedAt")
    except (OSError, ValueError):
        stamp = None
    done = is_done(stamp)
    print(f"source={stamp} skip={done}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        f.write(f"skip={str(done).lower()}\n")


if __name__ == "__main__":
    main()
