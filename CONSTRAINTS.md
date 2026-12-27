# CONSTRAINTS.md — K-Bottom Quant Studio (`gjhVV/stockList`)

Mechanical quality & safety contract (Constraint-Driven Development, adapted from `addyosmani/agent-skills`).
Every threshold below is enforced by `tests/test_quant_system.py` and GitHub Actions CI before any trade runs.
**Do NOT weaken, skip, or silence a constraint to reach green.**

## 1. Trading Safety Floor (Non-Negotiable)
- `KIS_ENV` default MUST remain `"VTS"` (paper trading).
- `KIS_DRY_RUN` default MUST remain `True`.
- KIS API outage or missing credentials MUST preserve existing `liveHoldings` in `data/kis_trade_ledger.json` and halt new buy orders (never overwrite with empty holdings).
- Unfilled buy limit orders MUST be canceled before the next slot (`VTTC8036R`/`VTTC0803U`), and `cashAvailable` refreshed afterward.
- Never hardcode or print KIS `APP_KEY`, `APP_SECRET`, `ACCOUNT_NO`, Telegram tokens, or `/opt/antigravity/tokens` contents.
- External sidecar bridges (`scripts/sync_ai_duo_consensus.py`) MUST remain strictly non-fatal (`continue-on-error: true` + offline snapshot preservation).

## 2. Quantitative & ML Calibration Bar
- 3-Family Ensemble (`RobustLR + ExtraTrees + CalibSVC`) 5-Fold OOS AUC `>= 0.69`.
- Date-Grouped Purged CV AUC `>= 0.65` using expanding-window validation where every validation period is later than its training data (zero look-ahead across bi-weekly date clusters).
- Probability Calibration Brier Score `< 0.225` on both shuffled OOS and forward-only predictions.
- AI probabilities MUST be excluded from ranking and buy qualification until all model validation floors pass.
- Bootstrap labels MUST use the versioned 60-trading-day forward outcome; variable-horizon or stale label snapshots cannot validate or activate AI scores.
- `IsolationForest` OOD detector MUST flag extreme out-of-distribution inputs (`predict == -1`) and pass median in-distribution samples (`predict == 1`).
- Value-Trap kill switch MUST block capital-impaired / high-debt negative-ROE stocks (`verdict == "AVOID_TRAP"`).
- Portfolio Risk Engine (`compute_portfolio_risk_summary`) MUST report 1-day 95% VaR, 95% CVaR, variance shares summing to 100%, and Effective Holdings (`N_eff`).

## 3. Code & Dashboard Contract
- Full unit test suite (`python3 -m unittest discover -s tests -v`) MUST pass with 0 failures, 0 errors, and 0 unapproved skips.
- `index.html` inline JavaScript MUST pass `node --check`.
- All Naver Finance stock links in `index.html` MUST use `https://m.stock.naver.com/domestic/stock/{code}/total` (zero legacy `finance.naver.com/item/main.naver` links).
- Follow `.agents/rules/ponytail.md`: smallest complete change, zero speculative bloat, mark deliberate limits with `# shortcut: <ceiling>, <upgrade trigger>`.
