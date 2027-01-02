# CONSTRAINTS.md — K-Bottom Quant Studio (`gjhVV/stockList`)

## 종목 발굴 목표

시장이 기업의 성장을 충분히 가격에 반영하기 전에 우량 성장주를 발견한다.

- 저점 발굴의 기존 A·B 순위를 기준으로 두고 우량 성장주와 업종 상승 소외 전략을 각각 모의 비교한다. 업종 비교는 네이버 비교 기업 및 저점 후보의 업종 정보에 한정한다.
- 신호 당일 관측한 후보·보류 사유를 고정한다. 다음 거래일 종가에 진입해 60거래일 뒤 종가로 평가한다. 동일 규모 포트폴리오의 비용 차감 수익률 차이와 보유 기간이 겹치지 않는 표본을 함께 보고한다.
- 연구 결과는 매수나 자동 승격에 사용하지 않는다. 재무·시세 기준이 맞지 않으면 신규 관찰을 보류한다.

Mechanical quality & safety contract (Constraint-Driven Development, adapted from `addyosmani/agent-skills`).
Every threshold below is enforced by `tests/test_quant_system.py` and GitHub Actions CI before any trade runs.
**Do NOT weaken, skip, or silence a constraint to reach green.**

## 1. Trading Safety Floor (Non-Negotiable)
- `KIS_ENV` default MUST remain `"VTS"` (paper trading).
- `KIS_DRY_RUN` default MUST remain `True`.
- External scheduler calls MUST send `scheduled=true` so `KIS_DRY_RUN` comes from the repository variable, never from the caller.
- KIS API outage or missing credentials MUST preserve existing `liveHoldings` in `data/kis_trade_ledger.json` and halt new buy orders (never overwrite with empty holdings).
- Candidate data older than the latest closed session, or an unreadable KIS ledger, MUST halt new buys while sells continue.
- Order POSTs MUST NOT be retried automatically (duplicate order risk).
- The trader may run again on another server only when it could not connect to KIS, so no order was sent (at most two more times).
- Unfilled buy limit orders MUST be canceled before the next slot (`VTTC8036R`/`VTTC0803U`), and `cashAvailable` refreshed afterward.
- Never hardcode or print KIS `APP_KEY`, `APP_SECRET`, `ACCOUNT_NO`, Telegram tokens, or `/opt/antigravity/tokens` contents.
- External sidecar bridges (`scripts/sync_ai_duo_consensus.py`) MUST remain strictly non-fatal (`continue-on-error: true` + offline snapshot preservation).

## 2. Quantitative & ML Calibration Bar
- 3-Family Ensemble (`RobustLR + ExtraTrees + CalibSVC`) 5-Fold OOS AUC `>= 0.69`.
- Date-Grouped Purged CV AUC `>= 0.65` using expanding-window validation where every validation period is later than its training data, with a 100-calendar-day embargo so no training outcome reaches into validation.
- Probability Calibration Brier Score `< 0.225` on both shuffled OOS and forward-only predictions, and forward-only Brier MUST beat always predicting the base rate.
- AI probabilities MUST be excluded from ranking and buy qualification until all model validation floors pass.
- Bootstrap labels MUST use the versioned 60-trading-day forward outcome; variable-horizon or stale label snapshots cannot validate or activate AI scores.
- T0 lows MUST be chosen with prices known on that day. Never drop or relabel an event because its low was later broken.
- Simulated ledgers MUST enter at the first tradable close after the signal session, never at the signal session's own close.
- The weighted ranking and its backtest are research only: `kis_auto_trader.py`, `match_t0_similarity.py` and `evolve_quant_loop.py` MUST NOT read them. Do not tune its weights on the backtest sample.
- The riser-low study (`riser_lows*.py`, `data/riser_lows*.json`) and quarterly quality-value/low-vol regime study (`quality_lowvol_study.py`, `data/quality_lowvol_study.json`) are research only under the same rule. The riser-low study MUST compare lows that rose with lows that did not, use only data known on the signal day, and only propose a new method; a person changes `riser_lows.active`.
- `data/raw_52w_daily.json.gz` holds raw prices and MUST NOT be committed here again. Jobs read and store it through `scripts/raw_prices.sh`.
- The paper scorecard (`paper_scorecard.py`, `data/paper_scorecard.json`) only records results. The files above MUST NOT read it, and its criteria MUST NOT change after results are seen.
- The trading rule study (`trader_rule_study.py`, `data/trader_rule_study.json`) only measures the live rules. The files above MUST NOT read it.
- The market trend study (`market_trend_study.py`, `data/market_trend_study.json`) is research only. The files above MUST NOT read it, its result is computed once, and its rule and criteria MUST NOT change after that.
- Track B forward tracking (`performanceSummary`, `performanceBook` in `data/high52_pullback.json`) is observation-only with no pass bar: `kis_auto_trader.py`, `match_t0_similarity.py`, and `evolve_quant_loop.py` MUST NOT read it, and it MUST NOT be used to alter live trading rules.
- `IsolationForest` OOD detector MUST flag extreme out-of-distribution inputs (`predict == -1`) and pass median in-distribution samples (`predict == 1`).
- Value-Trap kill switch MUST block capital-impaired / high-debt negative-ROE stocks (`verdict == "AVOID_TRAP"`).
- Portfolio Risk Engine (`compute_portfolio_risk_summary`) MUST report 1-day 95% VaR, 95% CVaR, variance shares summing to 100%, and Effective Holdings (`N_eff`).

## 3. Code & Dashboard Contract
- Full unit test suite (`python3 -m unittest discover -s tests -v`) MUST pass with 0 failures, 0 errors, and 0 unapproved skips.
- `index.html` inline JavaScript MUST pass `node --check`.
- All Naver Finance stock links in `index.html` MUST use `https://m.stock.naver.com/domestic/stock/{code}/total` (zero legacy `finance.naver.com/item/main.naver` links).
- Follow `.agents/rules/ponytail.md`: smallest complete change, zero speculative bloat, mark deliberate limits with `# shortcut: <ceiling>, <upgrade trigger>`.
