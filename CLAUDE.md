# CLAUDE.md — K-Bottom Quant Studio (`gjhVV/stockList`)

Shared engineering & safety contract for **Claude Code** and **Antigravity** collaborating on `gjhVV/stockList`.
Read `CONSTRAINTS.md` and `.agents/rules/ponytail.md` before making non-trivial edits.

## 1. Architecture Map (Where Things Live)
- **Single Policy & Calendar Source**: `scripts/quant_execution_core.py`
  - Holds `EXECUTION_POLICY`, `KRX_HOLIDAYS` (2026–2027), `is_krx_market_hours()`, `get_research_window_status()`, `calc_vol_targeted_budget()`, `evaluate_stoploss_guard()`.
- **Quant & Risk Indicators**: `scripts/quant_indicators.py`
  - Watchdog indicators (Wavelet, Squeeze, Kalman, Dynamic Box2, Z-Score), 3-State HMM (`fit_hmm_market_regime`), QuantStats tearsheet, TradingAgents VaR95/CVaR95 (`compute_stock_risk_metrics`, `compute_portfolio_risk_summary`), Bull/Bear + Value-Trap + Pre-Mortem (`build_bull_bear_verdict`).
- **Discovery & Sidecars**:
  - Track A (52w-low T0 similarity): `scripts/match_t0_similarity.py` → `data/low52_t0_similarity.json`
  - Track B (52w-high pullback): `scripts/match_high52_pullback.py` → `data/high52_pullback.json`
  - News sentiment & event-risk filter: `scripts/news_sentiment.py` → `data/news_sentiment_snapshot.json`
  - `ai-duo` cross-consensus bridge: `scripts/sync_ai_duo_consensus.py` → `data/ai_duo_bridge.json`
  - Episodic trade memory: `scripts/trade_reflection_memory.py` → `data/trade_reflection_memory.json`
- **AI Self-Evolution & Off-Hours Research**:
  - 3-Family Ensemble (`RobustLR + ExtraTrees + CalibSVC`) + Purged CV + OOD guard: `scripts/ai_self_evolver.py` → `data/ai_evolver_report.json`
  - Closed-loop off-hours lab (blocked `08:50–15:40 KST` on trading weekdays): `scripts/autonomous_research_lab.py` → `data/research_lab_state.json`
- **Live Paper Auto-Trader (KIS VTS)**: `scripts/kis_auto_trader.py` → `data/kis_trade_ledger.json`
- **Dashboard UI (6 tabs)**: `index.html` (`#discover`, `#pullback`, `#exit`, `#autotrader`, `#research`, `#lookup`) + `assets/studio.css`.
- **CI Workflows**:
  - `.github/workflows/kis_paper_trader.yml` (intraday trading only; no ML retraining)
  - `.github/workflows/autonomous_quant_research.yml` (after-hours, weekends, KRX holidays)
  - `.github/workflows/agent_queue.yml` (issue queue for Claude Code and Antigravity; see `docs/AGENT_QUEUE.md`)
  - `.github/workflows/update_low52high52_json.yml` (daily market data & Track A/B refresh)

## 2. Mandatory Verification Commands
Always run both before committing or pushing:
```bash
python3 scripts/security_audit_gate.py
python3 -m unittest discover -s tests -v
```
- All tests (including `index.html` `node --check` JS validation and `CONSTRAINTS.md` mechanical gates) must pass with 0 failures and 0 errors.

## 3. Non-Negotiable Collaboration Guardrails
1. **Never weaken `CONSTRAINTS.md` floors** (OOS AUC `>= 0.69`, Purged AUC `>= 0.65`, Brier `< 0.225`, `KIS_ENV=VTS`, `KIS_DRY_RUN=True`).
2. **Never overwrite `data/kis_trade_ledger.json` locally** without live KIS credentials (`kis_auto_trader.py` preserves holdings on API outage; do not commit synthetic runs over live holdings).
3. **Respect market-hours isolation**: Never bypass `get_research_window_status()` to run heavy research/retraining during KRX regular hours (`08:50–15:40 KST`).
4. **Ponytail discipline** (`.agents/rules/ponytail.md`): Keep diffs minimal, reuse existing helpers, add a focused unit test for every new branch/rule, and mark deliberate ceilings with `# shortcut: <limit>, <upgrade trigger>`.
5. **URL & UI hygiene**: All Naver stock links in `index.html` must use `https://m.stock.naver.com/domestic/stock/{code}/total`.
6. **Commit & Rebase**: GitHub Actions bots push updates to `data/*.json` frequently — always `git pull --rebase origin main` before `git push origin main`.
