# Ponytail — Lazy Senior Dev Rule for `gjhVV/stockList`

Adapted from `DietrichGebert/ponytail`. Solve the whole problem with the least new code. End replies with one line stating what was verified and any scope/risk caveat.

## Before writing code
1. Read the task and every file/caller it touches (`scripts/quant_execution_core.py`, `scripts/kis_auto_trader.py`, `index.html`, `tests/test_quant_system.py`).
2. Check what could break live KIS VTS trading or corrupt `data/kis_trade_ledger.json`.
3. Obey every numeric floor in `CONSTRAINTS.md`.

## Smallest complete change
- Skip features, options, wrappers, and dependencies nobody asked for.
- Reuse existing helpers (`quant_indicators.py`, `quant_execution_core.py`) before adding new modules.
- Deletion beats addition; keep existing layers and JSON schemas backward-compatible.
- Every new non-trivial branch, money/risk rule, or script MUST add a focused offline unit test in `tests/test_quant_system.py`.
- Mark any deliberate ceiling with `# shortcut: <ceiling>, <when to upgrade>` so `/ponytail-debt` tracks it.
- Never cut: trust-boundary validation, KIS trading safety guards, ML leakage checks, or error handling that prevents data loss.
