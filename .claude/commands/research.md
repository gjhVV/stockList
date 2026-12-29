Run an off-hours Autonomous Quant Research cycle safely:
1. Check `python3 -c "import sys; sys.path.insert(0,'scripts'); from quant_execution_core import get_research_window_status; print(get_research_window_status())"`.
2. If allowed (after-hours, weekend, or KRX holiday), run:
   - `python3 scripts/autonomous_research_lab.py --rounds 3`
   - `python3 scripts/ai_self_evolver.py`
   - `python3 scripts/trade_reflection_memory.py`
3. Summarize any newly promoted ML/exit champion and verify `python3 -m unittest discover -s tests -v`.
If inside KRX regular hours (`08:50–15:40 KST`), stop and report that research is blocked during trading hours.
