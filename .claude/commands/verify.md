Run the full mechanical verification suite for `gjhVV/stockList`:
1. `python3 scripts/security_audit_gate.py`
2. `python3 -m unittest discover -s tests -v`
3. `git status --short`

Report PASS/FAIL counts concisely, flagging any `CONSTRAINTS.md` violation immediately.
