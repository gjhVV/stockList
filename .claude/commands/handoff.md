Prepare a concise Antigravity ↔ Claude Code handoff summary:
1. Run `git status --short` and `git log -5 --oneline`.
2. Run `python3 scripts/security_audit_gate.py` and `python3 -m unittest discover -s tests`.
3. Output a 5-line Korean/English brief:
   - Latest commit & branch state
   - Uncommitted files (if any)
   - Verification pass/fail status
   - Next recommended action or open risk
