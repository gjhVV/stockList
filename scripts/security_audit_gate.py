"""
Automated Security & Trading Safety Audit Gate
(Adapted from cloudflare/security-audit-skill machine-readable audit + garrytan/gstack safety guard).

Runs fast static security, secret-leak, destructive-command, and trading-safety checks across
tracked scripts, workflows, and dashboard HTML. Exits non-zero on any HIGH/CRITICAL finding.
"""

import json
import os
import re
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SECRET_PATTERNS = [
    ("CRITICAL", "HARDCODED_TELEGRAM_TOKEN", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")),
    ("CRITICAL", "HARDCODED_GITHUB_PAT", re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("CRITICAL", "HARDCODED_GOOGLE_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("CRITICAL", "PRIVATE_KEY_BLOCK", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("CRITICAL", "TOKEN_FILE_EXFIL", re.compile(r"/opt/antigravity/tokens")),
]

DANGEROUS_PY_PATTERNS = [
    ("HIGH", "UNSAFE_EVAL_EXEC", re.compile(r"(?<![A-Za-z0-9_])(?:eval|exec)\s*\(")),
    ("HIGH", "SUBPROCESS_SHELL_TRUE", re.compile(r"shell\s*=\s*True")),
    ("HIGH", "TLS_VERIFY_DISABLED", re.compile(r"verify\s*=\s*False")),
    ("CRITICAL", "DESTRUCTIVE_RM_RF", re.compile(r"rm\s+-rf\s+/")),
]


def iter_target_files(root_dir=ROOT_DIR):
    targets = []
    for sub in ("scripts", ".github/workflows"):
        d = os.path.join(root_dir, sub)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name == os.path.basename(__file__):
                continue
            p = os.path.join(d, name)
            if os.path.isfile(p) and name.endswith((".py", ".yml", ".yaml", ".sh")):
                targets.append(p)
    idx_html = os.path.join(root_dir, "index.html")
    if os.path.isfile(idx_html):
        targets.append(idx_html)
    return targets


def run_security_audit(root_dir=ROOT_DIR):
    findings = []
    files = iter_target_files(root_dir)

    for path in files:
        rel = os.path.relpath(path, root_dir)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        # 1) Secret & token leak scan across all code, workflows & UI
        for sev, code, rx in SECRET_PATTERNS:
            for m in rx.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                findings.append({
                    "severity": sev,
                    "rule": code,
                    "file": rel,
                    "line": line_no,
                    "detail": f"Potential secret or restricted token pattern matched ({code})",
                })

        # 2) Python dangerous execution / TLS disable scan
        if rel.endswith(".py"):
            for sev, code, rx in DANGEROUS_PY_PATTERNS:
                for m in rx.finditer(text):
                    line_no = text.count("\n", 0, m.start()) + 1
                    findings.append({
                        "severity": sev,
                        "rule": code,
                        "file": rel,
                        "line": line_no,
                        "detail": f"Unsafe Python pattern detected: {m.group(0)}",
                    })

        # 3) KIS Auto-Trader mandatory paper-trading defaults
        if rel == os.path.join("scripts", "kis_auto_trader.py"):
            if 'os.environ.get("KIS_ENV", "VTS")' not in text:
                findings.append({
                    "severity": "CRITICAL",
                    "rule": "KIS_ENV_NOT_VTS_DEFAULT",
                    "file": rel,
                    "line": 1,
                    "detail": "kis_auto_trader.py must default KIS_ENV to VTS",
                })
            if 'parse_bool(os.environ.get("KIS_DRY_RUN"), default=True)' not in text:
                findings.append({
                    "severity": "CRITICAL",
                    "rule": "KIS_DRY_RUN_NOT_TRUE_DEFAULT",
                    "file": rel,
                    "line": 1,
                    "detail": "kis_auto_trader.py must default KIS_DRY_RUN to True",
                })

        # 4) Dashboard XSS & link hygiene
        if rel == "index.html":
            if re.search(r'href\s*=\s*["\']\s*javascript:', text, re.I):
                findings.append({
                    "severity": "HIGH",
                    "rule": "HTML_JAVASCRIPT_URI",
                    "file": rel,
                    "line": 1,
                    "detail": "javascript: URI detected in index.html",
                })
            if "finance.naver.com/item/main.naver" in text:
                findings.append({
                    "severity": "MEDIUM",
                    "rule": "LEGACY_NAVER_URL",
                    "file": rel,
                    "line": 1,
                    "detail": "Legacy finance.naver.com URL detected instead of m.stock.naver.com",
                })

        # 5) Paper trader CI workflow mandatory test + audit gate check
        if rel == os.path.join(".github", "workflows", "kis_paper_trader.yml"):
            if "unittest" not in text:
                findings.append({
                    "severity": "HIGH",
                    "rule": "CI_MISSING_UNITTEST_GATE",
                    "file": rel,
                    "line": 1,
                    "detail": "kis_paper_trader.yml must run unittest before executing trades",
                })
            if "security_audit_gate.py" not in text:
                findings.append({
                    "severity": "HIGH",
                    "rule": "CI_MISSING_SECURITY_GATE",
                    "file": rel,
                    "line": 1,
                    "detail": "kis_paper_trader.yml must run security_audit_gate.py before executing trades",
                })

    sev_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for fd in findings:
        sev_counts[fd["severity"]] = sev_counts.get(fd["severity"], 0) + 1

    status = "FAIL" if (sev_counts["CRITICAL"] > 0 or sev_counts["HIGH"] > 0) else "PASS"
    return {
        "status": status,
        "checkedFiles": len(files),
        "severityCounts": sev_counts,
        "findings": findings,
    }


def main():
    report = run_security_audit()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
