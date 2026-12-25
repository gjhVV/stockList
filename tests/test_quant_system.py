"""
Persistent regression test suite for risky trading, risk-guardrail, quant, and UI paths
(built following Ponytail engineering discipline: every risky path ships with a fast, offline test).
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

import evolve_quant_loop as eql  # noqa: E402
import kis_auto_trader as kat  # noqa: E402
import quant_execution_core as qec  # noqa: E402
import quant_indicators as qi  # noqa: E402


class TestUnifiedExecutionCore(unittest.TestCase):
    def test_sim_and_live_policy_parity(self):
        self.assertEqual(eql.STOP_LOSS_PCT, qec.EXECUTION_POLICY["stopLossPct"])
        self.assertEqual(eql.PARTIAL_1_ACTIVATE_PCT, qec.EXECUTION_POLICY["partial1ActivatePct"])
        self.assertEqual(eql.ROUND_TRIP_COST_PCT, qec.EXECUTION_POLICY["roundTripCostPct"])
        self.assertEqual(kat.MAX_PER_SECTOR, qec.EXECUTION_POLICY["maxPerSector"])
        self.assertEqual(kat.MAX_PORTFOLIO_CORR, qec.EXECUTION_POLICY["maxPortfolioCorr"])
        self.assertEqual(kat.PYRAMID_FIRST_RATIO, qec.EXECUTION_POLICY["pyramidFirstRatio"])
        self.assertAlmostEqual(kat.PYRAMID_FIRST_RATIO + kat.PYRAMID_ADD_RATIO, 1.0, places=6)

    def test_vol_targeted_sizing_bounds_and_drawdown_scale(self):
        b_low, m_low = qec.calc_vol_targeted_budget(1_500_000, atr_pct=1.5, dd_scale=1.0)
        self.assertEqual(m_low, 1.35)
        self.assertEqual(b_low, 2_025_000)

        b_high, m_high = qec.calc_vol_targeted_budget(1_500_000, atr_pct=7.0, dd_scale=0.5)
        self.assertEqual(m_high, 0.60)
        self.assertEqual(b_high, 450_000)

    def test_intraday_entry_timing_guard(self):
        ok_norm, r_norm, _ = qec.check_intraday_entry_timing(10150, 10050, 10000, 1.5)
        self.assertTrue(ok_norm)
        self.assertEqual(r_norm, "OK")

        ok_gap, r_gap, _ = qec.check_intraday_entry_timing(10600, 10550, 10000, 6.0)
        self.assertFalse(ok_gap)
        self.assertTrue(r_gap.startswith("GAP_UP"))

        ok_surge, r_surge, _ = qec.check_intraday_entry_timing(10750, 10200, 10000, 7.5)
        self.assertFalse(ok_surge)
        self.assertTrue(r_surge.startswith("INTRADAY_SURGE"))

        ok_dump, r_dump, _ = qec.check_intraday_entry_timing(9650, 10000, 10000, -3.5)
        self.assertFalse(ok_dump)
        self.assertTrue(r_dump.startswith("INTRADAY_DUMP"))

    def test_stoploss_guard_triggers_and_expires(self):
        # Old stops (> 7 days) must not trigger
        old_stops = [
            {"code": "000001", "exitDate": "2026-12-01", "finalRetPct": -7.1, "exitReason": "STOP_LOSS"},
            {"code": "000002", "exitDate": "2026-12-02", "finalRetPct": -6.8, "exitReason": "STOP_LOSS"},
        ]
        res_old = qec.evaluate_stoploss_guard(old_stops, "2026-12-24")
        self.assertFalse(res_old["triggered"])
        self.assertEqual(res_old["recentStopCount"], 0)

        # Two recent stops inside 7 days must trigger lock
        recent_stops = [
            {"code": "111111", "exitDate": "2026-12-20", "finalRetPct": -7.2, "exitReason": "STOP_LOSS(-7.0%)"},
            {"code": "222222", "exitDate": "2026-12-23", "finalRetPct": -4.5, "exitReason": "T0_BREAK"},
        ]
        res_hit = qec.evaluate_stoploss_guard(recent_stops, "2026-12-24")
        self.assertTrue(res_hit["triggered"])
        self.assertEqual(res_hit["recentStopCount"], 2)
        self.assertEqual(res_hit["lockUntilDate"], "2026-12-30")

    def test_net_return_and_position_gauge(self):
        self.assertEqual(qec.compute_net_return_pct(10000, 11200, slippage_bp=15.0), 11.5)
        g = qec.calc_position_gauge(10000, 10250, 9300)
        self.assertEqual(g["target1Price"], 11200)
        self.assertEqual(g["gaugePct"], 50.0)


class TestKISTraderGuardrails(unittest.TestCase):
    def test_krx_holiday_and_market_hours(self):
        xmas = datetime(2026, 12, 25, 10, 0, tzinfo=kat.KST)
        self.assertTrue(kat.is_krx_holiday(xmas))
        self.assertFalse(kat.is_krx_market_hours(xmas))

        open_ok = datetime(2026, 12, 24, 10, 30, tzinfo=kat.KST)
        self.assertFalse(kat.is_krx_holiday(open_ok))
        self.assertTrue(kat.is_krx_market_hours(open_ok))

        too_early = datetime(2026, 12, 24, 9, 2, tzinfo=kat.KST)
        too_late = datetime(2026, 12, 24, 15, 25, tzinfo=kat.KST)
        self.assertFalse(kat.is_krx_market_hours(too_early))
        self.assertFalse(kat.is_krx_market_hours(too_late))

    def test_kis_tr_id_vts_vs_real(self):
        vts = kat.KISClient("k", "s", "12345678", "01", env="VTS")
        real = kat.KISClient("k", "s", "12345678", "01", env="REAL")
        for action, exp_vts, exp_real in [
            ("balance", "VTTC8434R", "TTTC8434R"),
            ("psbl_order", "VTTC8908R", "TTTC8908R"),
            ("daily_ccld", "VTTC8001R", "TTTC8001R"),
            ("psbl_rvsecncl", "VTTC8036R", "TTTC8036R"),
            ("cancel", "VTTC0803U", "TTTC0803U"),
            ("buy", "VTTC0802U", "TTTC0802U"),
            ("sell", "VTTC0801U", "TTTC0801U"),
            ("asking_price", "FHKST01010200", "FHKST01010200"),
        ]:
            self.assertEqual(vts._tr_id(action), exp_vts)
            self.assertEqual(real._tr_id(action), exp_real)

    def test_sector_cap_and_value_trap_blocking(self):
        sim_data = {
            "items": [
                {
                    "code": "100001", "name": "통신1", "tier": "A_DOUBLE_PASS", "liqPass10Eok": True,
                    "entryZone": "SWEET_SPOT", "market": "KOSPI", "actionScore": 80.0, "aiWinProbPct": 70.0,
                    "aiRankScore": 76.0, "fundamentals": {"sectorName": "통신"}, "watchdog": {"priceZ20": 0.5},
                },
                {
                    "code": "100002", "name": "반도체함정", "tier": "A_DOUBLE_PASS", "liqPass10Eok": True,
                    "entryZone": "SWEET_SPOT", "market": "KOSPI", "actionScore": 85.0, "aiWinProbPct": 75.0,
                    "aiRankScore": 81.0, "valueTrapBlocked": True, "fundamentals": {"sectorName": "반도체"},
                    "watchdog": {"priceZ20": 0.5},
                },
                {
                    "code": "100003", "name": "제약정상", "tier": "A_DOUBLE_PASS", "liqPass10Eok": True,
                    "entryZone": "SWEET_SPOT", "market": "KOSPI", "actionScore": 78.0, "aiWinProbPct": 68.0,
                    "aiRankScore": 74.0, "fundamentals": {"sectorName": "제약"}, "watchdog": {"priceZ20": 0.4},
                },
            ]
        }
        picks = kat.select_buy_candidates(
            sim_data,
            ai_report={"evolvedParams": {"minAiWinProbPct": 52.0}},
            evo_report={},
            existing_codes=set(),
            cooldown_codes=set(),
            max_picks=5,
            sector_counts={"통신": 2},  # already at MAX_PER_SECTOR
        )
        codes = [it["code"] for _, _, it, _ in picks]
        self.assertEqual(codes, ["100003"])

    def test_telegram_report_surfaces_circuit_breaker(self):
        msg = kat.build_telegram_report(
            kis_env="VTS", dry_run=False, market_open_now=True, connection_status="CONNECTED_VTS_LIVE_ORDER",
            now_str="2026-12-25 10:00:00 KST", account_summary={"totalEvalAmt": 9_500_000, "cashAvailable": 5_000_000},
            live_holdings=[], radar_snapshot=[], planned_orders=[], executed_orders=[],
            ai_report={"generation": 20, "cvMetrics": {"ensembleAuc": 0.6844}},
            circuit_breaker="STOPLOSS_GUARD",
            stoploss_guard={"summary": "최근 7일 내 손절 2회 발생 → 신규 매수 일시정지"},
        )
        self.assertIn("STOPLOSS_GUARD", msg)


class TestQuantIndicators(unittest.TestCase):
    def test_hmm_detects_crash_stress(self):
        crash = [2600 * (1.001 ** i) * (1.0 + 0.003 * math.sin(i)) for i in range(70)] + [
            2780 * (0.975 ** i) * (1.0 + 0.015 * math.sin(i * 2)) for i in range(20)
        ]
        res = qi.fit_hmm_market_regime(crash)
        self.assertEqual(res["hmmState"], "CRASH_STRESS")
        self.assertGreaterEqual(res["crashProbPct"], 65.0)

    def test_quantstats_tearsheet_json_serializable(self):
        trades = [
            {"exitDate": "2026-10-01", "finalRetPct": 14.2, "holdDays": 12},
            {"exitDate": "2026-10-15", "finalRetPct": -6.5, "holdDays": 8},
            {"exitDate": "2026-11-01", "finalRetPct": 18.0, "holdDays": 15},
            {"exitDate": "2026-11-20", "finalRetPct": -4.0, "holdDays": 7},
            {"exitDate": "2026-12-05", "finalRetPct": 9.5, "holdDays": 10},
        ]
        qs = qi.compute_quantstats_tearsheet(trades)
        self.assertGreater(qs["profitFactor"], 3.0)
        self.assertGreater(qs["halfKellyPct"], 0.0)
        # Must serialize cleanly to JSON without numpy scalar TypeError
        dumped = json.dumps(qs)
        self.assertIn("profitFactor", dumped)

    def test_return_correlation_identical_and_inverse(self):
        dates = [f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(65)]
        sa = [{"d": d, "c": 10000 * (1.0 + 0.015 * math.sin(i * 0.5) + 0.002 * i)} for i, d in enumerate(dates)]
        sb = [{"d": d, "c": 20000 * (1.0 + 0.015 * math.sin(i * 0.5) + 0.002 * i)} for i, d in enumerate(dates)]
        sc = [{"d": d, "c": 15000 * (1.0 - 0.015 * math.sin(i * 0.5) + 0.002 * i)} for i, d in enumerate(dates)]
        self.assertGreater(qi.calc_return_correlation(sa, sb, window=60), 0.95)
        self.assertLess(qi.calc_return_correlation(sa, sc, window=60), -0.90)

    def test_value_trap_kill_switch(self):
        trap = {
            "tier": "A_DOUBLE_PASS", "aiWinProbPct": 68.0,
            "flow": {"safetyGrade": "SAFE", "recent5dDualIntensity": 5.0},
            "fundamentals": {"debtRatio": 420.0, "roe": -18.0, "opMargin": -22.0, "pbr": 0.25},
            "watchdog": {"sqzState": "RELEASE_UP"},
        }
        bb = qi.build_bull_bear_verdict(trap)
        self.assertTrue(bb["valueTrapBlocked"])
        self.assertEqual(bb["verdict"], "AVOID_TRAP")


class TestDashboardJsContract(unittest.TestCase):
    def test_index_html_inline_js_valid(self):
        if not shutil.which("node"):
            self.skipTest("node not available in environment")
        html_path = os.path.join(ROOT_DIR, "index.html")
        with open(html_path, encoding="utf-8") as f:
            html = f.read()
        scripts = [s for s in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S) if s.strip()]
        self.assertGreater(len(scripts), 0)
        for s in scripts:
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
                tf.write(s)
                p = tf.name
            try:
                res = subprocess.run(["node", "--check", p], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
            finally:
                os.unlink(p)


class TestAiSelfEvolver(unittest.TestCase):
    def test_three_family_ensemble_and_ood_guard(self):
        import numpy as np
        import ai_self_evolver as ae

        X, y, w, d = ae.extract_bootstrap_dataset()
        if len(X) < 30:
            self.skipTest("bootstrap dataset unavailable")
        X_np, y_np, w_np = np.array(X, dtype=float), np.array(y, dtype=int), np.array(w, dtype=float)
        cv = ae.evaluate_ensemble_cv(X_np, y_np, w_np, dates=d)
        self.assertGreaterEqual(cv["ensembleAuc"], 0.69)
        self.assertGreaterEqual(cv["purgedAuc"], 0.65)
        self.assertLess(cv["brierScore"], 0.225)

        imp, lr, et, svc, ood_pipe, _ = ae.fit_final_ensemble(X_np, y_np, w_np)
        med = imp.statistics_.reshape(1, -1)
        extreme = np.full_like(med, 9999.0)
        self.assertEqual(int(ood_pipe.predict(med)[0]), 1)
        self.assertEqual(int(ood_pipe.predict(extreme)[0]), -1)


if __name__ == "__main__":
    unittest.main()
