"""
Persistent regression test suite for risky trading, risk-guardrail, quant, and UI paths
(built following Ponytail engineering discipline: every risky path ships with a fast, offline test).
"""

import json
import gzip
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from datetime import datetime, timedelta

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

    def test_add_on_buy_is_off_and_reads_the_real_return_when_turned_on(self):
        from unittest.mock import patch

        held = {"pnlPct": 4.0, "exitSignal": "HOLD", "exitScore": 10.0}
        self.assertFalse(kat.pyramid_add_ready(held, {"pyramidStage": 1}))
        with patch.dict(kat.EXECUTION_POLICY, {"pyramidAddEnabled": True}):
            self.assertTrue(kat.pyramid_add_ready(held, {"pyramidStage": 1}))
            for row, meta in (({"pnlPct": -4.0}, {}), ({"pnlPct": 10.0}, {}), ({"exitSignal": "HEAT_WARN"}, {}), ({"exitScore": 35.0}, {}),
                              ({"flowDivergence": True}, {}), ({"dangerDisclosures": ["x"]}, {}), ({}, {"pyramidStage": 0}),
                              ({}, {"pyramidAddDone": True}), ({}, {"partial1Taken": True})):
                self.assertFalse(kat.pyramid_add_ready({**held, **row}, {"pyramidStage": 1, **meta}), (row, meta))

    def test_sell_alert_shows_return_and_guide_from_the_holdings_snapshot(self):
        with open(os.path.join(ROOT_DIR, "scripts", "kis_auto_trader.py"), encoding="utf-8") as f:
            snapshot = f.read().split("radar_snapshot.append({")[1].split("})")[0]
        row = {"name": "대상", "code": "001680", "exitSignal": "EXIT_NOW", "exitScore": 80, "pnlPct": -7.25, "guide": "전량 매도"}
        for key in row:
            self.assertIn(f'"{key}":', snapshot)
        msg = kat.build_telegram_report("VTS", True, True, "ok", "now", {}, [], [row], [], [], {})
        self.assertIn("대상(001680) -7.25% | EXIT_NOW", msg)
        self.assertIn("전량 매도", msg)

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
    def test_unvalidated_ai_probability_does_not_filter_or_rank_buys(self):
        item = {
            "code": "123456", "name": "후보", "tier": "A_DOUBLE_PASS", "liqPass10Eok": True,
            "entryZone": "SWEET_SPOT", "market": "KOSPI", "actionScore": 72.0,
            "aiWinProbPct": 1.0, "aiRankScore": 5.0,
            "fundamentals": {}, "watchdog": {},
        }
        sim = {"items": [item], "aiModelScoreValidated": False}
        picks = kat.select_buy_candidates(
            sim, {"aiScoreValidated": False, "evolvedParams": {"minAiWinProbPct": 95.0}}, {},
            set(), set(), 1,
        )
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0][0], 72.0)
        self.assertIsNone(picks[0][1])

        sim["aiModelScoreValidated"] = True
        picks_validated = kat.select_buy_candidates(
            sim, {"aiScoreValidated": True, "evolvedParams": {"minAiWinProbPct": 95.0}}, {},
            set(), set(), 1,
        )
        self.assertEqual(picks_validated, [])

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
    def test_bootstrap_and_t0_flow_features_ignore_post_t0_flow(self):
        import numpy as np
        from unittest.mock import patch
        import ai_self_evolver as ae
        import match_t0_similarity as mt0

        dates = [(datetime(2025, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(80)]
        rows = []
        for i, day in enumerate(dates):
            rows.append({
                "d": day, "c": 100.0 + i, "h": 101.0 + i, "l": 99.0 + i,
                "v": 1000.0 + i, "fv": 10.0 if i % 2 else -5.0,
                "iv": 8.0 if i % 3 else -4.0, "tv": 1000.0,
            })
        changed_rows = [dict(row) for row in rows]
        for row in changed_rows[66:]:
            row["fv"] = 900_000.0
            row["iv"] = 700_000.0

        feature_sets = []
        for test_rows in (rows, changed_rows):
            with tempfile.NamedTemporaryFile(suffix=".json.gz") as tmp:
                with gzip.open(tmp.name, "wt", encoding="utf-8") as f:
                    json.dump({"stocks": [{"t0Pos": 65, "label": 1, "rows": test_rows}]}, f)
                with patch.object(ae, "RAW_52W_GZ", tmp.name):
                    X, _, _, _ = ae.extract_bootstrap_dataset()
                feature_sets.append(np.asarray(X, dtype=float))
        np.testing.assert_allclose(feature_sets[0], feature_sets[1], equal_nan=True)

        flow_a = mt0.extract_t0_flow_features(rows, 65)
        flow_b = mt0.extract_t0_flow_features(changed_rows, 65)
        self.assertEqual(flow_a["pre10_vs_pre20_dual_int"], flow_b["pre10_vs_pre20_dual_int"])
        self.assertIsNone(flow_a["post_dual_int"])
        self.assertNotIn("post_dual_int", {key for key, _, _ in mt0.FLOW_T0_FEATURES})
        cand_a = {"features": {}, "t0FlowFeatures": flow_a}
        cand_b = {"features": {}, "t0FlowFeatures": {**flow_b, "delta_dual_int": 9999.0}}
        np.testing.assert_allclose(ae.build_candidate_vector(cand_a), ae.build_candidate_vector(cand_b), equal_nan=True)

    def test_walk_forward_groups_never_train_on_validation_dates(self):
        import numpy as np
        import ai_self_evolver as ae

        groups = np.repeat(np.array([f"2025-{i:02d}" for i in range(1, 13)]), 2)
        folds = list(ae.walk_forward_group_splits(groups, n_splits=3))
        self.assertEqual(len(folds), 3)
        for train_idx, valid_idx in folds:
            train_groups = set(groups[train_idx])
            valid_groups = set(groups[valid_idx])
            self.assertTrue(train_groups.isdisjoint(valid_groups))
            self.assertLess(max(train_groups), min(valid_groups))

    def test_ai_score_stays_inactive_below_existing_validation_floors(self):
        import ai_self_evolver as ae

        folds = [{"fold": n} for n in range(3)]
        passed = {"ensembleAuc": 0.70, "purgedAuc": 0.66, "brierScore": 0.22, "purgedBrier": 0.22, "walkForwardFolds": folds}
        failed_walk_forward = {"ensembleAuc": 0.75, "purgedAuc": 0.64, "brierScore": 0.20, "purgedBrier": 0.20, "walkForwardFolds": folds}
        self.assertTrue(ae.model_validation_ready(passed, ae.BOOTSTRAP_TARGET_VERSION))
        self.assertFalse(ae.model_validation_ready(failed_walk_forward, ae.BOOTSTRAP_TARGET_VERSION))
        self.assertFalse(ae.model_validation_ready(passed, "legacy_variable_horizon"))
        self.assertFalse(ae.model_validation_ready({"ensembleAuc": 0.80}, ae.BOOTSTRAP_TARGET_VERSION))
        self.assertEqual(ae.calc_candidate_rank_score(70, 99, False), 70.0)
        self.assertEqual(ae.calc_candidate_rank_score(70, 90, True), 78.0)

    def test_three_family_ensemble_and_ood_guard(self):
        import numpy as np
        import ai_self_evolver as ae

        X, y, w, d = ae.extract_bootstrap_dataset()
        if len(X) < 30:
            self.skipTest("bootstrap dataset unavailable")
        X_np, y_np, w_np = np.array(X, dtype=float), np.array(y, dtype=int), np.array(w, dtype=float)
        cv = ae.evaluate_ensemble_cv(X_np, y_np, w_np, dates=d)
        target_version = ae.get_bootstrap_target_version()
        # A weak model must switch AI scores off, not fail the pre-trade gate and block stop-loss sells.
        # The floors are repeated as literals so lowering them in the code still fails here.
        meets_floors = (
            target_version == ae.BOOTSTRAP_TARGET_VERSION
            and cv["ensembleAuc"] >= 0.69
            and (cv["purgedAuc"] or 0.0) >= 0.65
            and cv["brierScore"] < 0.225
            and cv["purgedBrier"] is not None
            and cv["purgedBrier"] < min(0.225, cv["purgedBaseBrier"])
            and len(cv["walkForwardFolds"]) >= 3
        )
        self.assertEqual(ae.model_validation_ready(cv, target_version), meets_floors)
        if not meets_floors:
            self.assertEqual(ae.calc_candidate_rank_score(70, 99, ae.model_validation_ready(cv, target_version)), 70.0)

        imp, lr, et, svc, ood_pipe, _ = ae.fit_final_ensemble(X_np, y_np, w_np)
        med = imp.statistics_.reshape(1, -1)
        extreme = np.full_like(med, 9999.0)
        self.assertEqual(int(ood_pipe.predict(med)[0]), 1)
        self.assertEqual(int(ood_pipe.predict(extreme)[0]), -1)


class TestHistoricalBootstrapLabels(unittest.TestCase):
    SEED = {"code": "123456", "name": "가상종목", "market": "KOSPI", "source": "test"}

    @staticmethod
    def bars(closes):
        return [{
            "date": (datetime(2024, 1, 1) + timedelta(days=i)).strftime("%Y.%m.%d"),
            "open": c, "high": c, "low": c, "close": c, "volume": 10_000_000,
        } for i, c in enumerate(closes)]

    def test_low_and_label_ignore_everything_after_the_outcome(self):
        import collect_52w_history as c52

        closes = [100.0 + (i % 3) for i in range(700)]
        t0 = 634  # the last start day this length allows
        closes[t0] = 50.0
        closes[t0 + 1:] = [80.0] * c52.POST_BUF
        idx = {b["date"]: 1000.0 for b in self.bars(closes)}
        base, reason = c52.evaluate_ohlcv_event(self.SEED, self.bars(closes), idx)
        self.assertEqual(reason, "ok")
        self.assertEqual(base["t0Date"], self.bars(closes)[t0]["date"])
        self.assertEqual(base["outcomeDate"], self.bars(closes)[t0 + 61]["date"])
        self.assertEqual(base["labelVersion"], c52.TARGET_VERSION)
        self.assertEqual(base["labelHorizonDays"], 60)
        # Flat after a next-close entry: the T0-day bounce is not earned, only the cost is.
        self.assertEqual(base["netRet60dPct"], -0.35)
        self.assertEqual(base["label"], 0)

        tail_changed = list(closes)
        tail_changed[t0 + 62:] = [500.0] * len(tail_changed[t0 + 62:])
        other, _ = c52.evaluate_ohlcv_event(self.SEED, self.bars(tail_changed), idx)
        self.assertEqual((base["t0Date"], base["label"], base["maxRallyPct"]), (other["t0Date"], other["label"], other["maxRallyPct"]))

    def test_broken_low_stays_in_the_sample(self):
        import collect_52w_history as c52

        closes = [100.0 + (i % 3) for i in range(700)]
        closes[640:] = [60.0 - 0.5 * i for i in range(60)]
        closes += [30.0] * 20
        idx = {b["date"]: 1000.0 for b in self.bars(closes)}
        ev, reason = c52.evaluate_ohlcv_event(self.SEED, self.bars(closes), idx)
        self.assertEqual(reason, "ok")
        self.assertLess(ev["outcomeClose"], ev["t0Close"])
        self.assertEqual(ev["label"], 0)

    def test_unmatured_event_is_not_labeled(self):
        import collect_52w_history as c52

        closes = [50.0 if i == 280 else 100.0 for i in range(300)]
        event, reason = c52.evaluate_ohlcv_event(self.SEED, self.bars(closes), {})
        self.assertIsNone(event)
        self.assertEqual(reason, "t0_no_post")

    def test_random_prices_show_no_backtest_edge(self):
        import random
        import autonomous_research_lab as arl
        import collect_52w_history as c52

        rng = random.Random(3)
        stocks = []
        for k in range(300):
            closes, price = [], 10_000.0
            for _ in range(500):
                price *= 1.0 + rng.gauss(0, 0.025)
                closes.append(price)
            chron = self.bars(closes)
            t0 = c52.find_pit_low(chron, f"{k:06d}")
            if t0 is None or len(chron) - 1 - t0 < c52.POST_BUF:
                continue
            rows = [{"h": r["high"], "l": r["low"], "c": r["close"]} for r in chron[t0 - 65:t0 + 66]]
            stocks.append({"t0Pos": 65, "rows": rows})
        result = arl.evaluate_exit_policy_subset(stocks, arl.DEFAULT_EXIT_POLICY)
        self.assertGreater(result["trades"], 100)
        self.assertLess(result["avgRetPct"], 1.0)
        self.assertLess(result["profitFactor"], 1.3)


class TestReliability(unittest.TestCase):
    def test_closed_session_survives_midnight_weekend_and_holiday(self):
        for stamp, expected in (
            ((2026, 12, 24, 3, 55), "2026-12-23"), ((2026, 12, 24, 15, 0), "2026-12-23"),
            ((2026, 12, 24, 16, 0), "2026-12-24"), ((2026, 12, 27, 23, 0), "2026-12-24"),
            ((2026, 7, 18, 2, 0), "2026-07-16"),
        ):
            self.assertEqual(qec.latest_closed_session(datetime(*stamp, tzinfo=kat.KST)), expected)

    def test_signals_fill_only_at_a_later_finished_close(self):
        import evolve_quant_loop as evo
        import signal_ledger_tracker as slt

        rows = [{"d": "2026-12-22", "c": 100.0, "v": 5}, {"d": "2026-12-23", "c": 105.0, "v": 0},
                {"d": "2026-12-24", "c": 110.0, "v": 5}]
        pos = {"signalDate": "2026-12-22", "status": "PENDING"}
        self.assertFalse(evo.fill_pending_position(pos, rows, {}, "2026-12-23"))
        self.assertEqual(pos["status"], "PENDING")
        self.assertTrue(evo.fill_pending_position(pos, rows, {"2026-12-24": 900.0}, "2026-12-24"))
        self.assertEqual((pos["status"], pos["entryDate"], pos["entryPrice"], pos["entryIndexClose"]), ("OPEN", "2026-12-24", 110, 900.0))
        self.assertEqual(evo.signal_day(pos), "2026-12-22")

        trade = {"signalDate": "2026.12.22", "status": "PENDING"}
        bars = [("2026.12.22", 100, 5), ("2026.12.24", 110, 5)]
        self.assertTrue(slt.fill_pending_trade(trade, bars, [{"date": "2026.12.24", "close": 900}], "2026-12-24"))
        self.assertEqual((trade["entryDate"], trade["entryPrice"], trade["entryIndexClose"]), ("2026.12.24", 110.0, 900.0))

    def test_walk_forward_embargo_covers_the_outcome_window(self):
        import ai_self_evolver as ae

        dates = ["2026.01.02", "2026.03.20", "2026.03.25", "2026.07.01", "2026.07.10"]
        self.assertEqual(ae.embargo_train_indices(dates, [0, 1, 2], [3, 4]).tolist(), [0, 1])

    def test_probability_must_beat_the_base_rate(self):
        import ai_self_evolver as ae

        m = {"ensembleAuc": 0.70, "purgedAuc": 0.66, "brierScore": 0.10, "purgedBrier": 0.10,
             "purgedBaseBrier": 0.09, "walkForwardFolds": [1, 2, 3]}
        self.assertFalse(ae.model_validation_ready(m, ae.BOOTSTRAP_TARGET_VERSION))

    def test_lab_does_not_experiment_on_hindsight_labels(self):
        import json
        import tempfile
        from unittest.mock import patch
        import ai_self_evolver as ae
        import autonomous_research_lab as arl

        # Results saved from hindsight labels must be dropped, whatever the repository's own state file holds.
        old = {"targetVersion": "t0_forward_60d_v2", "championExitMetrics": {"oos": {"trades": 9}},
               "activeChampionModel": {**ae.DEFAULT_MODEL_CFG, "svcC": 9.9}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(old, f)
            with patch.object(arl, "RESEARCH_STATE_JSON", path), \
                    patch.object(ae, "get_bootstrap_target_version", return_value="t0_forward_60d_v2"):
                res = arl.run_research_session(now_kst=datetime(2026, 12, 26, 11, 0, tzinfo=kat.KST), save_state=False)
        state = res["state"]
        self.assertEqual(res["promotedCount"], 0)
        self.assertEqual(state["championExitMetrics"], {})
        self.assertEqual(state["activeChampionModel"], ae.DEFAULT_MODEL_CFG)
        self.assertTrue(state["validationNote"])


class TestPipelineStability(unittest.TestCase):
    def setUp(self):
        import quant_common as qc

        qc._failures.clear()
        qc._outages.clear()
        self.addCleanup(qc._failures.clear)
        self.addCleanup(qc._outages.clear)

    def serve(self, statuses):
        """Local server that answers with the given statuses in order, then 200."""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                status = statuses[len(hits)] if len(hits) < len(statuses) else 200
                hits.append(status)
                body = b'{"ok": true}'
                self.send_response(status)
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/?crtfc_key=SECRETKEY", hits

    def test_get_retries_rate_limits_but_not_missing_pages(self):
        import requests
        import quant_common as qc

        url, hits = self.serve([429, 429])
        self.assertEqual(qc.http_get(url).json(), {"ok": True})
        self.assertEqual(hits, [429, 429, 200])

        url, hits = self.serve([404])
        with self.assertRaises(requests.HTTPError) as ctx:
            qc.http_get(url)
        self.assertEqual(hits, [404])
        with self.assertLogs("stocklist.common", "WARNING") as logs:
            qc.note_failure("dart", ctx.exception)
        self.assertIn("HTTP 404", logs.output[0])
        self.assertNotIn("SECRETKEY", logs.output[0])

    def test_outage_stops_further_requests(self):
        import requests
        from unittest.mock import Mock, patch
        import quant_common as qc

        session = Mock()
        session.get.side_effect = requests.ConnectionError()
        with patch.object(qc, "_session", return_value=session), patch.object(qc.log, "error"):
            for _ in range(qc.OUTAGE_LIMIT + 25):
                self.assertRaises(requests.ConnectionError, qc.http_get, "https://example.test/x")
        self.assertEqual(session.get.call_count, qc.OUTAGE_LIMIT)

    def test_order_requests_are_never_retried(self):
        import quant_common as qc

        retry = qc._session().get_adapter("https://x").max_retries
        self.assertEqual(set(retry.allowed_methods), {"GET"})
        with open(os.path.join(ROOT_DIR, "scripts", "kis_auto_trader.py"), encoding="utf-8") as f:
            self.assertNotIn("max_retries", f.read())

    def test_too_many_failures_abort_before_saving(self):
        import quant_common as qc

        qc._failures["candles"] = 5
        qc.require_complete("candles", 100, 5)
        qc._failures["candles"] = 6
        self.assertRaises(SystemExit, qc.require_complete, "candles", 100, 5)
        self.assertRaises(SystemExit, qc.require_complete, "nothing listed", 0, 5)

    def test_interrupted_save_keeps_the_old_file(self):
        import tempfile
        import quant_common as qc

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ledger.json")
            qc.save_json(path, {"trades": [1]})
            self.assertRaises(TypeError, qc.save_json, path, {"trades": [1, object()]})
            self.assertEqual(qc.load_json(path), {"trades": [1]})
            self.assertEqual(os.listdir(d), ["ledger.json"])
            with open(path, "w") as f:
                f.write('{"trades": [1')
            with self.assertLogs("stocklist.common", "WARNING"):
                self.assertEqual(qc.load_json(path, {}), {})
            self.assertRaises(ValueError, qc.load_json, path, {}, strict=True)

    def test_snapshot_age_is_measured_in_sessions(self):
        import check_pipeline_health as health

        monday_open = datetime(2026, 12, 28, 9, 17, tzinfo=kat.KST)
        for stamp, fresh in (
            ("2026-12-24 23:50:00 KST", True), ("2026-12-25 04:11:17 KST", True),
            ("2026-12-24T14:52:19.191254+00:00", True), ("2026-12-24 03:55:00 KST", False),
            ("", False), (None, False), ("-", False),
        ):
            self.assertEqual(qec.is_current_session(stamp, monday_open), fresh, stamp)
        self.assertEqual(health.lag_days("2026-12-24 03:55:00 KST", monday_open), 1)
        self.assertIsNone(health.lag_days("-", monday_open))
        # Rescoring old candidates must not make them look new.
        self.assertEqual(health.snapshot_time({"updatedAt": "new", "sourceUpdatedAt": "old"}), "old")

    def test_old_candidates_or_unknown_orders_halt_buys(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest.mock import patch

        now = datetime(2026, 12, 28, 10, 0, tzinfo=kat.KST)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return now

        def run(source_time, ledger_text=None):
            with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
                def put(name, text):
                    path = os.path.join(d, name)
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
                    return path

                sim = put("sim.json", json.dumps({
                    "updatedAt": "2026-12-28 05:00:00 KST", "sourceUpdatedAt": source_time, "items": []}))
                ledger = os.path.join(d, "kis.json")
                if ledger_text is not None:
                    put("kis.json", ledger_text)
                picked = []
                stack.enter_context(patch.dict(os.environ, {"KIS_APP_KEY": "", "KIS_APP_SECRET": "", "KIS_ACCOUNT_NO": ""}))
                for name, value in (
                    ("SIM_JSON", sim), ("KIS_LEDGER_JSON", ledger), ("datetime", Clock), ("load_env", lambda: None),
                    ("send_telegram", lambda *a, **k: False),
                    ("select_buy_candidates", lambda *a, **k: picked.append(1) or []),
                ):
                    stack.enter_context(patch.object(kat, name, value))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                kat.main()
                return bool(picked)

        self.assertTrue(run("2026-12-25 04:00:00 KST"))
        self.assertFalse(run("2026-12-24 04:00:00 KST"))
        self.assertFalse(run("2026-12-25 04:00:00 KST", '{"orders": ['))

    def test_config_has_no_trading_or_model_floor_switches(self):
        import quant_common as qc

        self.assertEqual(set(qc.load_config()), {"collection", "low52", "high52", "health", "ranking", "backtest", "riser_lows", "report"})


class TestAiDuoBridge(unittest.TestCase):
    def test_bridge_consensus_filters_rejects_and_builds_scoreboard(self):
        from datetime import datetime, timedelta, timezone
        import sync_ai_duo_consensus as bridge

        radar = {
            "meta": {"market_date": "2026-12-24", "universe_count": 300, "market_regime": "NEUTRAL"},
            "backtest": {"hit_rate_60d_pct": 22.5, "avg_return_60d_pct": -10.2, "max_drawdown_pct": -40.1},
            "candidates": [
                {"rank": 1, "ticker": "139480", "name": "이마트", "total_score": 77.1, "grade": "B", "rebound_confirmed": True},
                {"rank": 2, "ticker": "013120", "name": "동원개발", "total_score": 64.9, "grade": "B"},
            ],
        }
        peak_exit = {
            "peak_radar_items": [
                {"ticker": "999999", "name": "과열주", "peak_risk_score": 68.5, "sell_stage": "SPLIT_SELL_1", "recommended_action": "분할익절"},
            ],
        }
        ml_snap = {
            "ledger_stats": {"total_logged_picks": 61, "evaluated_20d_count": 0},
            "validation": {"oos_auc": 0.4059, "brier_score": 0.4649, "rule_oos_hit_rate_60d_pct": 57.2},
        }
        sim_data = {
            "items": [
                {"code": "139480", "name": "이마트", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 78.3, "aiWinProbPct": 58.0},
                {"code": "013120", "name": "동원개발", "market": "KOSDAQ", "tier": "D_SKIP", "actionScore": 78.3, "aiWinProbPct": 43.8},
            ],
        }
        ai_rep = {"generation": 3, "cvMetrics": {"ensembleAuc": 0.7018, "purgedAuc": 0.6657, "brierScore": 0.218}}
        now_kst = datetime(2026, 12, 25, 17, 0, tzinfo=timezone(timedelta(hours=9)))

        out = bridge.build_bridge_payload(radar, {}, {}, peak_exit, ml_snap, sim_data, {}, ai_rep, {}, {}, {}, now_kst)
        self.assertEqual(out["syncStatus"], "OK")
        # D_SKIP must be excluded from crossConsensusPicks, leaving only 이마트
        self.assertEqual([p["code"] for p in out["crossConsensusPicks"]], ["139480"])
        self.assertIn("999999", out["peakExitAlertMap"])
        self.assertEqual(out["championVsChallenger"]["champion"]["aiOosAuc"], 0.7018)
        self.assertEqual(out["championVsChallenger"]["challenger"]["mlOosAuc"], 0.4059)

    def test_kis_select_buy_candidates_ai_duo_boost_and_peak_block(self):
        import kis_auto_trader as kt

        sim_data = {
            "aiModelScoreValidated": True,
            "items": [
                {
                    "code": "111111", "name": "일반A", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 75.0, "aiWinProbPct": 60.0, "aiPass": True, "aiRankScore": 65.0,
                    "currClose": 10000, "flow": {"safetyGrade": "SAFE"}, "fundamentals": {"sectorName": "반도체"},
                },
                {
                    "code": "222222", "name": "합의A", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 74.0, "aiWinProbPct": 59.0, "aiPass": True, "aiRankScore": 64.0,
                    "currClose": 10000, "flow": {"safetyGrade": "SAFE"}, "fundamentals": {"sectorName": "유통"},
                },
                {
                    "code": "333333", "name": "고점경고A", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 90.0, "aiWinProbPct": 75.0, "aiPass": True, "aiRankScore": 80.0,
                    "currClose": 10000, "flow": {"safetyGrade": "SAFE"}, "fundamentals": {"sectorName": "바이오"},
                },
            ],
        }
        duo_bridge = {
            "buyConsensusMap": {"222222": {"code": "222222", "rank": 1, "totalScore": 80.0, "sources": ["AI_DUO_RADAR"]}},
            "peakExitAlertMap": {"333333": {"code": "333333", "peakRiskScore": 62.0, "sellStage": "SPLIT_SELL_1"}},
        }
        ai_report = {"aiScoreValidated": True, "evolvedParams": {"minAiWinProbPct": 52.0}, "aiTopPicks": []}
        evo_report = {"regimeGate": {"KOSPI": "NORMAL", "KOSDAQ": "NORMAL"}}
        cands = kt.select_buy_candidates(
            sim_data, ai_report, evo_report, set(), set(), 5, duo_bridge=duo_bridge,
        )
        codes = [c[2]["code"] for c in cands]
        # 333333 must be blocked by peakRiskScore >= 50, and 222222 (+3.0 boost -> 67.0) must outrank 111111 (65.0)
        self.assertNotIn("333333", codes)
        self.assertEqual(codes, ["222222", "111111"])
        self.assertEqual(cands[0][0], 67.0)
        self.assertEqual(cands[1][0], 65.0)


class TestTradingAgentsRisk(unittest.TestCase):
    def test_stock_risk_var_cvar_beta_and_split_guard(self):
        dates = [f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(60)]
        bench = [{"d": d, "c": 2500.0 * (1.0 + 0.01 * math.sin(i * 0.4) + 0.001 * i)} for i, d in enumerate(dates)]
        stock = [{"d": d, "c": 10000.0 * (1.0 + 0.02 * math.sin(i * 0.4) + 0.0015 * i)} for i, d in enumerate(dates)]
        rm = qi.compute_stock_risk_metrics(stock, bench_rows=bench)
        self.assertGreaterEqual(rm["cvar95Pct"], rm["var95Pct"])
        self.assertGreater(rm["vol20dPct"], 0.0)
        self.assertLessEqual(rm["mddPct"], 0.0)
        self.assertFalse(rm["splitLikeDrop"])
        self.assertGreater(rm["beta"], 1.2)

        # Unadjusted split-like -50% drop must trip splitLikeDrop guard
        split_series = [10000.0] * 15 + [4800.0] * 10
        rm_split = qi.compute_stock_risk_metrics(split_series)
        self.assertTrue(rm_split["splitLikeDrop"])

    def test_portfolio_variance_shares_and_effective_holdings(self):
        dates = [f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(50)]
        # Stock A has 4x volatility of B & C -> must dominate variance share even at equal weights
        ohlcv = {
            "A": [{"d": d, "c": 10000.0 * (1.0 + 0.08 * math.sin(i * 0.7))} for i, d in enumerate(dates)],
            "B": [{"d": d, "c": 10000.0 * (1.0 + 0.015 * math.cos(i * 0.5))} for i, d in enumerate(dates)],
            "C": [{"d": d, "c": 10000.0 * (1.0 + 0.015 * math.sin(i * 1.1))} for i, d in enumerate(dates)],
        }
        holdings = [
            {"code": "A", "name": "고변동주", "evalAmt": 1_000_000},
            {"code": "B", "name": "안정주1", "evalAmt": 1_000_000},
            {"code": "C", "name": "안정주2", "evalAmt": 1_000_000},
        ]
        pr = qi.compute_portfolio_risk_summary(holdings, ohlcv)
        self.assertIsNotNone(pr)
        self.assertAlmostEqual(pr["effHoldingsByWeight"], 3.0, places=1)
        self.assertLess(pr["effHoldingsByRisk"], pr["effHoldingsByWeight"])
        total_share = sum(h["varianceSharePct"] for h in pr["holdings"])
        self.assertAlmostEqual(total_share, 100.0, delta=0.5)
        self.assertEqual(pr["topRiskDriver"]["code"], "A")
        self.assertGreater(pr["topRiskDriver"]["varianceSharePct"], 75.0)
        self.assertGreaterEqual(pr["cvar95Pct"], pr["var95Pct"])

    def test_pre_mortem_and_thesis_breakers_in_verdict(self):
        spark = [10000 * (1.0 + 0.025 * math.sin(i * 0.5)) for i in range(45)]
        item = {
            "tier": "A_DOUBLE_PASS", "aiWinProbPct": 64.0, "spark60": spark,
            "flow": {"safetyGrade": "SAFE", "recent5dDualIntensity": 4.2},
            "fundamentals": {"per": 10.5, "roe": 12.0, "debtRatio": 65.0},
            "watchdog": {"sqzState": "RELEASE_UP", "box2Lower": 9400},
        }
        bb = qi.build_bull_bear_verdict(item)
        self.assertIn("사전부검:", bb["preMortem"])
        self.assertGreaterEqual(len(bb["thesisBreakers"]), 1)
        self.assertIsNotNone(bb["tailRisk"])
        self.assertGreater(bb["tailRisk"]["var95Pct"], 0.0)


class TestProjectConstraints(unittest.TestCase):
    """Mechanical quality & safety gates enforcing CONSTRAINTS.md."""

    def test_governance_docs_exist(self):
        self.assertTrue(os.path.exists(os.path.join(ROOT_DIR, "CONSTRAINTS.md")))
        self.assertTrue(os.path.exists(os.path.join(ROOT_DIR, ".agents", "rules", "ponytail.md")))
        self.assertTrue(os.path.exists(os.path.join(ROOT_DIR, "CLAUDE.md")))
        claude_cfg_path = os.path.join(ROOT_DIR, ".claude", "settings.json")
        self.assertTrue(os.path.exists(claude_cfg_path))
        with open(claude_cfg_path, encoding="utf-8") as f:
            claude_cfg = json.load(f)
        deny = claude_cfg.get("permissions", {}).get("deny", [])
        self.assertTrue(any("KIS_ENV=REAL" in x for x in deny))
        self.assertTrue(any("tokens" in x for x in deny))

    def test_kis_trader_safe_defaults_and_telegram_risk_line(self):
        import kis_auto_trader as kt

        with open(os.path.join(ROOT_DIR, "scripts", "kis_auto_trader.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('os.environ.get("KIS_ENV", "VTS")', src)
        self.assertIn('parse_bool(os.environ.get("KIS_DRY_RUN"), default=True)', src)

        msg = kt.build_telegram_report(
            kis_env="VTS", dry_run=True, market_open_now=False, connection_status="OK",
            now_str="2026-12-25 15:00:00 KST",
            account_summary={"totalEvalAmt": 10_000_000, "cashAvailable": 5_000_000},
            live_holdings=[{"code": "005930", "name": "삼성전자", "qty": 10, "pnlPct": 2.5}],
            radar_snapshot=[], planned_orders=[], executed_orders=[], ai_report={"generation": 3},
            port_risk_analytics={
                "var95Pct": 2.4, "cvar95Pct": 3.5, "effHoldingsByRisk": 2.1, "effHoldingsByWeight": 3.0,
                "topRiskDriver": {"name": "삼성전자", "varianceSharePct": 58.2},
            },
        )
        self.assertIn("VaR95 -2.4%", msg)
        self.assertIn("N_eff 2.1/3.0", msg)

    def test_no_legacy_naver_links_in_dashboard(self):
        with open(os.path.join(ROOT_DIR, "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertNotIn("finance.naver.com/item/main.naver", html)
        self.assertIn("m.stock.naver.com/domestic/stock/", html)


class TestNewsMemoryAndSecurity(unittest.TestCase):
    def test_news_sentiment_critical_risk_catalyst_and_negation(self):
        from datetime import datetime, timedelta, timezone
        import news_sentiment as ns

        now = datetime(2026, 12, 25, 15, 0, tzinfo=timezone(timedelta(hours=9)))
        risk_res = ns.classify_headlines(
            [{"title": "A사, 1000억 규모 주주배정 유상증자 결정", "datetime": "202612241000", "officeName": "한경"}],
            now_kst=now,
        )
        self.assertTrue(risk_res["riskBlocked"])
        self.assertEqual(risk_res["grade"], "CRITICAL_RISK")

        # Relief/negation guard must avoid false positive block
        relief_res = ns.classify_headlines(
            [{"title": "B사, 상장폐지 우려 해소 및 적자 탈출 본격화", "datetime": "202612241000", "officeName": "매경"}],
            now_kst=now,
        )
        self.assertFalse(relief_res["riskBlocked"])

        cat_res = ns.classify_headlines(
            [{"title": "C사, 500억 규모 대형 수주 및 자사주 소각 결정", "datetime": "202612241400", "officeName": "연합"}],
            now_kst=now,
        )
        self.assertFalse(cat_res["riskBlocked"])
        self.assertEqual(cat_res["grade"], "CATALYST")
        self.assertGreater(cat_res["score"], 20)

    def test_trade_reflection_memory_and_trader_integration(self):
        import kis_auto_trader as kt
        import trade_reflection_memory as tm

        # 3 losses in sector:바이오 -> CAUTION (-2.0); 3 wins in sector:반도체 -> EDGE (+1.5); 2 losses in 화학 -> OBSERVING
        t0_led = {
            "positions": [
                {"status": "CLOSED", "code": "001", "name": "바1", "sector": "바이오", "exitDate": "2026-12-01", "finalRetPct": -7.0, "exitReason": "HARD_STOP"},
                {"status": "CLOSED", "code": "002", "name": "바2", "sector": "바이오", "exitDate": "2026-12-02", "finalRetPct": -6.5, "exitReason": "HARD_STOP"},
                {"status": "CLOSED", "code": "003", "name": "바3", "sector": "바이오", "exitDate": "2026-12-03", "finalRetPct": -5.0, "exitReason": "TIME_STOP"},
                {"status": "CLOSED", "code": "004", "name": "반1", "sector": "반도체", "exitDate": "2026-12-04", "finalRetPct": 12.0, "exitReason": "TAKE_1ST"},
                {"status": "CLOSED", "code": "005", "name": "반2", "sector": "반도체", "exitDate": "2026-12-05", "finalRetPct": 9.5, "exitReason": "TRAIL"},
                {"status": "CLOSED", "code": "006", "name": "반3", "sector": "반도체", "exitDate": "2026-12-06", "finalRetPct": 14.0, "exitReason": "TRAIL"},
                {"status": "CLOSED", "code": "007", "name": "화1", "sector": "화학", "exitDate": "2026-12-07", "finalRetPct": -4.0, "exitReason": "STOP"},
                {"status": "CLOSED", "code": "008", "name": "화2", "sector": "화학", "exitDate": "2026-12-08", "finalRetPct": -5.0, "exitReason": "STOP"},
            ]
        }
        mem = tm.build_reflection_memory(t0_led, {}, {})
        self.assertEqual(mem["summary"]["mode"], "ACTIVE")
        self.assertEqual(tm.recall_trade_lessons({"fundamentals": {"sectorName": "바이오"}}, mem)["signal"], "CAUTION")
        self.assertEqual(tm.recall_trade_lessons({"fundamentals": {"sectorName": "반도체"}}, mem)["signal"], "EDGE")
        self.assertEqual(tm.recall_trade_lessons({"fundamentals": {"sectorName": "화학"}}, mem)["signal"], "OBSERVING")

        sim_data = {
            "aiModelScoreValidated": True,
            "items": [
                {
                    "code": "100001", "name": "악재뉴스주", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 90.0, "aiWinProbPct": 75.0, "aiRankScore": 80.0,
                    "currClose": 10000, "fundamentals": {"sectorName": "반도체"},
                },
                {
                    "code": "100002", "name": "호재반도체", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 72.0, "aiWinProbPct": 60.0, "aiRankScore": 65.0,
                    "currClose": 10000, "fundamentals": {"sectorName": "반도체"},
                },
                {
                    "code": "100003", "name": "주의바이오", "market": "KOSPI", "tier": "A_DOUBLE_PASS",
                    "liqPass10Eok": True, "actionScore": 74.0, "aiWinProbPct": 60.0, "aiRankScore": 66.0,
                    "currClose": 10000, "fundamentals": {"sectorName": "바이오"},
                },
            ]
        }
        news_snap = {
            "byCode": {
                "100001": {"riskBlocked": True, "grade": "CRITICAL_RISK"},
                "100002": {"riskBlocked": False, "grade": "CATALYST"},
            }
        }
        cands = kt.select_buy_candidates(
            sim_data, {"aiScoreValidated": True, "evolvedParams": {"minAiWinProbPct": 52.0}}, {"regimeGate": {"KOSPI": "NORMAL"}},
            set(), set(), 5, news_snap=news_snap, trade_memory=mem,
        )
        # 100001 blocked by critical news; 100002 (65 + 1.5 news + 1.5 edge = 68) beats 100003 (66 - 2.0 caution = 64)
        self.assertEqual([c[2]["code"] for c in cands], ["100002", "100003"])
        self.assertEqual(cands[0][0], 68.0)
        self.assertEqual(cands[1][0], 64.0)

    def test_security_audit_gate_passes_clean_repo(self):
        import security_audit_gate as sag

        rep = sag.run_security_audit(ROOT_DIR)
        self.assertEqual(rep["status"], "PASS", msg=json.dumps(rep["findings"], ensure_ascii=False))
        self.assertEqual(rep["severityCounts"]["CRITICAL"], 0)
        self.assertEqual(rep["severityCounts"]["HIGH"], 0)


class TestAutonomousResearchLab(unittest.TestCase):
    def test_research_window_blocks_intraday_and_allows_offhours_weekend_holiday(self):
        from datetime import datetime, timedelta, timezone
        import autonomous_research_lab as arl

        kst = timezone(timedelta(hours=9))
        # Regular trading Monday 10:30 KST -> HARD BLOCKED
        intraday = datetime(2026, 12, 28, 10, 30, tzinfo=kst)
        ok, mode, _ = qec.get_research_window_status(intraday)
        self.assertFalse(ok)
        self.assertEqual(mode, "MARKET_HOURS_BLOCKED")
        blocked_res = arl.run_research_session(now_kst=intraday, rounds=1, save_state=False)
        self.assertFalse(blocked_res["ran"])
        self.assertEqual(blocked_res["windowMode"], "MARKET_HOURS_BLOCKED")

        # Regular trading Monday 16:00 KST -> ALLOWED (AFTER_HOURS)
        ok_ah, mode_ah, _ = qec.get_research_window_status(datetime(2026, 12, 28, 16, 0, tzinfo=kst))
        self.assertTrue(ok_ah)
        self.assertEqual(mode_ah, "AFTER_HOURS")

        # Saturday 11:00 KST -> ALLOWED (WEEKEND)
        ok_wk, mode_wk, _ = qec.get_research_window_status(datetime(2026, 12, 26, 11, 0, tzinfo=kst))
        self.assertTrue(ok_wk)
        self.assertEqual(mode_wk, "WEEKEND")

        # Christmas KRX Holiday 11:00 KST -> ALLOWED (KRX_HOLIDAY)
        ok_hol, mode_hol, _ = qec.get_research_window_status(datetime(2026, 12, 25, 11, 0, tzinfo=kst))
        self.assertTrue(ok_hol)
        self.assertEqual(mode_hol, "KRX_HOLIDAY")

    def test_walkforward_exit_backtest_and_closed_loop_session(self):
        from datetime import datetime, timedelta, timezone
        import autonomous_research_lab as arl

        stocks = arl.load_historical_stocks()
        if len(stocks) < 30:
            self.skipTest("historical 52w dataset unavailable")
        tr, oos = arl.backtest_exit_policy_walkforward(stocks, arl.DEFAULT_EXIT_POLICY)
        self.assertGreaterEqual(tr["trades"], 20)
        self.assertGreaterEqual(oos["trades"], 20)

        kst = timezone(timedelta(hours=9))
        res = arl.run_research_session(now_kst=datetime(2026, 12, 26, 11, 0, tzinfo=kst), rounds=1, save_state=False)
        self.assertTrue(res["ran"])
        self.assertEqual(res["windowMode"], "WEEKEND")
        self.assertGreaterEqual(res["state"]["stats"]["totalExperiments"], 2)


class TestRankingAndReport(unittest.TestCase):
    FILING = {"valueGrowthScore": 70, "valueGrowthParts": {"growth": 80, "value": 60, "quality": 40, "operatingMarginPct": 9}}

    @staticmethod
    def row(code, **changes):
        return {"code": code, "name": code, "flow": {"recent5dDualIntensity": 0}, "ma20ReclaimPct": 0, "ret5dPct": 0,
                "pctFromT0": 10, **changes}

    def test_ranking_never_scores_missing_or_loss_making_companies(self):
        import stock_ranker as sr

        loss = {"valueGrowthScore": 50, "valueGrowthParts": {**self.FILING["valueGrowthParts"], "operatingMarginPct": -1}}
        rows = [self.row("A"), self.row("B", flow={"recent5dDualIntensity": 10}), self.row("C"), self.row("D"), self.row("E", flow=None)]
        out = sr.rank(rows, {"A": self.FILING, "B": self.FILING, "C": loss, "E": self.FILING})
        self.assertEqual([out[c]["rank"] for c in "ABCDE"], [2, 1, None, None, None])
        # growth 80*.30 + value 60*.25 + quality 40*.15 + flow 50*.15 + rebound 65*.15
        self.assertEqual(out["A"]["score"], 62.2)
        self.assertEqual(out["C"]["reason"], "영업적자")

    def test_backtest_uses_only_filings_already_due_and_enters_after_the_signal(self):
        import backtest as bt

        self.assertEqual([bt.filed_year(d) for d in ("2026.03.31", "2026.04.01", "2026.12.28")], [2024, 2025, 2025])
        rows = [{"d": f"d{i:03d}", "c": 100.0, "v": 10, "fq": 1, "iq": 0} for i in range(131)]
        rows[76]["v"] = 0       # first session after the signal is halted
        rows[77]["c"] = 110.0   # real entry
        rows[127]["c"] = 121.0  # 50 sessions later
        stock = {"code": "1", "t0Pos": 65, "rows": rows}
        index = {r["d"]: 100.0 for r in rows}
        event = bt.observe(stock, index, 10, 50)
        self.assertEqual((event["date"], event["net"]), ("d075", 9.65))
        for r in rows[76:]:
            r.update(c=r["c"] * 3, fq=999)
        self.assertEqual(bt.observe(stock, index, 10, 50)["parts"], event["parts"])

    def test_backtest_finds_a_real_edge_and_rejects_noise(self):
        import random
        import backtest as bt

        cfg = {"min_month_events": 10, "top_pct": 20, "random_draws": 1000}

        def events(edge, seed):
            rng = random.Random(seed)
            out = []
            for i in range(400):
                score = rng.uniform(0, 100)
                net = rng.gauss(0, 20) + edge * (score - 50) / 50
                out.append({"code": str(i), "date": f"2026.{i % 10 + 1:02d}.01", "net": net, "alpha": net, "parts": {"flow": score}})
            return out

        real = bt.compare(events(15, 1), {"flow": 1.0}, cfg)
        self.assertEqual((real["status"], real["trades"]), ("무작위보다 우위", 80))
        noise = [bt.compare(events(0, seed), {"flow": 1.0}, cfg, tests=3)["status"] for seed in range(40)]
        self.assertLessEqual(noise.count("무작위보다 우위"), 3)

    def test_dart_fetch_is_paced_and_keeps_reports_when_dart_stops(self):
        import time
        from unittest.mock import patch
        import backtest as bt

        events = [{"code": f"{i:06d}", "date": "2026.05.01"} for i in range(30)]
        calls = []

        def statements(session, params, corp_code, fs_div):
            calls.append(time.monotonic())
            if fail and len(calls) > 10:
                raise RuntimeError("DART error 020")
            return [{"account_nm": "매출액", "thstrm_amount": corp_code}]

        with patch.object(bt.dart, "_corporations", return_value={e["code"]: str(int(e["code"]) + 1) for e in events}), \
                patch.object(bt.dart, "_statements", side_effect=statements), \
                patch.object(bt.dart, "MIN_INTERVAL_SEC", 0.01), patch.object(bt.log, "warning") as warning:
            fail, accounts = True, {}
            bt.collect_fundamentals(events, "k", accounts)
            self.assertEqual(len(accounts), 10)
            self.assertLess(len(calls), 30)
            warning.assert_called_once()
            with patch.object(bt, "DART_BUDGET_SEC", 1e-9):
                self.assertEqual(bt.collect_fundamentals(events, "k", accounts), 20)

            fail = False
            calls.clear()
            self.assertEqual(bt.collect_fundamentals(events, "k", accounts), 0)
        self.assertEqual(len(calls), 20)  # only what was missing
        self.assertGreaterEqual(max(calls) - min(calls), 0.01 * 18)
        self.assertEqual({k: v["revenue"] for k, v in accounts.items()}, {f"{i:06d}:2025": float(i + 1) for i in range(30)})

    def test_investor_flow_has_no_missing_sessions(self):
        import re
        from datetime import date, timedelta
        from unittest.mock import patch
        import collect_52w_history as hist
        import low52_watchlist_tracker as watch
        import match_t0_similarity as t0
        import naver_deep_flow_crawler as deep
        import naver_market
        import signal_ledger_tracker as ledger

        now = datetime(2026, 12, 28, 21, 0, tzinfo=kat.KST)
        days = [date(2026, 12, 28) - timedelta(days=i) for i in range(500)]
        sessions = [d.strftime("%Y%m%d") for d in days if d.weekday() < 5 and d != date(2026, 12, 25)]

        def naver(url, **_):
            # Observed behaviour: the date snaps to the last session and that session is left out.
            size = int(re.search(r"pageSize=(\d+)", url).group(1))
            before = re.search(r"bizdate=(\d+)", url)
            known = sessions if not before else [d for d in sessions if d <= before.group(1)][1:]
            return [{"bizdate": d, "closePrice": "100", "accumulatedTradingVolume": "10", "organPureBuyQuant": "1",
                     "foreignerPureBuyQuant": "1", "fluctuationsRatio": "0"} for d in known[:size]]

        def dotted(d8):
            return f"{d8[:4]}.{d8[4:6]}.{d8[6:]}"

        def trend_before(end_d8):
            return naver_market.trend_before(end_d8, now.date())

        with patch.object(hist, "trend_before", trend_before), patch.object(watch, "trend_before", trend_before), \
                patch.object(hist, "fetch_json_api", lambda u, **k: (naver(u), "")), \
                patch.object(watch, "fetch_json_api", lambda u, **k: (naver(u), "")), \
                patch.object(deep, "fetch_json_api", lambda u, **k: (naver(u), "")), \
                patch.object(t0, "fetch_api_json", naver):
            for newest in (0, 1, 8, 60):
                window = [dotted(d) for d in sessions[newest:newest + 131]]
                for module in (hist, watch):
                    flows, _ = module.fetch_flows_mobile_window("1", window[-1], window[0])
                    self.assertEqual(sorted(flows, reverse=True), window, (module.__name__, newest))
            chron, _ = deep.fetch_stock_daily_flows_mobile("1", 130, now)
            self.assertEqual([r["date"] for r in chron][::-1][:130], [dotted(d) for d in sessions[:130]])
            rows = t0.fetch_stock_trend_window("1", dotted(sessions[100]), now)
            self.assertEqual(sorted(rows, reverse=True)[:101], [dotted(d) for d in sessions[:101]])
            # Before the close the unfinished session is not used.
            rows = t0.fetch_stock_trend_window("1", dotted(sessions[10]), now.replace(hour=11))
            self.assertEqual(max(rows), dotted(sessions[1]))
        response = unittest.mock.Mock()
        response.json.return_value = naver("pageSize=10")
        with patch.object(ledger, "http_get", return_value=response) as get:
            ledger.fetch_latest_stock_snapshot("000001", now)
        self.assertNotIn("bizdate", get.call_args.args[0])

    def test_late_backup_update_runs_only_when_tonight_is_missing(self):
        from daily_update_done import is_done

        late = datetime(2026, 12, 29, 4, 10, tzinfo=kat.KST)

        def done(stamp, dates=("20261228",) * 10, track=None):
            flow = {"updatedAt": stamp, "stocks": [{"priceDate": d} for d in dates]}
            return is_done({"latestFlowUpdatedAt": track or stamp}, flow, late)

        self.assertTrue(done("2026-12-28 20:41:00 KST"))
        self.assertTrue(done("2026-12-28 20:41:00 KST", ("20261228",) * 9 + (None,)))
        self.assertFalse(done("2026-12-28 20:41:00 KST", ("20261224",) * 10))  # Naver still served the day before
        self.assertFalse(done("2026-12-28 20:41:00 KST", ("20261228",) * 8 + ("20261224",) * 2))
        self.assertFalse(done("2026-12-28 20:41:00 KST", track="2026-12-24 21:33:00 KST"))  # Track A was not rebuilt
        self.assertFalse(done("2026-12-28 17:00:00 KST"))  # flows were not final yet
        self.assertFalse(done("2026-12-24 21:33:00 KST", ("20261224",) * 10))
        self.assertFalse(done("2026-12-28 20:41:00 KST", ()))
        self.assertFalse(is_done({}, {}, late))

    def test_kis_login_retries_connect_timeouts_but_orders_do_not(self):
        import requests
        from unittest.mock import Mock, patch

        timeout = requests.exceptions.ConnectTimeout("down")
        ok = Mock(json=Mock(return_value={"access_token": "t"}))
        client = kat.KISClient("k", "s", "1", "01", env="VTS")
        with patch.object(kat.time, "sleep"), patch("builtins.print"):
            client.sess = Mock(post=Mock(side_effect=[timeout] * (kat.CONNECT_ATTEMPTS - 1) + [ok]))
            self.assertEqual(client.authenticate(), "t")
            client.sess = Mock(post=Mock(side_effect=timeout))
            with self.assertRaises(requests.exceptions.ConnectTimeout):
                client.authenticate()
            self.assertEqual(client.sess.post.call_count, kat.CONNECT_ATTEMPTS)

            client.sess = Mock(post=Mock(side_effect=timeout))
            with patch.object(client, "get_hashkey", return_value=""):
                self.assertFalse(client.place_cash_order("sell", "000001", 1, order_type="01")["ok"])
            self.assertEqual(client.sess.post.call_count, 1)

    def test_unreachable_kis_moves_to_another_server_without_orders(self):
        import contextlib
        import io
        import tempfile
        from unittest.mock import Mock, patch
        import requests

        timeout = requests.exceptions.ConnectTimeout("down")

        def run(error, retry_left="true", hour=10, trigger="scheduled"):
            now = datetime(2026, 12, 29, hour, 0, tzinfo=kat.KST)

            class Clock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return now

            with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
                out = os.path.join(d, "out")
                env = {"KIS_APP_KEY": "k", "KIS_APP_SECRET": "s", "KIS_ACCOUNT_NO": "12345678-01", "KIS_ENV": "VTS",
                       "KIS_DRY_RUN": "false", "KIS_MODE": "full", "KIS_RETRY_LEFT": retry_left, "GITHUB_OUTPUT": out,
                       "TELEGRAM_NOTIFY_ALWAYS": "true", "KIS_TRIGGER": trigger}
                order, telegram = Mock(), Mock(return_value=True)
                stack.enter_context(patch.dict(os.environ, env))
                stack.enter_context(patch.object(kat.KISClient, "authenticate", side_effect=error))
                stack.enter_context(patch.object(kat.KISClient, "place_cash_order", order))
                for name, value in (("KIS_LEDGER_JSON", os.path.join(d, "kis.json")), ("SIM_JSON", os.path.join(d, "sim.json")),
                                    ("datetime", Clock), ("load_env", lambda: None), ("send_telegram", telegram)):
                    stack.enter_context(patch.object(kat, name, value))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                kat.main()
                order.assert_not_called()
                asked = os.path.exists(out) and open(out, encoding="utf-8").read() == "unreachable=true\n"
                if asked:
                    telegram.assert_not_called()  # the next server reports
                return asked, any("연결 실패" in c.args[0] for c in telegram.call_args_list)

        self.assertEqual(run(timeout), (True, False))
        self.assertEqual(run(timeout, retry_left=""), (False, True))  # last server: tell the user
        self.assertEqual(run(timeout, hour=20), (False, False))  # a late backup run after the close: no alarm
        self.assertEqual(run(timeout, hour=20, trigger="manual"), (False, True))
        self.assertEqual(run(RuntimeError("bad key"), hour=20), (False, True))
        self.assertEqual(run(RuntimeError("bad key")), (False, True))  # another server would not help

    def test_external_scheduler_cannot_change_the_dry_run_default(self):
        with open(os.path.join(ROOT_DIR, ".github", "workflows", "kis_paper_trader.yml"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("!inputs.scheduled && format('{0}', inputs.dry_run) || vars.KIS_DRY_RUN || 'true'", text)
        self.assertIn("KIS_ENV: ${{ vars.KIS_ENV || 'VTS' }}", text)
        self.assertIn("ref: ${{ github.ref_name }}", text)

    def test_backtest_refuses_hindsight_samples(self):
        import gzip
        import json
        import tempfile
        from unittest.mock import patch
        import backtest as bt

        with tempfile.TemporaryDirectory() as d:
            raw, out = os.path.join(d, "raw.gz"), os.path.join(d, "out.json")
            with gzip.open(raw, "wt") as f:
                json.dump({"targetVersion": "t0_forward_60d_v2", "stocks": []}, f)
            with patch.object(bt, "OUT_RAW_GZ", raw), patch.object(bt, "OUT_REPORT", out), patch.object(bt.log, "warning"):
                bt.main()
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "needs_new_data")

    def test_report_escapes_text_and_flags_stale_data(self):
        import daily_report as dr
        import stock_ranker as sr

        row = self.row("1", name="<b>A|B", tier="B_PRICE_READY", actionScore=50, riskBlocked=False, currClose=1000)
        stamp = "2026-12-24 23:00:00 KST"
        growth = {"aligned": True, "trackUpdatedAt": stamp, "items": {"1": {"weighted": sr.rank([row], {"1": self.FILING})["1"]}}}
        report = dr.build({"updatedAt": stamp, "items": [row]}, growth, {}, {}, {"alerts": ["STALE: data/x.json"]},
                          datetime(2026, 12, 28, 9, 0, tzinfo=kat.KST))
        self.assertEqual(report["warnings"], ["STALE: data/x.json"])
        self.assertNotIn("<b>", dr.to_html(report, "now"))
        self.assertIn("&lt;b&gt;A|B", dr.to_html(report, "now"))
        self.assertIn("A\\|B", dr.to_markdown(report, "now"))
        self.assertIn("STALE: data/x.json", dr.to_telegram(report))
        self.assertIn("아직 못 함", dr.to_telegram(report))
        # A ranking built from other candidates must not be shown as today's.
        growth["trackUpdatedAt"] = "2026-12-23 23:00:00 KST"
        self.assertEqual(dr.build({"updatedAt": stamp, "items": [row]}, growth, {}, {}, {})["top"], [])
        empty = dr.build({}, {}, {}, {}, {})
        self.assertEqual(empty["top"], [])
        self.assertIn("오래됨", empty["warnings"][0])

    def test_telegram_failure_never_logs_the_token(self):
        import requests
        from unittest.mock import patch
        import quant_common as qc

        qc._failures.clear()
        self.addCleanup(qc._failures.clear)
        error = requests.ConnectionError("https://api.telegram.org/botTOKEN123/sendMessage")
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "TOKEN123", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(qc.requests, "post", side_effect=error), self.assertLogs("stocklist.common", "WARNING") as logs:
            self.assertFalse(qc.send_telegram("hi"))
        self.assertNotIn("TOKEN123", "".join(logs.output))

    def test_research_ranking_is_not_wired_to_orders(self):
        for name in ("kis_auto_trader", "match_t0_similarity", "evolve_quant_loop"):
            with open(os.path.join(ROOT_DIR, "scripts", f"{name}.py"), encoding="utf-8") as f:
                text = f.read()
            for source in ("stock_ranker", "backtest_report", "growth_research", "daily_report", "riser_lows", "trader_rule_study", "quality_lowvol_study", "market_trend_study"):
                self.assertNotIn(source, text, name)


class TestRiserLows(unittest.TestCase):
    CONFIRM = 5

    @staticmethod
    def series(close, volume=1_000_000):
        import riser_lows_study as rs

        close = [float(c) for c in close]
        first = datetime(2024, 1, 1)
        dates = [(first + timedelta(days=i)).strftime("%Y%m%d") for i in range(len(close))]
        return rs.Series(dates, close, [c * 1.01 for c in close], [c * 0.99 for c in close], [volume] * len(close))

    def test_low_uses_only_prices_known_on_the_signal_day(self):
        import riser_lows_study as rs

        falling = [2000 - i for i in range(230)]  # low of 1771 at index 229
        s = self.series(falling + [1800] * 80)
        self.assertEqual(rs.find_lows(s, self.CONFIRM), [(229, 234)])
        index = {d: 100.0 for d in s.d}
        known = rs.features(s, 229, 234, index)
        # A later crash or rally must change neither the signal nor what was measured.
        for later in (100, 9000):
            other = self.series(falling + [1800] * 5 + [later] * 75)
            self.assertEqual(rs.find_lows(other, self.CONFIRM)[0], (229, 234))
            self.assertEqual(rs.features(other, 229, 234, index), known)
        # A low that breaks within the waiting time never becomes a signal.
        self.assertEqual(rs.find_lows(self.series(falling + [1800, 1800, 1700] + [1800] * 77), self.CONFIRM)[0][0], 232)
        self.assertEqual(rs.find_lows(self.series(range(1000, 1300)), self.CONFIRM), [])

    def test_entry_is_after_the_signal_and_result_after_sixty_sessions(self):
        import riser_lows_study as rs

        close = [2000 - i for i in range(230)] + [1800] * 5 + [2000] + [2100] * 59 + [2200] + [9000] * 5
        s = self.series(close)
        event, = rs.past_events("000001", s, {d: 100.0 for d in s.d}, self.CONFIRM, 0)
        self.assertAlmostEqual(event["net"], 10 - 0.35, delta=0.2)  # 2000 to 2200 after costs
        self.assertEqual(event["exit"], s.d[295])
        self.assertEqual(rs.past_events("000001", self.series(close[:290]), {d: 100.0 for d in s.d[:290]}, self.CONFIRM, 0), [])

    def test_halted_and_delisted_stocks_stay_in_the_sample(self):
        import riser_lows_study as rs

        start = [2000 - i for i in range(230)] + [1800] * 5 + [2000]  # bought at 2000 on session 235, due on 295
        index = {d: 100.0 for d in self.series(range(1, 321)).d}

        def result(close, halted=()):
            s = self.series(close)
            s.v[list(halted)] = 0
            return rs.past_events("000001", s, index, self.CONFIRM, 0)

        # Halted on the due day: sold at the first traded close afterwards, not at the frozen price.
        event, = result(start + [1900] * 64 + [500] * 20, halted=range(290, 300))
        self.assertAlmostEqual(event["net"], -75.35, delta=0.2)
        self.assertEqual((event["exit"], event["settled"]), (self.series(range(1, 321)).d[300], False))
        # Delisted after 30 sessions: settled at the last traded price instead of leaving the sample.
        event, = result(start + [1900] * 28 + [100])
        self.assertAlmostEqual(event["net"], -95.35, delta=0.2)
        self.assertEqual((event["exit"], event["settled"]), (self.series(range(1, 321)).d[295], True))

    def test_new_high_counts_only_finished_holding_periods(self):
        import riser_lows_study as rs

        start = [2000 - i for i in range(230)] + [1800] * 5 + [1810]
        index = {d: 100.0 for d in self.series(range(1, 321)).d}
        events = lambda tail, idx=index: rs.past_events("000001", self.series(start + tail), idx, self.CONFIRM, 0)  # noqa: E731
        self.assertTrue(events([2500] + [1700] * 80)[0]["newHigh"])
        self.assertFalse(events([1900] * 60 + [2500] * 20)[0]["newHigh"])  # reached only after the period
        # Already broken out, but the period is still running: not counted.
        s = self.series(start + [2500] * 40)
        self.assertEqual(rs.past_events("000001", s, {d: 100.0 for d in s.d}, self.CONFIRM, 0), [])

    def test_holdout_lows_never_reach_the_study(self):
        import riser_lows_study as rs

        found, events = self.study(link=12)
        self.assertEqual([rs.is_open(d) for d in ("2022.12.31", "2023.01.01", "20230401", "2024.09.30", "20241001")], [True, False, False, False, True])
        early = [{**e, "date": day, "net": 9999.0, "alpha": 9999.0} for e in events[:50] for day in ("2023.01.02", "2024.09.30")]
        again = rs.study(events + early, {}, {}, "value", {})
        self.assertEqual((again["events"], again["from"], again["model"]), (found["events"], found["from"], found["model"]))

    def rebound(self, after=()):
        """A stock that falls for a year, turns, and is back above its 20-day average on rising volume."""
        import numpy as np
        from riser_lows_study import Series

        close = np.concatenate([np.linspace(2000, 1000, 260), 1000 * 1.004 ** np.arange(1, 21), after])
        close[:260] *= 1 + 0.01 * np.sin(np.arange(260) * 2.0)
        close[20:260][::7] *= 1.01
        days, d = [], datetime(2021, 1, 4)
        while len(days) < len(close):
            if d.weekday() < 5:
                days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
        volume = np.where(np.arange(len(close)) < 260, 2e6, 4e6)
        return Series(days, close, close * 1.01, close * 0.99, volume)

    def test_trading_rule_study_uses_the_live_rule_and_nothing_later(self):
        import trader_rule_study as ts

        s = self.rebound()
        found = ts.price_days(s)
        self.assertTrue([x for x in found if x["buy"]])
        crash = self.rebound(after=[300.0] * 40)
        self.assertEqual([x for x in ts.price_days(crash) if x["t"] < len(s.c)], found)
        first = ts.first_days(found, lambda x: x["buy"])
        self.assertEqual(len(first), 1)
        x = first[0]
        flow = lambda recent: {d: [4_000_000, recent if i > x["t"] - 5 else 0, 0] for i, d in enumerate(s.d)}
        self.assertTrue(ts.passes_rule(s, x, flow(400_000)))
        self.assertFalse(ts.passes_rule(s, x, flow(-400_000)))
        self.assertIsNone(ts.passes_rule(s, x, {}))  # no investor data is not the same as a failed rule
        s.d = [d.replace("2021", "2023").replace("2022", "2024") for d in s.d]
        self.assertEqual([d for y in ts.price_days(s) if not ts.is_open(d := s.d[y["t"]])], [])

    def test_trading_rule_study_sells_like_the_trader(self):
        import trader_rule_study as ts

        entry = len(self.rebound().c) - 1
        price = float(self.rebound().c[entry])
        fall = self.rebound(after=[price * 0.98, price * 0.92, price * 3])
        self.assertAlmostEqual(ts.live_exit(fall, entry, 1.0), -8.35, places=1)  # stop loss at the close, never the later rise
        rise = self.rebound(after=[price * 1.13, price * 1.0])
        # 35% sold at +13%, the rest at the breakeven stop.
        self.assertAlmostEqual(ts.live_exit(rise, entry, 1.0), 0.35 * 13 - 0.35, places=1)

    def test_trading_rule_study_verdict_needs_both_periods(self):
        import numpy as np
        import trader_rule_study as ts

        rng = np.random.default_rng(0)
        days = [f"{y}{m:02d}15" for y in (2021, 2022, 2025, 2026) for m in range(1, 13)]
        make = lambda edge: [{"day": d, "net": 1 + edge(d) + float(rng.normal()), "market": 0.0, "delisted": False, "gap20": float(g), "gap60": 0.0}
                             for d in days for g in range(20)]
        self.assertEqual(ts.judge(make(lambda d: 2))["status"], "우위 있음")
        self.assertEqual(ts.judge(make(lambda d: 9 if d < "2023" else -2))["status"], "우위 확인 안 됨")
        self.assertEqual(ts.judge(make(lambda d: -1))["status"], "우위 확인 안 됨")
        rows = make(lambda d: 0)
        self.assertEqual(ts.gap_effect(rows, "gap20", ts.GAP20_BINS)["status"], "관계 확인 안 됨")
        for e in rows:
            e["net"] -= 0.3 * e["gap20"]
        self.assertEqual(ts.gap_effect(rows, "gap20", ts.GAP20_BINS)["status"], "낮을수록 좋음")

    def test_lows_left_out_of_the_comparison_are_counted_with_their_returns(self):
        import riser_lows_study as rs

        found, events = self.study(link=12)
        value = found["variants"]["value"]
        self.assertEqual((value["periods"]["late"]["trades"], value["periods"]["early"]["trades"]), (value["trades"], 0))
        self.assertEqual(list(found["leftOut"]), ["비교됨"])
        # A delisted company without accounts must show up with its loss, not vanish.
        lost = [e for e in events if "pattern" in e["parts"]][-1]
        lost.update(net=-90.0, delisted=True, left="재무 자료 없음")
        lost["parts"].pop("value")
        self.assertEqual(rs.left_out(events)["재무 자료 없음"], {"count": 1, "delisted": 1, "avgNetPct": -90.0})

    def events(self, link):
        """Random lows over 20 months. `link` makes deep falls recover better."""
        import numpy as np
        import riser_lows_study as rs

        rng, out = np.random.default_rng(1), []
        for month in range(20):
            for i in range(60):
                day = datetime(2025, 1, 1) + timedelta(days=30 * month + i % 28)
                f = {k: float(v) for k, v in zip(rs.FEATURES, rng.normal(size=len(rs.FEATURES)))}
                net = float(rng.normal() * 15 - link * f["drop60"])
                out.append({"code": f"{month:02d}{i:04d}", "date": day.strftime("%Y.%m.%d"), "close": 1000.0, "net": net, "alpha": net,
                            "exit": (day + timedelta(days=90)).strftime("%Y%m%d"), "newHigh": net > 20, "toHigh": 50.0, "settled": False, "features": f, "parts": {}})
        return out

    def study(self, link, quarter_link=0):
        import numpy as np
        import riser_lows_study as rs

        events, rng, quarters = self.events(link), np.random.default_rng(3), {}
        for e in events:  # `quarter_link` makes better quarterly earnings pay off
            change = float(rng.normal() * 4)
            quarters[f"{e['code']}:{e['date']}"] = {"change": change}
            e["net"] += quarter_link * change
            e["alpha"] += quarter_link * change
        filed = {"revenue": 120.0, "revenuePrev": 100.0, "operatingIncome": 12.0, "operatingIncomePrev": 10.0,
                 "equity": 100.0, "liabilities": 50.0}
        accounts = {f"{e['code']}:{y}": filed for e in events for y in range(2022, 2027)}
        return rs.study(events, accounts, {e["code"]: {"price": 1000, "marketValue": 1e-6} for e in events}, "value", quarters), events

    def test_study_finds_a_real_difference_and_rejects_noise(self):
        real, events = self.study(link=12)
        self.assertEqual(real["features"][0]["key"], "drop60")
        self.assertTrue(real["features"][0]["stable"])
        self.assertEqual(real["variants"]["pattern"]["status"], "무작위보다 우위")
        self.assertIn(real["proposal"], ("pattern", "blend"))
        # The first months have no finished results to learn from.
        self.assertNotIn("pattern", events[0]["parts"])

        noise, _ = self.study(link=0)
        self.assertEqual({v["status"] for v in noise["variants"].values()}, {"우위 확인 안 됨"})
        self.assertIsNone(noise["proposal"])

    def test_study_judges_the_quarterly_method_on_its_own(self):
        found, _ = self.study(link=0, quarter_link=3)
        self.assertEqual(found["variants"]["quarter"]["status"], "무작위보다 우위")
        self.assertEqual(found["variants"]["value"]["status"], "우위 확인 안 됨")
        self.assertEqual(found["proposal"], "quarter")
        trait = next(f for f in found["features"] if f["key"] == "quarter")
        self.assertTrue(trait["stable"] and trait["riser"] > trait["other"])

    def test_quarter_is_used_only_after_its_deadline(self):
        import riser_lows_study as rs

        for day, due in (("2026.03.31", (2025, "11014")), ("2026.04.01", (2025, "11011")), ("2026.05.19", (2025, "11011")),
                         ("2026.05.20", (2026, "11013")), ("2026.08.19", (2026, "11013")), ("2026.08.20", (2026, "11012")),
                         ("2026.11.19", (2026, "11012")), ("2026.11.20", (2026, "11014")), ("2027.01.04", (2026, "11014"))):
            self.assertEqual(rs.quarter_due(day), due, day)

    @staticmethod
    def filed(code, scope, end, sales, op):
        keys = ("thstrm_amount", "frmtrm_amount", "thstrm_add_amount", "frmtrm_add_amount")
        return [{"stock_code": code, "fs_div": scope, "account_nm": name, "currency": "KRW", "thstrm_dt": f"2025.01.01 ~ {end}",
                 **{k: str(v) for k, v in zip(keys, values) if v is not None}} for name, values in (("매출액", sales), ("영업이익", op))]

    def test_quarter_change_compares_equal_periods(self):
        import riser_lows as rl
        import riser_lows_study as rs

        def change(report, end, sales, op, third=None):
            return rs.quarter_change(2025, report, rs.period_accounts(self.filed("A", "CFS", end, sales, op), end), third)

        # Three months are compared with three months, not with the year to date.
        q3 = change("11014", "2025.09.30", (100, 80, 300, 240), (12, 8, 30, 24))
        self.assertEqual((q3["op"], q3["opPrev"], q3["change"], rl.quarter_text(q3)), (12, 8, 5.0, "+50%"))
        # When one side lacks three-month figures, both sides use the year to date.
        self.assertEqual(change("11014", "2025.09.30", (100, 80, 300, 240), (12, None, 30, 24))["op"], 30)
        # Fourth quarter = the year minus nine months, and it needs the third-quarter report.
        third = rs.period_accounts(self.filed("A", "CFS", "2025.09.30", (100, 80, 300, 240), (12, 8, 30, 24)), "2025.09.30")
        q4 = change("11011", "2025.12.31", (420, 340), (28, 40), third)
        self.assertEqual((q4["op"], q4["opPrev"], q4["change"], rl.quarter_text(q4)), (-2, 16, -18.0, "적자 전환"))
        self.assertIsNone(change("11011", "2025.12.31", (420, 340), (28, 40)))
        # A report for another period end belongs to a different fiscal year and may not have been public yet.
        self.assertIsNone(rs.period_accounts(self.filed("A", "CFS", "2025.12.31", (1, 1), (1, 1)), "2025.09.30"))
        self.assertEqual(rl.quarter_text({"op": 1, "opPrev": -1}), "흑자 전환")
        self.assertEqual((rs.quarter_score(0), rs.quarter_score(5) > 85, rs.quarter_score(-50) < 1), (50, True, True))

    def reports(self, folder=None):
        import riser_lows_study as rs

        if folder is None:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            folder = temp.name
        return rs.Reports(os.path.join(folder, "reports.json"), "key", retry_days=1)

    def test_interrupted_dart_run_continues_where_it_stopped(self):
        from unittest.mock import patch
        import riser_lows_study as rs

        codes = [f"{i:06d}" for i in range(1, 6)]
        wanted, seen = {(2025, "11011"): codes}, []

        def statements(session, params, corp_code, broken=()):
            seen.append(corp_code)
            if corp_code in broken:
                raise RuntimeError("DART request failed")
            return [] if corp_code == "000003" else self.filed(corp_code, "CFS", "2025.12.31", (100, 80), (12, 8))

        with tempfile.TemporaryDirectory() as d, patch.object(rs, "DART_BATCH", 1), patch.object(rs.dart, "WORKERS", 1), \
                patch.object(rs.dart, "_corporations", return_value={c: c for c in codes}) as listing:
            with patch.object(rs.dart, "_statements", side_effect=lambda *a, **k: statements(*a, **k, broken=("000004",))), self.assertRaises(RuntimeError):
                self.reports(d).fetch(wanted, 60)
            with patch.object(rs.dart, "_statements", side_effect=statements):
                self.assertEqual(self.reports(d).fetch(wanted, -1), 2)  # no time left: nothing is asked
                seen.clear()
                again = self.reports(d)
                self.assertEqual(again.fetch(wanted, 60), 0)
                self.assertEqual(seen, ["000004", "000005"])  # finished requests, even empty ones, are not repeated
                self.assertEqual(again.annual("000001", 2025)["revenue"], 100)
                again.today = "2099-01-01"
                seen.clear()
                again.fetch(wanted, 60)
                self.assertEqual(seen, ["000003"])  # a report that was missing is looked for again later
            self.assertEqual(listing.call_count, 2)

    def test_dart_time_limit_never_ranks_a_partial_or_outdated_set(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import riser_lows as rl
        import riser_lows_study as rs

        codes, clock, asked = [f"{i:06d}" for i in range(1, 5)], [0.0], []

        def statements(session, params, corp_code):
            clock[0] += 100
            asked.append((params["bsns_year"], params["reprt_code"], corp_code))
            if corp_code == "000001" and params["bsns_year"] == 2025 and params["reprt_code"] == "11011":
                return []  # not filed yet
            end = f"{params['bsns_year']}.{rs.QUARTER_ENDS[params['reprt_code']]}"
            return self.filed(corp_code, "CFS", end, (100, 80, 300, 240), (12, 8, 30, 24)) + [
                {"stock_code": corp_code, "fs_div": "CFS", "account_nm": n, "thstrm_amount": "50"} for n in ("자본총계", "부채총계")]

        def run(annual, quarter, limit):
            clock[0] = 0.0
            asked.clear()
            timer = SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: None)
            with tempfile.TemporaryDirectory() as d, patch.object(rl, "FILINGS", os.path.join(d, "r.json")), \
                    patch.multiple(rl, ANNUAL_BUDGET_SEC=annual, QUARTER_BUDGET_SEC=quarter, time=timer), \
                    patch.object(rl, "load_config", return_value={"collection": {"max_failure_pct": limit}}), \
                    patch.multiple(rs, DART_BATCH=1, time=timer), patch.object(rs.dart, "WORKERS", 1), \
                    patch.object(rs.dart, "_corporations", return_value={c: c for c in codes}), \
                    patch.object(rs.dart, "_statements", side_effect=statements):
                return rl.filings_for(codes, {c: {"marketValue": 1} for c in codes}, "2026-12-28", "key", need_quarter=False)

        # Two of four quarters arrive in time: none may be ranked, because the order of arrival is not chance.
        _, quarters = run(annual=9999, quarter=150, limit=0)
        self.assertEqual(set(quarters.values()), {None})
        # Two of four annual reports arrive: the others are unknown, not last year's.
        filings, _ = run(annual=150, quarter=9999, limit=100)
        self.assertEqual([c for c in codes if filings[c]["valueGrowthScore"] is not None], ["000002"])
        self.assertNotIn(2024, [y for y, _, c in asked if c in ("000003", "000004")])
        with self.assertRaises(SystemExit):
            run(annual=150, quarter=9999, limit=5)
        # With time, only the company without a report uses the year before.
        filings, _ = run(annual=9999, quarter=9999, limit=0)
        self.assertTrue(all(f["valueGrowthScore"] is not None for f in filings.values()))
        self.assertEqual([c for y, _, c in asked if y == 2024], ["000001"])
        with self.assertRaises(SystemExit):
            rl.filings_for(codes, {}, "2026-12-28", "", need_quarter=False)

    def test_slow_dart_drops_only_the_quarter_unless_it_ranks(self):
        from unittest.mock import patch
        import riser_lows as rl
        import riser_lows_study as rs

        def statements(session, params, corp_code):
            return self.filed("000001", "CFS", "2025.12.31", (100, 80), (12, 8)) + [
                {"stock_code": "000001", "fs_div": "CFS", "account_nm": n, "thstrm_amount": "50"} for n in ("자본총계", "부채총계")]

        market = {"000001": {"marketValue": 1}}
        with tempfile.TemporaryDirectory() as d, patch.object(rl, "FILINGS", os.path.join(d, "r.json")), patch.object(rl, "QUARTER_BUDGET_SEC", -1), \
                patch.object(rs.dart, "_corporations", return_value={"000001": "A"}), patch.object(rs.dart, "_statements", side_effect=statements):
            filings, quarters = rl.filings_for(["000001"], market, "2026-12-28", "key", need_quarter=False)
            self.assertIsNotNone(filings["000001"]["valueGrowthScore"])
            self.assertEqual(quarters, {"000001": None})
            with self.assertRaises(SystemExit):
                rl.filings_for(["000001"], market, "2026-12-28", "key", need_quarter=True)
        with tempfile.TemporaryDirectory() as d, patch.object(rl, "FILINGS", os.path.join(d, "r.json")), patch.object(rl, "ANNUAL_BUDGET_SEC", -1), \
                patch.object(rs.dart, "_corporations", return_value={"000001": "A"}), self.assertRaises(SystemExit):
            rl.filings_for(["000001"], market, "2026-12-28", "key", need_quarter=False)

    def test_quarter_batches_never_mix_scopes(self):
        from unittest.mock import patch
        import riser_lows_study as rs

        def statements(session, params, corp_code):
            if params["reprt_code"] == "11011":
                return (self.filed("000001", "CFS", "2025.12.31", (420, 340), (50, 40))
                        + self.filed("000002", "CFS", "2025.12.31", (900, 900), (90, 90)) + self.filed("000002", "OFS", "2025.12.31", (420, 340), (50, 40)))
            return (self.filed("000001", "CFS", "2025.09.30", (100, 80, 300, 240), (12, 8, 30, 24))
                    + self.filed("000002", "OFS", "2025.09.30", (100, 80, 300, 240), (12, 8, 30, 24)))

        with patch.object(rs.dart, "_corporations", return_value={"000001": "A", "000002": "B", "000003": "C"}), \
                patch.object(rs.dart, "_statements", side_effect=statements) as call:
            reports, codes = self.reports(), ("000001", "000002", "000003", "000004")
            self.assertEqual(reports.fetch({need: codes for need in rs.quarter_reports("2026.04.10")}, 60), 0)
            out = {c: q for c in codes if (q := reports.quarter(c, "2026.04.10"))}
        self.assertEqual({k: (v["op"], v["opPrev"]) for k, v in out.items()}, {"000001": (20, 16), "000002": (20, 16)})
        self.assertEqual(sorted(c.args[1]["reprt_code"] for c in call.call_args_list), ["11011", "11014"])

    def test_stock_without_a_quarter_leaves_only_the_quarterly_ranking(self):
        import riser_lows as rl

        rows = [{"code": "A", "reason": None, "pattern": 50, "value": 90, "quarter": None},
                {"code": "B", "reason": None, "pattern": 50, "value": 10, "quarter": {"score": 70}}]
        codes = lambda k: [r["code"] for _, r in rl.order(rows, k)]  # noqa: E731
        self.assertEqual((codes("value"), codes("quarter")), (["A", "B"], ["B"]))

    def test_volatility_alone_is_not_called_a_good_sign(self):
        import numpy as np
        import riser_lows_study as rs

        rng, events = np.random.default_rng(2), self.events(link=0)
        for e in events:  # volatile stocks reach both extremes more often but earn nothing extra
            e["features"]["range20"] = float(rng.uniform(1, 8))
            e["net"] = e["alpha"] = float(rng.normal() * 4 * e["features"]["range20"])
        rs.label_risers(events)
        self.assertFalse(next(f for f in rs.describe(events) if f["key"] == "range20")["stable"])
        high = np.median([e["features"]["range20"] for e in events if e["riser"]])
        self.assertGreater(high, np.median([e["features"]["range20"] for e in events]) + 0.5)

    def test_walk_forward_never_trains_on_unfinished_results(self):
        from unittest.mock import patch
        import riser_lows_study as rs

        events, seen, real_fit = self.events(link=0), [], rs.fit
        rs.label_risers(events)
        with patch.object(rs, "fit", side_effect=lambda train: seen.append(max(e["exit"] for e in train)) or real_fit(train)):
            rs.walk_forward(events)
        scored = sorted({e["date"][:7] for e in events if "pattern" in e["parts"]})
        self.assertEqual(len(seen), len(scored))
        for last_exit, month in zip(seen, scored):
            self.assertLess(last_exit, min(e["date"] for e in events if e["date"][:7] == month).replace(".", ""))

    def test_undervalued_needs_profit_filing_and_a_low_per(self):
        import riser_lows as rl

        def filing(margin):
            return {"valueGrowthScore": 60, "valueGrowthParts": {"growth": 80, "value": 60, "quality": 40, "operatingMarginPct": margin}}

        def check(per, filed, peers=()):
            rows = [{"code": str(i), "fundamentals": {"sectorName": "반도체", "per": p}} for i, p in enumerate(peers)]
            row = {"code": "X", "fundamentals": {"sectorName": "반도체", "per": per}}
            rl.value_check(row, filed, rl.per_limits(rows + [row]))
            return row

        self.assertIsNone(check(10, filing(5))["reason"])
        self.assertEqual(check(16, filing(5))["reason"], "PER이 업종 기준보다 높음")
        self.assertIsNone(check(16, filing(5), peers=(18, 20, 22))["reason"])
        self.assertEqual(check(26, filing(5), peers=(40, 50, 60))["perLimit"], 25)
        self.assertEqual(check(None, filing(5))["reason"], "PER 확인 안 됨")
        self.assertEqual(check(5, filing(-1))["reason"], "영업적자")
        self.assertEqual(check(5, None)["reason"], "DART 자료 대기")

    def test_dart_batch_keeps_consolidated_and_separate_accounts_apart(self):
        from unittest.mock import patch
        import riser_lows_study as rs

        def rows(code, scope, revenue):
            return [{"stock_code": code, "fs_div": scope, "account_nm": "매출액", "thstrm_amount": revenue, "frmtrm_amount": "1", "currency": "KRW"}]

        with patch.object(rs.dart, "_corporations", return_value={"000001": "A", "000002": "B", "000003": "C"}), \
                patch.object(rs.dart, "_statements", return_value=rows("000001", "OFS", "5") + rows("000001", "CFS", "9") + rows("000002", "OFS", "7")) as call:
            reports = self.reports()
            reports.fetch({(2025, "11011"): ("000001", "000002", "000003", "000004")}, 60)
        self.assertEqual(call.call_args.kwargs, {"corp_code": "A,B,C"})
        self.assertEqual([reports.annual(c, 2025).get("revenue") for c in ("000001", "000002", "000003")], [9.0, 7.0, None])

    def test_daily_run_ranks_cheap_stocks_and_keeps_old_data_on_failure(self):
        import contextlib
        import json
        import tempfile
        from unittest.mock import patch
        import daily_report as dr
        import riser_lows as rl

        now = datetime(2026, 12, 28, 21, 30, tzinfo=kat.KST)
        study, _ = self.study(link=12)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return now

        days = [(now - timedelta(days=i)).strftime("%Y%m%d") for i in range(243, -1, -1)]
        fall = [20000 - 40 * i for i in range(237)]
        prices = {"000010": fall + [fall[-1] * 1.02] * 7, "000020": fall + [fall[-1] * 1.03] * 7,  # cheap, loss-making
                  "000030": [10000] * 100 + [8000] + [15000] * 143}                              # already risen
        rows = [{"code": c, "name": f"종목{c[-2]}", "market": "코스피", "marketCode": "KOSPI", "price": p[-1], "changePct": 5.0 if c == "000030" else -1.0,
                 "marketValue": 500, "priceDate": days[-1], "foreign5d": 100, "inst5d": 100} for c, p in prices.items()]
        candles = {c: [{"date": d, "close": x, "high": x * 1.01, "low": x * 0.99, "vol": 1_000_000} for d, x in zip(days, p)] for c, p in prices.items()}

        def filing(margin):
            return {"valueGrowthScore": 60, "valueGrowthParts": {"growth": 80, "value": 60, "quality": 40, "operatingMarginPct": margin}}

        dart_rows = {"000010": filing(9), "000020": filing(-3), "000030": filing(8)}
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            stack.callback(os.chdir, os.getcwd())
            os.makedirs(os.path.join(d, "data"))

            def put(name, data):
                with open(os.path.join(d, "data", name), "w", encoding="utf-8") as f:
                    json.dump(data, f)

            put("latest_flow.json", {"updatedAt": "2026-12-28 21:31:00 KST", "stocks": rows})
            put("riser_lows_study.json", {"updatedAt": "2026-12-26 10:00:00 KST", **study})
            put("low52_t0_similarity.json", {"items": [], "sessions": ["2026-12-24", "2026-12-28"]})
            put("high52_backtest.json", {"items": [{"code": "000030"}]})
            os.chdir(d)
            index = [{"d": x, "c": 100.0} for x in days]
            for name, value in (("datetime", Clock), ("load_env", lambda: None), ("fetch_fchart", lambda *a, **k: index),
                                ("fetch_1y_candles", lambda c, *a: candles[c]), ("fetch_industry_name_map", dict),
                                ("fetch_valuation_and_sector", lambda c, *a: {"per": 8.0, "sectorName": "기계"}),
                                ("check_safety_ondemand", lambda *a: {"grade": "SAFE", "softWarnings": []})):
                stack.enter_context(patch.object(rl, name, value))
            quarter = {"period": "2026년 3분기", "op": 12, "opPrev": 8, "change": 5.0}
            dart_call = stack.enter_context(patch.object(rl, "filings_for", return_value=(dart_rows, {"000010": quarter, "000020": None, "000030": None})))
            rl.main()
            with open("data/riser_lows.json", encoding="utf-8") as f:
                out = json.load(f)
            self.assertEqual([r["code"] for r in out["picks"]], ["000010"])
            self.assertEqual(out["excluded"], {"영업적자": 1})
            self.assertEqual(out["picks"][0]["quarter"]["text"], "+50%")
            self.assertEqual([(r["code"], r["lowPrice"]) for r in out["cases"]], [("000030", 8000)])
            self.assertEqual([r["kind"] for r in out["cheapRisers"]], ["상승·신고가"])
            with open("data/riser_lows_cohorts.json", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["2026-12-28"]["blend"], ["000010"])

            report = dr.build({}, {}, {}, {}, {}, now, lows=out)
            for text in (dr.to_markdown(report, "now"), dr.to_html(report, "now"), dr.to_telegram(report)):
                self.assertIn("종목1", text)
            later = dr.build({}, {}, {}, {}, {}, now + timedelta(days=2), lows=out)
            self.assertNotIn("종목1", dr.to_telegram(later))  # yesterday's picks must not look like today's

            dart_call.side_effect = SystemExit("DART stopped")
            before = os.path.getmtime("data/riser_lows.json")
            with self.assertRaises(SystemExit):
                rl.main()
            self.assertEqual(os.path.getmtime("data/riser_lows.json"), before)

    def test_book_records_one_and_three_month_results(self):
        import riser_lows as rl

        sessions = [(datetime(2026, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(62)]
        book, picks = {}, {"pattern": ["A"], "value": ["B"], "blend": ["A"]}
        for i, day in enumerate(sessions):
            cohort = {"universe": {"A": ["a", 1, 1], "B": ["b", 1, 1]}, **picks} if i == 0 else None
            rl.record(book, sessions[:i + 1], {"A": 100 if i < 5 else 120, "B": 100}, day, cohort)
        out = rl.review(book)
        self.assertEqual(book[sessions[0]]["exit20"], sessions[21])
        self.assertEqual(book[sessions[0]]["exitDate"], sessions[61])
        self.assertEqual((out["month1"]["pattern"]["excess"], out["month3"]["value"]["excess"]), (10, -10))


class TestMarketTrendStudy(unittest.TestCase):
    def test_signal_uses_no_later_close_and_trades_one_day_after_it(self):
        import numpy as np
        import market_trend_study as mt

        up = 100 * 1.001 ** np.arange(400)
        w = mt.weights(up, 0.0)
        self.assertEqual((len(w), set(w)), (400 - 1 - mt.START, {1.0}))
        later = up.copy()
        later[181:] *= 0.5                                # falls the day after the second signal (index 180)
        self.assertEqual(mt.weights(later, 0.0)[:120].tolist(), [1.0] * 120)
        self.assertEqual(mt.weights(later, 0.0)[120], 0.0)  # seen at index 240, held from index 241
        later[180] *= 0.5
        self.assertEqual(mt.weights(later, 0.0)[59:61].tolist(), [1.0, 0.0])

    def test_costs_falls_and_growth(self):
        import numpy as np
        import market_trend_study as mt

        flat = np.zeros(4)
        self.assertAlmostEqual(mt.value(np.array([1.0, 0.0, 0.0, 0.5]), flat)[-1], (1 - 0.00175) * (1 - 0.000875))
        self.assertAlmostEqual(float(mt.mdd(np.array([0.9, 1.2, 0.6, 0.8]))), 50.0)
        self.assertAlmostEqual(float(mt.mdd(np.array([0.9, 1.2]))), 10.0)  # a fall from the start counts
        self.assertAlmostEqual(mt.cagr(np.full(252, 1.1)), 10.0)

    def test_moved_sequences_keep_their_runs_and_the_chance_counts_equal_results(self):
        import numpy as np
        import market_trend_study as mt

        rng = np.random.default_rng(0)
        r, w = rng.normal(0, 0.01, 300), np.repeat([1.0, 0.0, 1.0], 100)
        got = mt.shifted_mdds(w, r, np.array([1, 7, 150]))
        for shift, found in zip((1, 7, 150), got):
            self.assertAlmostEqual(found, float(mt.mdd(mt.value(np.roll(w, shift), r))))
        self.assertAlmostEqual(mt.p_value(5.0, np.array([4.0, 5.0, 6.0])), 0.75)

    def test_always_holding_half_cash_is_not_called_a_defence(self):
        import numpy as np
        from unittest.mock import patch
        import market_trend_study as mt

        c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.012, 2500)))
        with patch.object(mt, "weights", lambda close, low: np.full(len(close) - 1 - mt.START, 0.5)):
            out = mt.judge(c, c, 0.5, shift_step=50)
        self.assertEqual((out["status"], out["pValue"], out["checks"]["size"]), ("확인 안 됨", 1.0, False))

    def test_data_check_stops_on_late_start_rebased_index_and_disagreement(self):
        import numpy as np
        import market_trend_study as mt

        days, d = [], datetime(1996, 7, 1)
        while d < datetime(2020, 1, 1):
            days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=7)
        n = len(days)
        close = np.full(n, 100.0)

        def found(days, close, off=1.0, market="KOSDAQ"):
            return mt.problems(market, days, np.array(close), {d: c * off for d, c in zip(days, close)})

        self.assertEqual(found(days, close), [])
        self.assertEqual(found(days, np.where(np.arange(n) < 150, 100.0, 1000.0)), ["KOSDAQ: a move over the limit"])
        self.assertEqual(found(days, close, off=1.01), ["KOSDAQ: differs from Yahoo"])
        self.assertEqual(found(days[100:], close[100:], market="KOSPI"), [f"KOSPI: starts {days[100]}"])
        self.assertEqual(found(days[:500], close[:500]), [f"KOSDAQ: ends {days[499]}"])
        self.assertEqual(found(days[:200] + days[203:], close[3:]), ["KOSDAQ: a long gap"])
        self.assertEqual(found(days[:5] + days[4:], np.append(close, 100.0)), ["KOSDAQ: days repeated or out of order"])
        self.assertEqual(found([days[1], days[0]] + days[2:], close), ["KOSDAQ: days repeated or out of order"])
        self.assertEqual(mt.problems("KOSPI", [], close[:0], {}), ["KOSPI: no prices"])

    def test_loads_the_period_only_and_stops_before_any_result(self):
        from unittest.mock import MagicMock, patch
        import market_trend_study as mt

        rows = [{"localDate": d, "closePrice": c} for d, c in (("19891228", 9), ("19900104", 908.59), ("19900105", 0), ("20191230", 2197.67), ("20200102", 9))]
        with patch.object(mt, "http_get", return_value=MagicMock(json=lambda: rows)) as get:
            self.assertEqual(mt.naver_closes("KOSPI"), [("19900104", 908.59), ("20191230", 2197.67)])
        with patch.object(mt, "http_get", return_value=MagicMock(json=lambda: {"priceInfos": rows})):
            self.assertEqual(len(mt.naver_closes("KOSPI")), 2)
            self.assertEqual(mt.naver_closes("KOSDAQ"), [("20191230", 2197.67)])  # nothing before the gap of 1996
        self.assertIn("index/KOSPI/day?startDateTime=199001030000&endDateTime=201912312359", get.call_args[0][0])
        with patch.object(mt, "naver_closes", return_value=[]), patch.object(mt, "yahoo_closes", return_value={}):
            with self.assertRaisesRegex(SystemExit, "KOSPI: no prices; KOSDAQ: no prices"):
                mt.load()

    def test_result_is_computed_only_when_asked_and_only_once(self):
        from unittest.mock import patch
        import market_trend_study as mt

        with patch.object(mt, "load", return_value={}), patch.object(mt, "judge") as judge, patch.object(sys, "argv", ["x"]):
            mt.main()
            judge.assert_not_called()
        with patch.object(mt.os.path, "exists", return_value=True), patch.object(mt, "load") as load, patch.object(sys, "argv", ["x", "--run"]):
            with self.assertRaises(SystemExit):
                mt.main()
            load.assert_not_called()


class TestSealedUseCheck(unittest.TestCase):
    def test_finds_purchases_delayed_into_the_sealed_period_by_a_halt(self):
        import check_sealed_use as check
        import riser_lows_study as rs

        days, d = [], datetime(2022, 6, 1)
        while len(days) < 500:
            if d.weekday() < 5:
                days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
        t = days.index("20221229")

        def bought(halted):
            volume = [0.0 if i in halted else 1e6 for i in range(500)]
            return check.purchase(rs.Series(days, [1000.0] * 500, [1010.0] * 500, [990.0] * 500, volume), t, days)

        self.assertFalse(any(map(check.sealed, bought(()))))
        _, buy, sale = bought(range(t + 1, t + 150))       # halted right after the signal
        self.assertTrue(check.sealed(buy) and check.sealed(sale))
        _, buy, sale = bought(range(t + 5, t + 150))       # bought in time, halted until later
        self.assertTrue(not check.sealed(buy) and check.sealed(sale))


class TestPublicPrices(unittest.TestCase):
    @staticmethod
    def rows(*items):
        return [{"basDt": d, "clpr": str(c), "vs": str(v)} for d, c, v in items]

    def test_moves_follow_the_base_price_across_a_split(self):
        import check_public_prices as cp

        rows = self.rows(("20210409", 558000, 1000), ("20210415", 120500, 8900), ("20210416", 119000, -1500))
        result = cp.compare(rows, {"20210409": 111600, "20210415": 120500, "20210416": 119000})
        self.assertEqual((result["raw"], result["byChange"], result["naver"]), (0.213, 1.066, 1.066))
        self.assertLess(result["worstGapPct"], cp.AGREE_PCT)
        # One day with another closing price is counted, not mistaken for a split.
        flat = self.rows(*[(f"2026100{i}", 1000, 0) for i in range(1, 6)])
        one_day = cp.compare(flat, {f"2026100{i}": 1030 if i == 3 else 1000 for i in range(1, 6)})
        self.assertEqual((one_day["gapDays"], one_day["firstGap"], one_day["naverClose"], one_day["naver"]), (1, "20261003", 1030, 1.0))
        # A reopening whose base price hides the loss during the halt must show up as a gap.
        hidden = cp.compare(self.rows(("20240102", 1000, 0), ("20240301", 5000, 0)), {"20240102": 10000, "20240301": 5000})
        self.assertGreater(hidden["worstGapPct"], 50)

    def test_answers_and_errors_never_show_the_key(self):
        import requests
        from unittest.mock import MagicMock, patch
        import check_public_prices as cp

        body = lambda items, total: {"response": {"header": {"resultCode": "00"}, "body": {"totalCount": total, "items": items}}}  # noqa: E731
        self.assertEqual(cp.parse(body({"item": {"a": 1}}, 1)), ([{"a": 1}], 1))
        self.assertEqual(cp.parse(body("", 0)), ([], 0))
        session = MagicMock()
        session.get.return_value.status_code = 200
        session.get.return_value.json.side_effect = [body({"item": [1, 2]}, 3), body({"item": [3]}, 3)]
        self.assertEqual(cp.ask(session, "SECRET"), [1, 2, 3])
        session.get.side_effect = requests.ConnectionError("https://apis.data.go.kr/?serviceKey=SECRET")
        with patch.object(cp.time, "sleep"), self.assertRaises(SystemExit) as stop:
            cp.ask(session, "SECRET")
        self.assertEqual(str(stop.exception), "Public price API failed: ConnectionError")
        self.assertEqual(session.get.call_count, 2 + 1 + len(cp.WAITS))
        self.assertTrue(stop.exception.__suppress_context__)

    @staticmethod
    def market(day, stocks):
        """A full day of filler stocks plus the given {code: (close, change, volume, name)}."""
        rows = {f"9{i:04d}5": (1000, 0, 10, "채움우") for i in range(2000)}
        rows.update(stocks)
        return [{"basDt": day, "srtnCd": c, "itmsNm": n, "mrktCtg": "KOSDAQ", "clpr": str(p), "vs": str(v), "hipr": str(p), "lopr": str(p),
                 "trqu": str(q), "lstgStCnt": "100"} for c, (p, v, q, n) in rows.items()]

    def test_collector_keeps_delisted_stocks_and_continues_where_it_stopped(self):
        from unittest.mock import patch
        import public_prices as pp

        days = ["20200102", "20200103", "20200106", "20200107", "20200108"]
        answers = {
            days[0]: self.market(days[0], {"000010": (1000, 0, 100, "분할"), "000020": (500, 0, 100, "폐지")}),
            days[1]: self.market(days[1], {"000010": (110, 10, 1000, "분할"), "000020": (50, -450, 100, "폐지")}),  # 10-for-1 split, then +10%
            days[2]: self.market(days[2], {"000010": (121, 11, 1000, "분할")}),
            days[3]: self.market(days[3], {"000010": (121, 0, 1000, "분할")}),
            days[4]: [],
        }
        asked = []

        def ask(session, key, basDt):
            asked.append(basDt)
            return answers[basDt]

        with tempfile.TemporaryDirectory() as tmp, patch.object(pp, "CACHE", tmp), patch.object(pp, "ask", ask):
            self.assertEqual(pp.collect("k", days[:2] + days[2:]), [days[4]])  # not published yet
            asked.clear()
            pp.collect("k", days)
            self.assertEqual(asked, [days[4]])
            stocks = pp.load(days[:4])
        self.assertEqual(sorted(stocks), ["000010", "000020"])  # preferred shares are left out
        split = stocks["000010"]["series"]
        self.assertEqual([round(x, 2) for x in split.c], [100, 110, 121, 121])
        self.assertEqual([round(x) for x in split.v], [1000, 1000, 1000, 1000])
        self.assertEqual((stocks["000020"]["last"], round(stocks["000020"]["series"].c[0])), (days[1], 500))

    def test_unreachable_price_server_moves_to_another_server(self):
        import requests
        from unittest.mock import MagicMock, patch
        import check_public_prices as cp
        import public_prices as pp

        session = MagicMock()
        session.get.side_effect = requests.ConnectTimeout("serviceKey=SECRET")
        with patch.object(cp.time, "sleep"), self.assertRaises(cp.Unreachable):
            cp.ask(session, "SECRET")
        session.get.side_effect = ValueError("broken answer")
        with patch.object(cp.time, "sleep"), self.assertRaises(SystemExit) as stop:
            cp.ask(session, "SECRET")
        self.assertNotIsInstance(stop.exception, cp.Unreachable)

        calendar = [{"date": "2020.01.02"}, {"date": "2020.01.03"}]
        # Out of time: whole days already stored stay, and another server continues.
        with tempfile.TemporaryDirectory() as tmp, patch.object(pp, "CACHE", tmp), patch.object(pp, "BUDGET_SEC", -1), self.assertRaises(cp.Unreachable):
            pp.collect("k", ["20200102"])
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            for left, moved in (("true", True), ("", False)):
                with patch.dict(os.environ, {"DATA_GO_KR_KEY": "k", "RETRY_LEFT": left, "GITHUB_OUTPUT": out}), patch.object(pp, "CACHE", tmp), \
                        patch.object(pp.history, "fetch_fchart_ohlcv", return_value=(calendar, "")), \
                        patch.object(pp, "ask", side_effect=cp.Unreachable("no connection")):
                    if moved:
                        pp.main()
                        with open(out, encoding="utf-8") as f:
                            self.assertEqual(f.read(), "unreachable=true\n")
                        os.remove(out)
                    else:
                        with self.assertRaises(SystemExit):  # the last server reports the failure
                            pp.main()
                        self.assertFalse(os.path.exists(out))

    def test_phone_download_resumes_and_matches_the_study_format(self):
        import contextlib
        import http.client
        import io
        import tarfile
        from unittest.mock import patch
        import phone_prices as phone
        import public_prices as pp

        days = ["20200102", "20200103", "20200106"]
        asked, cut = [], [True]

        def get(link, path):
            if "KOSPI" in path:
                return "".join(f'data="{d}|1|1|1|1|1"' for d in days).encode()
            self.assertIn("serviceKey=a%2Bb%3D&", path)  # the pasted "Encoding" key is not encoded twice
            day = path[-8:]
            asked.append(day)
            if day == days[1] and cut[0]:
                raise http.client.RemoteDisconnected("a+b=")
            rows = self.market(day, {"000010": (1000, 0, 100, "가")})
            return json.dumps({"response": {"header": {"resultCode": "00"}, "body": {"totalCount": len(rows), "items": {"item": rows}}}}).encode()

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, patch.object(phone, "FOLDER", os.path.join(tmp, "p")), patch.object(phone, "get", get), \
                patch.object(phone.getpass, "getpass", return_value=" a%2Bb%3D "), patch.object(phone.time, "sleep"), \
                patch.object(phone.os.path, "expanduser", return_value=tmp), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as stop:
                phone.main()
            self.assertEqual(asked, days[:1] + [days[1]] * (1 + len(phone.WAITS)))
            cut[0] = False
            asked.clear()
            phone.main()  # the same command continues
            self.assertEqual(asked, days[1:])
            with tarfile.open(os.path.join(tmp, "public_prices.tar")) as tar:
                self.assertEqual(tar.getnames(), [f"{d}.csv.gz" for d in days])
            with patch.object(pp, "CACHE", phone.FOLDER):
                self.assertEqual(len(pp.load(days)["000010"]["series"].c), 3)
        self.assertNotIn("a+b=", out.getvalue() + str(stop.exception))
        self.assertEqual(phone.FIELDS, pp.FIELDS)

    def test_check_finds_missing_sessions_and_wrong_adjustments(self):
        from unittest.mock import patch
        import public_prices as pp

        first = datetime(2024, 1, 1)
        days = [(first + timedelta(days=i)).strftime("%Y%m%d") for i in range(120)]
        split = pp.adjusted([(d, 1000.0, 0.0, 1000.0, 1000.0, 5.0, 1.0) if i < 60 else (d, 100.0, 0.0, 100.0, 100.0, 50.0, 10.0) for i, d in enumerate(days)])
        self.assertLess(pp.base_price_gap({"series": split}, dict.fromkeys(days, 100.0))[0], 0.01)
        gap, before, after = pp.base_price_gap({"series": split}, {d: 1000.0 if i < 60 else 100.0 for i, d in enumerate(days)})
        self.assertGreater(gap, 80)
        self.assertEqual((before, after), (days[59], days[60]))
        self.assertIsNone(pp.base_price_gap({"series": split}, {}))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pp, "CACHE", tmp), \
                patch.object(pp.history, "fetch_fchart_ohlcv", return_value=([], "")):
            for day in days[:3]:
                pp.save_day(day, self.market(day, {"000010": (1000, 0, 100, "가")}))
            pp.check(days)  # later days are simply not stored yet
            # Moved from KONEX at an offer price of 500: neither the old price nor a 220% jump may appear.
            with patch.object(pp, "CACHE", os.path.join(tmp, "move")):
                os.mkdir(pp.CACHE)
                for day, close, change, market in ((days[0], 1500, 0, "KONEX"), (days[1], 1600, 1100, "KOSDAQ"), (days[2], 1760, 160, "KOSDAQ")):
                    rows = self.market(day, {"000010": (close, change, 100, "가")})
                    pp.save_day(day, [{**r, "mrktCtg": market} if r["srtnCd"] == "000010" else r for r in rows])
                moved = pp.load(days[:3])["000010"]["series"]
                self.assertEqual((moved.d, [round(x) for x in moved.c]), (days[1:3], [1600, 1760]))
            os.remove(pp.day_path(days[1]))
            with self.assertRaises(SystemExit) as stop:
                pp.check(days)
            self.assertIn(days[1], str(stop.exception))

    def test_study_reads_delisted_stocks_and_never_computes_the_holdout(self):
        from unittest.mock import patch
        import backtest as bt
        import public_prices as pp
        import riser_lows_study as rs

        first = datetime(2023, 10, 1)
        days = [(first + timedelta(days=i)).strftime("%Y%m%d") for i in range(600)]
        falling = [3000.0 - i for i in range(400)] + [2700.0] * 200  # low at 400, signalled after 2024-10-01
        early = [3000.0 - i for i in range(240)] + [2900.0] * 360    # signalled in June 2024: holdout

        def stock(close, n):
            s = rs.Series(days[:n], close[:n], [c * 1.01 for c in close[:n]], [c * 0.99 for c in close[:n]], [1e7] * n)
            return {"name": "가", "market": "KOSDAQ", "last": days[n - 1], "series": s, "shares": [10.0] * n, "cap": [c * 10 for c in close[:n]]}

        calendar = [{"date": f"{d[:4]}.{d[4:6]}.{d[6:]}", "close": 100.0} for d in days]
        stocks = {"000010": stock(falling, 600), "000020": stock(falling, 430), "000030": stock(early, 600)}
        with patch.object(rs.history, "fetch_fchart_ohlcv", return_value=(calendar, "")), patch.object(pp, "FIRST_DAY", days[0]), \
                patch.object(pp, "stored_days", return_value=days), patch.object(pp, "load", return_value=stocks):
            events = rs.collect({"confirm_days": 5, "min_value_krw": 0})
        self.assertEqual([(e["code"], e["delisted"], e["settled"]) for e in events], [("000010", False, False), ("000020", True, True)])
        self.assertTrue(all(rs.is_open(e["date"]) for e in events))
        self.assertEqual(events[0]["cap"], events[0]["close"] * 10)
        # The true value of that day is used even when the stock is gone from today's market file.
        filed = {f"{e['code']}:{bt.filed_year(e['date'])}": {"x": 1} for e in events}
        with patch.object(bt.dart, "score_fundamentals", side_effect=lambda a, cap: cap) as seen, \
                patch.object(bt, "fundamental_parts", return_value=({"value": 1}, None)):
            bt.add_fundamentals(events, filed, {})
        self.assertEqual([c.args[1] for c in seen.call_args_list], [e["cap"] for e in events])

    def test_collector_refuses_an_incomplete_past_day(self):
        from unittest.mock import patch
        import public_prices as pp

        days = [f"202001{d:02d}" for d in range(2, 9)]
        for short in ([], self.market(days[0], {})[:50]):
            with tempfile.TemporaryDirectory() as tmp, patch.object(pp, "CACHE", tmp), \
                    patch.object(pp, "ask", lambda s, k, basDt: short if basDt == days[0] else self.market(basDt, {})):
                with self.assertRaises(SystemExit):
                    pp.collect("k", days)
                self.assertFalse(os.path.exists(pp.day_path(days[0])))


class TestDailyRiserLowsML(unittest.TestCase):
    """Tests for daily walk-forward riser-low ML tuning, workflow isolation, and undervalued A_DOUBLE_PASS report."""

    def test_select_ridge_uses_only_settled_past_events_and_records_cv_meta(self):
        import numpy as np
        import riser_lows_study as rs

        rng, events = np.random.default_rng(7), []
        for month in range(18):
            for i in range(50):
                day = datetime(2025, 1, 1) + timedelta(days=30 * month + i % 25)
                f = {k: float(v) for k, v in zip(rs.FEATURES, rng.normal(size=len(rs.FEATURES)))}
                net = float(rng.normal() * 8 - 10.0 * f["drop60"])
                events.append({
                    "code": f"{month:02d}{i:04d}", "date": day.strftime("%Y.%m.%d"),
                    "exit": (day + timedelta(days=90)).strftime("%Y%m%d"),
                    "net": net, "alpha": net, "features": f, "parts": {},
                })
        rs.label_risers(events)
        model = rs.fit(events)
        self.assertIn(model["ridge"], rs.RIDGE_GRID)
        self.assertIsNotNone(model.get("cvCorr"))
        self.assertGreater(model["cvCorr"], 0.2)

        # Mutating future unsettled events after a cutoff must not alter ridge selection on past settled events.
        cutoff = "20260301"
        past_only = [dict(e) for e in events if e["exit"] < cutoff]
        base_ridge, base_corr = rs.select_ridge(past_only)
        # Events whose exit is after the last month in past_only cannot enter any inner training split of past_only.
        future = [
            {**dict(e), "date": "2026.07.01", "exit": "20261001", "alpha": -e["alpha"]}
            for e in events[:3]
        ]  # < 5 rows so it cannot form an inner validation month either
        self.assertEqual(rs.select_ridge(past_only + future), (base_ridge, base_corr))
        # A month of which only some results are known: the rest of its results must not reach the training labels.
        scored = [dict(e, parts={}) for e in events]
        rs.walk_forward(scored)
        partly = 0
        for month in sorted({e["date"][:7] for e in scored if "pattern" in e["parts"]}):
            first = min(e["date"] for e in events if e["date"][:7] == month).replace(".", "")
            known = {e["date"][:7] for e in events if e["exit"] < first}
            partly += bool(known & {e["date"][:7] for e in events if e["exit"] >= first})
            changed = [dict(e, parts={}, alpha=-3 * e["alpha"] if e["exit"] >= first else e["alpha"]) for e in events]
            rs.label_risers(changed)
            rs.walk_forward(changed)
            for a, b in zip(scored, changed):
                if a["date"][:7] <= month:
                    self.assertEqual(a["parts"], b["parts"])
        self.assertGreater(partly, 0)

        # Too few settled months falls back deterministically to default RIDGE without cvCorr.
        small = events[:40]
        rs.label_risers(small)
        fallback = rs.fit(small)
        self.assertEqual(fallback["ridge"], rs.RIDGE)
        self.assertNotIn("cvCorr", fallback)

    def test_keep_proposal_preserves_prior_weekly_proposal(self):
        from unittest.mock import patch
        import riser_lows_study as rs

        fake_events = [{"code": f"{i:06d}", "date": "2025.01.10", "exit": "20250410", "net": 1.0, "alpha": 1.0,
                        "features": {k: 0.0 for k in rs.FEATURES}, "parts": {}, "delisted": False} for i in range(10)]
        fake_result = {
            "events": 10, "risers": 2, "tested": 10, "withQuarter": 0, "proposal": "pattern",
            "newHigh": 0, "settled": 0, "delisted": 0, "delistedTested": 0, "leftOut": {},
            "features": [], "variants": {}, "model": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "riser_lows_study.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"proposal": "quarter"}, f)
            with patch.object(rs, "OUT_STUDY", out_path), patch.object(rs, "MIN_EVENTS", 1), \
                    patch.object(rs, "load_env", lambda: None), \
                    patch.object(rs, "collect", return_value=fake_events), \
                    patch.object(rs, "study", return_value=dict(fake_result)), \
                    patch.dict(os.environ, {"OPENDART_API_KEY": ""}, clear=False):
                rs.main(keep_proposal=True)
            with open(out_path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["proposal"], "quarter")

    def test_daily_report_filters_undervalued_double_pass_and_shows_ml_status(self):
        import daily_report as dr

        items = [
            {"code": "030200", "name": "KT", "tier": "A_DOUBLE_PASS", "riskBlocked": False,
             "actionScore": 79.0, "currClose": 47650, "pctFromT0": 8.67,
             "fundamentals": {"per": 9.8, "pbr": 0.61}, "flow": {"recent5dDualIntensity": 10.2},
             "watchdog": {"waveletRegime": "TREND", "sqzState": "RELEASE_UP", "box2Lower": 43350},
             "bullBear": {"valueTrapBlocked": False}},
            {"code": "001680", "name": "대상", "tier": "A_DOUBLE_PASS", "riskBlocked": False,
             "actionScore": 84.0, "fundamentals": {"per": None, "pbr": 0.57}, "bullBear": {"valueTrapBlocked": False}},
            {"code": "035720", "name": "카카오", "tier": "A_DOUBLE_PASS", "riskBlocked": False,
             "actionScore": 80.3, "fundamentals": {"per": 36.22, "pbr": 1.17}, "bullBear": {"valueTrapBlocked": False}},
            {"code": "999999", "name": "함정주", "tier": "A_DOUBLE_PASS", "riskBlocked": False,
             "actionScore": 90.0, "fundamentals": {"per": 5.0, "pbr": 0.4}, "bullBear": {"valueTrapBlocked": True}},
        ]
        filtered = dr.undervalued_double_pass(items)
        self.assertEqual([r["code"] for r in filtered], ["030200"])

        stamp = "2026-12-29 21:34:00 KST"
        report = dr.build(
            {"updatedAt": stamp, "items": items}, {}, {}, {}, {},
            now=datetime(2026, 12, 29, 21, 35, tzinfo=kat.KST),
            study={"events": 3804, "model": {"ridge": 1.0, "cvCorr": 0.142}},
            ai_report={"generation": 33, "status": "UNVALIDATED", "aiScoreValidated": False, "cvMetrics": {"purgedAuc": 0.5537}},
        )
        val_section = next(s for s in report["sections"] if "저PER·저PBR" in s[0])
        self.assertEqual([row[1] for row in val_section[3]], ["KT (030200)"])
        tg = dr.to_telegram(report)
        self.assertNotIn("함정주", tg)
        self.assertIn("검증 미통과, 매매에 쓰지 않음", tg)
        for text in (dr.to_markdown(report, "now"), dr.to_html(report, "now"), tg):
            self.assertIn("KT", text)
            self.assertIn("우위 확인 안 됨", text)
            self.assertNotIn("실질", text)
            self.assertIn("Ridge 1", text)
            self.assertIn("UNVALIDATED", text)

        validated_report = dr.build(
            {"updatedAt": stamp, "items": items}, {}, {}, {}, {},
            now=datetime(2026, 12, 29, 21, 35, tzinfo=kat.KST),
            study={"events": 3804, "model": {"ridge": 1.0, "cvCorr": 0.142}},
            ai_report={"generation": 34, "status": "VALIDATED", "aiScoreValidated": True, "cvMetrics": {"purgedAuc": 0.68}},
        )
        tg_val = dr.to_telegram(validated_report)
        self.assertIn("앙상블 검증 통과 · 저점 ML 연구용", tg_val)
        self.assertNotIn("검증 미통과", tg_val)

    def test_weekly_riser_lows_workflow_runs_saturday_only(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT_DIR, ".github", "workflows", "daily_riser_lows_ml.yml")))
        wf_path = os.path.join(ROOT_DIR, ".github", "workflows", "refresh_52w_training_data.yml")
        self.assertTrue(os.path.exists(wf_path))
        with open(wf_path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn('cron: "23 0 * * 6"', text)
        self.assertIn("python scripts/riser_lows_study.py", text)
        self.assertNotIn("kis_trade_ledger.json", text)


class TestQuantTopicUpgrades(unittest.TestCase):
    """Tests for PSR/DSR multiple-testing guard and summary cards in daily_report."""

    def test_probabilistic_and_deflated_sharpe_ratio(self):
        import quant_indicators as qi

        steady = [2.1, 1.8, 3.0, 1.5, 2.4, 2.9, 1.2, 2.6, 3.1, 1.9, 2.2, 2.5]
        res_none = qi.compute_probabilistic_sharpe(steady)
        res20 = qi.compute_probabilistic_sharpe(steady, n_trials=20)
        self.assertGreater(res_none["psrPct"], 95.0)
        self.assertIsNone(res_none["dsrPct"])
        self.assertLessEqual(res20["dsrPct"], res_none["psrPct"])

        short = qi.compute_probabilistic_sharpe([1.0, 2.0])
        self.assertEqual(short, {"psrPct": None, "dsrPct": None})

        recs = [{"finalRetPct": r, "exitDate": f"2026-12-{i + 1:02d}", "holdDays": 10} for i, r in enumerate(steady)]
        ts_default = qi.compute_quantstats_tearsheet(recs)
        self.assertIsNotNone(ts_default["probabilisticSharpePct"])
        self.assertIsNone(ts_default["deflatedSharpePct"])

        ts_trials = qi.compute_quantstats_tearsheet(recs, n_trials=10)
        self.assertIsNotNone(ts_trials["deflatedSharpePct"])
        self.assertLessEqual(ts_trials["deflatedSharpePct"], ts_trials["probabilisticSharpePct"])

    def test_summary_cards_render_reference_stop_cvar_and_single_risk_prefix(self):
        import daily_report as dr

        items = [
            {"code": "030200", "name": "KT", "tier": "A_DOUBLE_PASS", "riskBlocked": False,
             "actionScore": 79.0, "currClose": 47650, "pctFromT0": 8.67,
             "fundamentals": {"per": 9.8, "pbr": 0.61},
             "flow": {"recent5dDualIntensity": 10.2, "softWarnings": []},
             "watchdog": {"waveletRegime": "TREND", "sqzState": "RELEASE_UP", "box2Lower": 43350},
             "bullBear": {"valueTrapBlocked": False, "preMortem": "사전부검: 업종 모멘텀 둔화", "tailRisk": {"cvar95Pct": 4.0}}},
        ]
        stamp = "2026-12-29 21:34:00 KST"
        report = dr.build(
            {"updatedAt": stamp, "items": items}, {}, {}, {}, {},
            now=datetime(2026, 12, 29, 21, 35, tzinfo=kat.KST),
        )
        card_section = next(s for s in report["sections"] if "후보 요약" in s[0])
        self.assertEqual(len(card_section[3]), 1)
        tg = dr.to_telegram(report)
        self.assertIn("후보 요약 TOP 3", tg)
        self.assertIn("Box2 하단(참고) 43,350원", tg)
        self.assertIn("1일 CVaR -4.0%", tg)
        self.assertIn("리스크: 업종 모멘텀 둔화", tg)
        self.assertNotIn("리스크: 사전부검:", tg)


class TestKoreanMarketGuards(unittest.TestCase):
    """Tests for KRX +30% upper-limit entry executability guard and exit backtest tail CVaR."""

    def test_upper_limit_lock_detection_and_simulator_skip(self):
        import autonomous_research_lab as arl
        import quant_execution_core as qec

        self.assertTrue(qec.is_upper_limit_locked(1000, 1300, low=1300))
        self.assertFalse(qec.is_upper_limit_locked(1000, 1300, low=1250))  # intraday pullback was fillable
        self.assertFalse(qec.is_upper_limit_locked(1000, 1100, low=1100))  # not upper limit

        base_rows = [{"h": 1020, "l": 980, "c": 1000} for _ in range(25)]
        # Entry at t0Pos(20)+5=25 is locked at +30% (1300), so simulator must defer to bar 26 (1350):
        # 10 bars at 1350 -> 0% gross, -0.35% net, holdDays=10 (entering at 1300 would give +3.50%, holdDays=11).
        rows_1lock = list(base_rows) + [{"h": 1300, "l": 1300, "c": 1300}] + [{"h": 1400, "l": 1330, "c": 1350} for _ in range(11)]
        res = arl.simulate_stock_trade({"code": "000001", "t0Pos": 20, "rows": rows_1lock}, arl.DEFAULT_EXIT_POLICY)
        self.assertIsNotNone(res)
        self.assertEqual(res["holdDays"], 10)
        self.assertAlmostEqual(res["finalRetPct"], -0.35, places=2)

        # 3 consecutive locked bars at entry -> trade skipped as unfillable.
        rows_3lock = list(base_rows)
        px = 1000
        for _ in range(3):
            px = px * 1.30
            rows_3lock.append({"h": px, "l": px, "c": px})
        rows_3lock += [{"h": px, "l": px * 0.99, "c": px} for _ in range(10)]
        self.assertIsNone(arl.simulate_stock_trade({"code": "000002", "t0Pos": 20, "rows": rows_3lock}, arl.DEFAULT_EXIT_POLICY))

    def test_exit_backtest_tail_cvar_requires_minimum_sample(self):
        import autonomous_research_lab as arl

        self.assertIsNone(arl.evaluate_exit_policy_subset([], arl.DEFAULT_EXIT_POLICY)["tailCvar5Pct"])
        stocks = arl.load_historical_stocks()[:60]
        if len(stocks) >= 50:
            small = arl.evaluate_exit_policy_subset(stocks[:15], arl.DEFAULT_EXIT_POLICY)
            self.assertIsNone(small["tailCvar5Pct"])
            large = arl.evaluate_exit_policy_subset(stocks, arl.DEFAULT_EXIT_POLICY)
            self.assertIsNotNone(large["tailCvar5Pct"])


class TestPaperScorecard(unittest.TestCase):
    def ledger(self):
        return {"env": "VTS", "accountSummary": {"totalEvalAmt": 1000, "source": "KIS_VTS_LIVE"},
                "liveHoldings": [{"code": "A", "qty": 2, "evalAmt": 400}],
                "closedTrades": [
                    {"code": "OLD", "name": "o", "entryDate": "2027-01-04", "exitDate": "2027-01-08", "entryPrice": 100, "exitPrice": 150},
                    {"code": "B", "name": "b", "entryDate": "2027-01-05", "exitDate": "2027-01-20", "entryPrice": 100, "exitPrice": 100}],
                "orders": [
                    {"code": "B", "side": "sell", "status": "SENT", "date": "2027-01-12", "qty": 35, "refPrice": 111, "avgFillPrice": 112},
                    {"code": "B", "side": "sell", "status": "FAILED", "date": "2027-01-13", "qty": 65, "refPrice": 500},
                    {"code": "B", "side": "sell", "status": "SENT", "date": "2027-01-20", "qty": 65, "refPrice": 100},
                    {"code": "B", "side": "sell", "status": "SENT", "date": "2027-03-20", "qty": 65, "refPrice": 900}]}

    def test_equity_uses_closes_and_trades_count_partial_sales_after_the_start(self):
        import paper_scorecard as ps

        self.assertEqual(ps.equity(self.ledger(), lambda code: 250.0), 1100)
        trades = ps.closed_trades(self.ledger(), "2027-01-04")
        self.assertEqual([(t["code"], t["netPct"]) for t in trades], [("B", 3.85)])  # 35% at +12%, 65% at 0%, minus 0.35%
        kept = ps.merge(trades, [], ("exitDate", "code", "entryDate"))
        self.assertEqual(ps.merge(kept, trades, ("exitDate", "code", "entryDate")), trades)

    def test_weeks_close_on_the_last_session_and_measure_from_the_week_before(self):
        import paper_scorecard as ps

        def days(*rows):
            return [{"date": d, "equity": e, "KOSPI": 100.0, "KOSDAQ": 100.0} for d, e in rows]

        self.assertEqual(ps.weekly(days(("2026-12-30", 100))), [])  # only the starting day; 12-31 and 01-01 are holidays
        rows = [("2026-12-30", 100), ("2027-01-04", 110), ("2027-01-07", 99)]
        self.assertEqual(ps.weekly(days(*rows)), [])
        weeks = ps.weekly(days(*rows, ("2027-01-08", 120)))
        self.assertEqual([(w["week"], w["to"], w["accountPct"]) for w in weeks], [("2027-W01", "2027-01-08", 20.0)])
        self.assertEqual(ps.summarize(days(*rows), [])["maxDrawdownPct"], -10.0)

    def test_verdict_waits_for_both_minimums_and_is_never_recalculated(self):
        import paper_scorecard as ps

        self.assertEqual(ps.CRITERIA, {"minMonths": 6, "minTrades": 50, "maxDrawdownPct": -10.0})
        self.assertEqual(ps.months_later(datetime(2026, 8, 31).date(), 6).isoformat(), "2027-02-28")

        def trades(n):
            return [{"code": f"{i:06d}", "entryDate": "2027-01-05", "exitDate": "2027-02-01", "netPct": 1.0} for i in range(n)]

        flat = {"KOSPI": 100.0, "KOSDAQ": 100.0}
        book = ps.update({}, "2026-12-30", 100, flat, [])
        self.assertIsNone(ps.update(book, "2027-06-29", 105, flat, trades(50))["verdict"])
        self.assertIsNone(ps.update(book, "2027-06-30", 105, flat, trades(49))["verdict"])
        for value, index, passed in ((105, 100.0, True), (105, 106.0, False), (89, 80.0, False)):
            done = ps.update(book, "2027-06-30", value, {"KOSPI": index, "KOSDAQ": 80.0}, trades(50))
            self.assertIs(done["verdict"]["passed"], passed)
        later = ps.update(done, "2027-07-01", 500, flat, [])
        self.assertEqual(later["verdict"], done["verdict"])
        self.assertEqual(later["summary"]["trades"], 50)

    def test_weekly_message_is_sent_once_and_missing_prices_record_nothing(self):
        from unittest.mock import Mock, patch
        import paper_scorecard as ps

        prices = {"day": "2027.01.08"}
        fetch = lambda symbol, count: ([{"date": prices["day"], "close": 200.0}], "")  # noqa: E731
        send = Mock(return_value=True)
        with tempfile.TemporaryDirectory() as d:
            led, out = os.path.join(d, "led.json"), os.path.join(d, "out.json")
            with open(led, "w", encoding="utf-8") as f:
                json.dump(self.ledger(), f)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"start": "2027-01-04", "days": [{"date": "2027-01-04", "equity": 1000, "KOSPI": 200.0, "KOSDAQ": 200.0}]}, f)
            with patch.multiple(ps, LEDGER=led, OUT=out, send_telegram=send, load_env=lambda: None,
                                latest_closed_session=lambda: "2027-01-08"), patch.object(ps.history, "fetch_fchart_ohlcv", fetch):
                ps.main(send=True)
                ps.main(send=True)
                self.assertEqual(send.call_count, 1)
                self.assertIn("거래 1/50건, 2027-07-04 이후", send.call_args[0][0])
                before = open(out, encoding="utf-8").read()
                prices["day"] = "2027.01.07"
                with self.assertRaises(SystemExit):
                    ps.main(send=True)
                self.assertEqual(open(out, encoding="utf-8").read(), before)

    def test_trader_never_reads_the_scorecard(self):
        for name in ("kis_auto_trader", "match_t0_similarity", "evolve_quant_loop"):
            with open(os.path.join(ROOT_DIR, "scripts", f"{name}.py"), encoding="utf-8") as f:
                self.assertNotIn("paper_scorecard", f.read())


class TestPrivateRawPrices(unittest.TestCase):
    # A stand-in for gh: each file in store/ is one asset, and its name is its id.
    GH = """#!/bin/bash
args="$*"
if [ -n "$DOWN" ]; then exit 1; fi
case "$args" in
  "release create"*) mkdir store ;;
  "release upload"*) [ -z "$NOWRITE" ] || exit 1; cp "$4" store/ ;;
  *"-X DELETE"*) rm "store/${args##*/}" ;;
  *releases/assets/*) cat "store/${args##*/}" ;;
  *) [ -d store ] || exit 1; case "$args" in *--jq*) ls store ;; esac ;;
esac
"""

    def test_storage_keeps_recent_copies_and_reading_falls_back_until_removed(self):
        import gzip
        import subprocess

        script = os.path.join(ROOT_DIR, "scripts", "raw_prices.sh")
        with tempfile.TemporaryDirectory() as d:
            raw, store = os.path.join(d, "data", "raw_52w_daily.json.gz"), os.path.join(d, "store")
            os.makedirs(os.path.dirname(raw))
            with open(os.path.join(d, "gh"), "w") as f:
                f.write(self.GH)
            os.chmod(os.path.join(d, "gh"), 0o755)

            def run(command, **extra):
                env = {**os.environ, "PATH": d + os.pathsep + os.environ["PATH"], "RETRY_WAIT": "0", **extra}
                return subprocess.run(["bash", script, command], cwd=d, env=env, capture_output=True, text=True)

            def write(path, text):
                with gzip.open(path, "wt") as f:
                    f.write(text)

            def read():
                with gzip.open(raw, "rt") as f:
                    return f.read()

            self.assertEqual(run("get").returncode, 1)
            write(raw, "public")
            self.assertIn("::warning::", run("get").stdout)
            self.assertEqual(read(), "public")
            self.assertEqual(run("put").returncode, 0)
            self.assertEqual(len(os.listdir(store)), 1)
            for year in range(2020, 2026):
                write(os.path.join(store, f"raw_52w_daily-{year}0101-000000.json.gz"), str(year))
            write(raw, "new")
            before = sorted(os.listdir(store))
            self.assertNotEqual(run("put", NOWRITE="1").returncode, 0)
            self.assertEqual(sorted(os.listdir(store)), before)
            newest = os.path.join(store, "raw_52w_daily-99990101-000000.json.gz")
            write(newest, "latest")
            self.assertEqual(run("put").returncode, 0)
            self.assertEqual(len(os.listdir(store)), 4)
            self.assertEqual(run("get").returncode, 0)
            self.assertEqual(read(), "latest")
            with open(newest, "wb") as f:
                f.write(b"cut off")
            self.assertIn("::warning::", run("get").stdout)
            self.assertEqual(read(), "latest")
            os.remove(raw)
            self.assertEqual(run("get", DOWN="1").returncode, 1)

    def test_jobs_fetch_raw_prices_and_never_commit_them(self):
        for name, users in (("refresh_52w_training_data", ["collect_52w_history.py"]),
                            ("autonomous_quant_research", ["autonomous_research_lab.py", "ai_self_evolver.py"]),
                            ("update_low52high52_json", ["collect_52w_history.py", "match_t0_similarity.py"])):
            with open(os.path.join(ROOT_DIR, ".github", "workflows", f"{name}.yml"), encoding="utf-8") as f:
                text = f.read()
            for user in users:
                self.assertLess(text.index("raw_prices.sh get"), text.index(user))
            self.assertNotIn("git add -A data/\n", text)
        with open(os.path.join(ROOT_DIR, ".gitignore"), encoding="utf-8") as f:
            self.assertIn("data/raw_52w_daily.json.gz\n", f.read())


class TestQualityLowVolRegimeStudy(unittest.TestCase):
    """Tests for pre-registered quarterly Quality-Value + Low-Vol + MA120 cash regime study."""

    def test_quality_value_metrics_and_halted_stock_volatility_exclusion(self):
        import quality_lowvol_study as qv
        import riser_lows_study as rs

        healthy = {"revenue": 1000, "operatingIncome": 120, "equity": 500, "liabilities": 300}
        self.assertIsNotNone(qv.quality_value_metrics(healthy, 600, 3.5))
        self.assertIsNone(qv.quality_value_metrics({**healthy, "liabilities": 1100}, 600, 3.5))
        self.assertIsNone(qv.quality_value_metrics({**healthy, "operatingIncome": -5}, 600, 3.5))

        # F: A stock halted for 40 of 60 sessions must be rejected instead of looking low-volatility.
        days = [f"2025{(i // 28) + 1:02d}{(i % 28) + 1:02d}" for i in range(70)]
        close = [1000.0] * 70
        high = [1040.0 if i >= 40 else 1000.0 for i in range(70)]
        low = [1000.0] * 70
        vol = [1_000_000.0 if i >= 40 else 0.0 for i in range(70)]  # only 30 traded days in last 60
        halted_s = rs.Series(days, close, high, low, vol)
        self.assertIsNone(qv.volatility_60d(halted_s, 69))

        # 50 traded days with 4% range and 10 halted days -> mean over traded days only (4.0%, not 3.33%).
        vol_ok = [1_000_000.0 if i >= 20 else 0.0 for i in range(70)]
        high_ok = [1040.0 if i >= 20 else 1000.0 for i in range(70)]
        ok_s = rs.Series(days, close, high_ok, low, vol_ok)
        self.assertAlmostEqual(qv.volatility_60d(ok_s, 69), 4.0, places=3)

    def test_fetch_all_pool_accounts_aborts_when_dart_incomplete_or_key_missing(self):
        from unittest.mock import patch
        import quality_lowvol_study as qv

        pools = [("20250615", 2024, [{"code": "000001"}, {"code": "000002"}])]
        with self.assertRaises(SystemExit):
            qv.fetch_all_pool_accounts(pools, "")

        class PartialReports:
            def __init__(self, *args, **kwargs):
                pass
            def fetch(self, wanted, budget_sec):
                return 1  # 1 report still missing -> must abort without writing partial study

        with patch.object(qv, "Reports", PartialReports):
            with self.assertRaises(SystemExit):
                qv.fetch_all_pool_accounts(pools, "dummy-key")

    def test_regime_constant_weight_comparison_and_zero_mdd_handling(self):
        import numpy as np
        import quality_lowvol_study as qv
        import riser_lows_study as rs

        # Build weekday calendar covering early open (2021-2022) and late open (2024-10 .. 2026-06) + sealed middle.
        days, d = [], datetime(2021, 1, 4)
        while d <= datetime(2026, 8, 31):
            if d.weekday() < 5:
                days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)

        # D: Continuous bear market -> cash100 sits at 0.0% MDD (never falsy -999) and constWeight is also 0.0%.
        bear_idx = np.linspace(200.0, 40.0, len(days))
        bear_mkt = {m: {day: float(v) for day, v in zip(days, bear_idx)} for m in ("KOSPI", "KOSDAQ")}
        stocks, accounts = {}, {}
        for k in range(12):
            code = f"{k + 1:06d}"
            close = bear_idx * (100.0 + k)
            s = rs.Series(days, close, close * 1.02, close * 0.98, [2e6] * len(days))
            stocks[code] = {"name": f"B{k}", "market": "KOSPI", "last": days[-1], "series": s, "cap": (close * 100).tolist()}
            for y in range(2019, 2027):
                accounts[f"{code}:{y}"] = {"revenue": 1000.0, "operatingIncome": 120.0, "equity": 500.0, "liabilities": 200.0}

        res_bear = qv.run_quarterly_study(stocks, bear_mkt, accounts, hold=60, min_value_krw=0)
        self.assertTrue(res_bear["holdoutSealed"])
        c100 = res_bear["strategies"]["qv_lowvol_cash100"]
        self.assertEqual(c100["quarterEndMddPct"], 0.0)
        self.assertEqual(c100["periods"]["early"]["quarterEndMddPct"], 0.0)
        # C: Constant 0% weight has identical 0.0% MDD and no timing variation -> must NOT claim tail defense edge.
        self.assertEqual(c100["constWeight"]["quarterEndMddPct"], 0.0)
        self.assertIsNone(c100["mddPValue"])
        self.assertEqual(c100["tailDefenseStatus"], "하방 방어 미확인")

        # C: Constant 50% weight in pure bear market also matches its own constWeight(0.5) -> must NOT pass.
        c50 = res_bear["strategies"]["qv_lowvol_cash50"]
        self.assertAlmostEqual(c50["quarterEndMddPct"], c50["constWeight"]["quarterEndMddPct"], places=2)
        self.assertEqual(c50["tailDefenseStatus"], "하방 방어 미확인")

    def test_t1_halt_exclusion_and_resumption_price_settlement(self):
        import numpy as np
        import quality_lowvol_study as qv
        import riser_lows_study as rs

        # Weekday calendar spanning early open (2021-2022), buffer (2023Q1), sealed holdout (2023-04..2024-09), late open.
        days, d = [], datetime(2021, 1, 4)
        while d <= datetime(2026, 8, 31):
            if d.weekday() < 5:
                days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)

        rebalance_days = qv.rebalance_schedule(days, hold=60)
        last_early = max(day for day in rebalance_days if day <= qv.EARLY_UNTIL)
        last_early_i = days.index(last_early)
        next_day_i = last_early_i + 1

        def build_stocks(holdout_price):
            stocks = {}
            # 10 normal liquid stocks so the pool always meets >= 10 stocks.
            for k in range(10):
                code = f"0000{k:02d}"
                close = np.full(len(days), 10000.0)
                s = rs.Series(days, close, close * 1.02, close * 0.98, [2e6] * len(days))
                stocks[code] = {"name": f"N{k}", "market": "KOSPI", "last": days[-1], "series": s, "cap": [1e11] * len(days)}

            # Mandatory 1a: Halted on t+1 after last_early until 2023-10 -> MUST be excluded on last_early.
            close_a = np.full(len(days), 10000.0)
            vol_a = [2e6] * len(days)
            for i, day in enumerate(days):
                if i >= next_day_i and day < "20231005":
                    vol_a[i] = 0.0
                if day >= "20231005":
                    close_a[i] = holdout_price
            sa = rs.Series(days, close_a, close_a * 1.02, close_a * 0.98, vol_a)
            stocks["900001"] = {"name": "HaltT1", "market": "KOSPI", "last": days[-1], "series": sa, "cap": [1e11] * len(days)}

            # Mandatory 1b: Enters on t+1, trades nine more days at 11000, then halted over the planned sale until 2023-10-05.
            # Must settle at the price of the day trading resumes, not at 11000, and be counted.
            close_b = np.full(len(days), 10000.0)
            vol_b = [2e6] * len(days)
            for i, day in enumerate(days):
                if next_day_i < i < next_day_i + 10:
                    close_b[i] = 11000.0
                elif next_day_i + 10 <= i and day < "20231005":
                    close_b[i] = 11000.0
                    vol_b[i] = 0.0
                elif day >= "20231005":
                    close_b[i] = holdout_price
            sb = rs.Series(days, close_b, close_b * 1.02, close_b * 0.98, vol_b)
            stocks["900002"] = {"name": "HaltHoldout", "market": "KOSPI", "last": days[-1], "series": sb, "cap": [1e11] * len(days)}
            return stocks

        _, pools_low = qv.collect_pools(build_stocks(500.0), days, hold=60, min_value_krw=0)
        _, pools_high = qv.collect_pools(build_stocks(99000.0), days, hold=60, min_value_krw=0)
        pool_low = dict((c["code"], c) for d_p, _, p in pools_low if d_p == last_early for c in p)
        pool_high = dict((c["code"], c) for d_p, _, p in pools_high if d_p == last_early for c in p)

        # 1a: Halted on t+1 is strictly excluded.
        self.assertNotIn("900001", pool_low)
        self.assertNotIn("900001", pool_high)
        # 1b: The real resumption price decides (500 is a 95% loss), and the sale is counted as made in the sealed period.
        self.assertAlmostEqual(pool_low["900002"]["net"], -95.35, places=1)
        self.assertGreater(pool_high["900002"]["net"], 800)
        self.assertEqual([c for c, x in pool_low.items() if x["soldInSealed"]], ["900002"])

    def test_mixed_market_permutation_mdd_matches_reported_and_coverage_logged(self):
        import numpy as np
        import quality_lowvol_study as qv
        import riser_lows_study as rs

        days, d = [], datetime(2021, 1, 4)
        while d <= datetime(2026, 8, 31):
            if d.weekday() < 5:
                days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)

        # KOSPI steadily rising (always >= MA120 -> w=1.0), KOSDAQ steadily falling (always < MA120 -> w=0.0).
        kospi_idx = np.linspace(100.0, 260.0, len(days))
        kosdaq_idx = np.linspace(260.0, 60.0, len(days))
        index_by_mkt = {
            "KOSPI": {day: float(v) for day, v in zip(days, kospi_idx)},
            "KOSDAQ": {day: float(v) for day, v in zip(days, kosdaq_idx)},
        }

        # Build 12 stocks: 6 KOSPI (falling slightly to create drawdown) + 6 KOSDAQ (falling sharply).
        stocks, accounts = {}, {}
        for k in range(12):
            code = f"{k + 1:06d}"
            mkt = "KOSPI" if k < 6 else "KOSDAQ"
            close = np.linspace(10000.0, 6000.0 if mkt == "KOSPI" else 2000.0, len(days))
            s = rs.Series(days, close, close * 1.02, close * 0.98, [2e6] * len(days))
            stocks[code] = {"name": f"M{k}", "market": mkt, "last": days[-1], "series": s, "cap": (close * 100).tolist()}
            if code != "000012":  # Leave 000012 without DART corp code / financials to verify coverage logging.
                for y in range(2019, 2027):
                    accounts[f"{code}:{y}"] = {"revenue": 1000.0, "operatingIncome": 120.0, "equity": 500.0, "liabilities": 200.0}

        res = qv.run_quarterly_study(stocks, index_by_mkt, accounts, hold=60, min_value_krw=0, missing_corp_codes=["000012"])

        # Mandatory 2: Verify exact match between unpermuted _regime_returns MDD and reported quarterEndMddPct
        # when KOSPI and KOSDAQ have opposite regime signals.
        c100 = res["strategies"]["qv_lowvol_cash100"]
        c50 = res["strategies"]["qv_lowvol_cash50"]
        self.assertEqual(c100["avgWeights"], {"KOSPI": 1.0, "KOSDAQ": 0.0})
        self.assertEqual(c50["avgWeights"], {"KOSPI": 1.0, "KOSDAQ": 0.5})
        # Since KOSPI w is constant 1.0 and KOSDAQ w is constant 0.0/0.5, constWeight MDD must equal reported MDD identically!
        self.assertEqual(c100["quarterEndMddPct"], c100["constWeight"]["quarterEndMddPct"])
        self.assertEqual(c50["quarterEndMddPct"], c50["constWeight"]["quarterEndMddPct"])

        # Directly verify _regime_returns matches per-quarter reported net even with varying (KOSPI, KOSDAQ) pairs.
        sample_rows = [
            {"contrib": {"KOSPI": -10.0, "KOSDAQ": -25.0}, "weights": {"KOSPI": 1.0, "KOSDAQ": 0.0}},
            {"contrib": {"KOSPI": -15.0, "KOSDAQ": 5.0}, "weights": {"KOSPI": 1.0, "KOSDAQ": 0.0}},
            {"contrib": {"KOSPI": 4.0, "KOSDAQ": -20.0}, "weights": {"KOSPI": 0.0, "KOSDAQ": 1.0}},
            {"contrib": {"KOSPI": -12.0, "KOSDAQ": -8.0}, "weights": {"KOSPI": 1.0, "KOSDAQ": 1.0}},
        ]
        reported_nets = [r["contrib"]["KOSPI"] * r["weights"]["KOSPI"] + r["contrib"]["KOSDAQ"] * r["weights"]["KOSDAQ"] for r in sample_rows]
        test_nets = qv._regime_returns(sample_rows, [r["weights"] for r in sample_rows])
        self.assertAlmostEqual(qv._quarter_end_mdd(test_nets), qv._quarter_end_mdd(reported_nets), places=9)

        # Recommended 4: Regime strategies must NOT emit misleading judge_alpha 'status'.
        self.assertNotIn("status", c100)
        self.assertNotIn("status", c50)
        self.assertIn("tailDefenseStatus", c100)
        self.assertIn("tailDefenseStatus", c50)

        # Recommended 5: Coverage records pool, withFinancials, and missingCorpCode per quarter.
        self.assertEqual(res["coverage"]["uniqueMissingCorpCodes"], 1)
        self.assertGreater(len(res["coverage"]["quarters"]), 0)
        first_cov = res["coverage"]["quarters"][0]
        self.assertEqual(first_cov["pool"], 12)
        self.assertEqual(first_cov["withFinancials"], 11)
        self.assertEqual(first_cov["missingCorpCode"], 1)
        self.assertEqual(first_cov["soldInSealed"], 0)

    def test_study_quality_lowvol_workflow_guards_market_hours_dart_and_ledger(self):
        wf_path = os.path.join(ROOT_DIR, ".github", "workflows", "study_quality_lowvol.yml")
        self.assertTrue(os.path.exists(wf_path))
        with open(wf_path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("group: refresh-52w-training-data", text)
        self.assertIn("is_research_window", text)
        self.assertIn("OPENDART_API_KEY", text)
        self.assertIn("python scripts/quality_lowvol_study.py", text)
        self.assertIn("steps.study.outcome == 'failure'", text)
        self.assertNotIn("kis_trade_ledger.json", text)


class TestHigh52PullbackVerification(unittest.TestCase):
    """Tests for Kstock title and Track B zero-backfill t+1 forward observation ledger (items A-K)."""

    def _make_sessions(self, n=80):
        out, d = [], datetime(2027, 1, 4)
        while len(out) < n:
            if d.weekday() < 5:
                out.append(d.strftime("%Y.%m.%d"))
            d += timedelta(days=1)
        return out

    def test_a_open_and_pending_never_pruned_and_archived_stats_preserved(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(80)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        # 310 already-closed rows + 40 active OPEN/PENDING rows (> BOOK_MAX_CLOSED=300)
        prev_book = []
        for i in range(310):
            prev_book.append({
                "signalDate": sessions[0], "code": f"{i + 1:06d}", "name": f"C{i}", "market": "KOSPI",
                "tier": "A_DOUBLE_PASS", "status": "CLOSED", "entryDate": sessions[1], "entryPrice": 10000.0,
                "ret5d": 1.0, "alpha5d": 0.5, "ret20d": 2.0, "alpha20d": 1.0, "ret60d": 10.0, "alpha60d": 5.0,
            })
        for i in range(40):
            prev_book.append({
                "signalDate": sessions[65], "code": f"{5000 + i:06d}", "name": f"O{i}", "market": "KOSPI",
                "tier": "A_DOUBLE_PASS", "status": "OPEN", "entryDate": sessions[66], "entryPrice": 10000.0,
                "holdDays": 2, "lastDate": sessions[68], "lastPrice": 10100.0, "netReturnPct": 0.65,
            })

        book, archived = pb.update_pullback_book(prev_book, [], sessions, {}, idx_map, sessions[69], closed_session=sessions[69])
        open_rows = [r for r in book if r["status"] == "OPEN"]
        closed_rows = [r for r in book if r["status"] == "CLOSED"]
        self.assertEqual(len(open_rows), 40)   # zero active rows dropped
        self.assertEqual(len(closed_rows), pb.BOOK_MAX_CLOSED)
        summary = pb.summarize_pullback_book(book, archived)
        self.assertEqual(summary["counts"]["closed"], 310)
        self.assertEqual(summary["counts"]["open"], 40)
        self.assertEqual(summary["byTier"]["A_DOUBLE_PASS"]["d60"]["count"], 310)
        self.assertAlmostEqual(summary["byTier"]["A_DOUBLE_PASS"]["d60"]["avgNetPct"], 10.0, places=2)

    def test_b_intraday_run_does_not_freeze_prices_or_record_signals(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(10)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "삼성전자", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        book, arch = pb.update_pullback_book([], item, sessions, {"005930": {sessions[0]: (10000.0, 1e6)}}, idx_map, sessions[0], closed_session=sessions[0])
        self.assertEqual(len(book), 1)
        self.assertEqual(book[0]["status"], "PENDING_ENTRY")

        # Intraday run on sessions[1] while latest closed_session is still sessions[0]: MUST NOT enter or add signals.
        intraday_series = {"005930": {sessions[0]: (10000.0, 1e6), sessions[1]: (10999.0, 5e5)}}
        book_mid, arch = pb.update_pullback_book(book, item, sessions, intraday_series, idx_map, sessions[1], closed_session=sessions[0], prev_archived=arch)
        self.assertEqual(len(book_mid), 1)
        self.assertEqual(book_mid[0]["status"], "PENDING_ENTRY")
        self.assertIsNone(book_mid[0]["entryPrice"])

        # After close on sessions[1] (closed_session == sessions[1]): enters at finalized close 10500.
        closed_series = {"005930": {sessions[0]: (10000.0, 1e6), sessions[1]: (10500.0, 1e6)}}
        book_done, _ = pb.update_pullback_book(book_mid, [], sessions, closed_series, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        self.assertEqual(book_done[0]["status"], "OPEN")
        self.assertEqual(book_done[0]["entryPrice"], 10500.0)

    def test_c_missed_runs_use_exact_t1_and_checkpoint_dates(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(25)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "삼성전자", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        series = {"005930": {d: (10000.0, 1e6) for d in sessions}}
        series["005930"][sessions[1]] = (10000.0, 1e6)  # exact t+1 close
        series["005930"][sessions[6]] = (11000.0, 1e6)  # exact +5d close (+10.0% gross -> +9.65% net)
        series["005930"][sessions[10]] = (15000.0, 1e6) # day 10 close (+50% gross) must NOT contaminate ret5d!

        book, arch = pb.update_pullback_book([], item, sessions, series, idx_map, sessions[0], closed_session=sessions[0])
        # Skip days 1..9 completely and run on day 10.
        book, _ = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[10], closed_session=sessions[10], prev_archived=arch)
        self.assertEqual(book[0]["entryDate"], sessions[1])
        self.assertEqual(book[0]["entryPrice"], 10000.0)
        self.assertAlmostEqual(book[0]["ret5d"], 9.65, places=2)  # exact day 6 price, NOT day 10

    def test_d_split_adjusted_series_prevents_split_return_distortion(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(15)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "삼성전자", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        pre_split = {"005930": {sessions[0]: (10000.0, 1e6), sessions[1]: (10000.0, 1e6)}}
        book, arch = pb.update_pullback_book([], item, sessions, pre_split, idx_map, sessions[0], closed_session=sessions[0])
        book, arch = pb.update_pullback_book(book, [], sessions, pre_split, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        self.assertEqual(book[0]["entryPrice"], 10000.0)

        # 5:1 stock split occurs before day 6; newly fetched adjusted fchart series rescales both day 1 and day 6 to 2000.
        post_split = {"005930": {d: (2000.0, 5e6) for d in sessions}}
        book, _ = pb.update_pullback_book(book, [], sessions, post_split, idx_map, sessions[6], closed_session=sessions[6], prev_archived=arch)
        self.assertEqual(book[0]["entryPrice"], 2000.0)
        self.assertAlmostEqual(book[0]["ret5d"], -0.35, places=2)  # 0% gross - 0.35% cost, NOT -80.35%

    def test_e_halted_or_delisted_after_entry_closes_as_missing_and_counted(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(80)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "정지주", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        # Trades on day 0 and day 1 (t+1 entry), then halted/delisted (no traded bars) past +60 + grace (day 71).
        series = {"005930": {sessions[0]: (10000.0, 1e6), sessions[1]: (10000.0, 1e6)}}
        book, arch = pb.update_pullback_book([], item, sessions, series, idx_map, sessions[0], closed_session=sessions[0])
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        # On day 61 (within grace window), stays OPEN waiting for possible resumption/recovery.
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[61], closed_session=sessions[61], prev_archived=arch)
        self.assertEqual(book[0]["status"], "OPEN")
        # After +60 + SETTLE_GRACE_SESSIONS (day 71), closes cleanly as CLOSED_MISSING_PRICE.
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[71], closed_session=sessions[71], prev_archived=arch)
        self.assertEqual(book[0]["status"], "CLOSED_MISSING_PRICE")
        self.assertIsNone(book[0]["ret60d"])
        summary = pb.summarize_pullback_book(book, arch)
        self.assertEqual(summary["counts"]["missing"], 1)
        self.assertEqual(summary["counts"]["open"], 0)
        self.assertEqual(summary["byTier"]["ALL"]["d60"]["missing"], 1)

    def test_f_missing_index_sets_alpha_to_none(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(12)
        # KOSDAQ index missing on sessions[6]
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions if d != sessions[6]}}
        item = [{"code": "123456", "name": "코스닥주", "market": "KOSDAQ", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        series = {"123456": {d: (11000.0 if i >= 6 else 10000.0, 1e6) for i, d in enumerate(sessions)}}
        book, arch = pb.update_pullback_book([], item, sessions, series, idx_map, sessions[0], closed_session=sessions[0])
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[6], closed_session=sessions[6], prev_archived=arch)
        self.assertAlmostEqual(book[0]["ret5d"], 9.65, places=2)
        self.assertIsNone(book[0]["alpha5d"])
        summary = pb.summarize_pullback_book(book, arch)
        self.assertIsNone(summary["byTier"]["A_DOUBLE_PASS"]["d5"]["avgAlphaPct"])

    def test_l_transient_fetch_failure_recovery_and_split_fetch_failure_guard(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(75)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "복구주", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        full_series = {"005930": {d: (10000.0, 1e6) for d in sessions}}
        full_series["005930"][sessions[6]] = (11000.0, 1e6)   # +5d: +9.65% net
        full_series["005930"][sessions[61]] = (12000.0, 1e6)  # +60d: +19.65% net

        # Day 0: record PENDING_ENTRY.
        book, arch = pb.update_pullback_book([], item, sessions, full_series, idx_map, sessions[0], closed_session=sessions[0])
        # 1) t+1 (day 1) chart fetch fails (empty series): stays PENDING_ENTRY, NOT SKIPPED_NO_PRICE.
        book, arch = pb.update_pullback_book(book, [], sessions, {}, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        self.assertEqual(book[0]["status"], "PENDING_ENTRY")
        # Day 2 recovers full series: enters at exact t+1 (sessions[1]).
        book, arch = pb.update_pullback_book(book, [], sessions, full_series, idx_map, sessions[2], closed_session=sessions[2], prev_archived=arch)
        self.assertEqual(book[0]["status"], "OPEN")
        self.assertEqual(book[0]["entryDate"], sessions[1])

        # 2) +5d (day 6) chart fetch fails (empty series): ret5d stays None (NOT ret5dMissing).
        book, arch = pb.update_pullback_book(book, [], sessions, {}, idx_map, sessions[6], closed_session=sessions[6], prev_archived=arch)
        self.assertIsNone(book[0]["ret5d"])
        self.assertFalse(book[0].get("ret5dMissing"))
        # Also simulate split + partial single-day price (entryDate missing from series): MUST NOT compute -80.35%!
        partial_split = {"005930": {sessions[6]: (2000.0, 5e6)}}
        book, arch = pb.update_pullback_book(book, [], sessions, partial_split, idx_map, sessions[6], closed_session=sessions[6], prev_archived=arch)
        self.assertIsNone(book[0]["ret5d"])
        # Day 7 recovers full series: exact +5d (sessions[6]) is filled cleanly.
        book, arch = pb.update_pullback_book(book, [], sessions, full_series, idx_map, sessions[7], closed_session=sessions[7], prev_archived=arch)
        self.assertAlmostEqual(book[0]["ret5d"], 9.65, places=2)

        # 3) +60d (day 61) chart fetch fails: stays OPEN, recovers cleanly on day 62 with exact +60d close.
        book, arch = pb.update_pullback_book(book, [], sessions, {}, idx_map, sessions[61], closed_session=sessions[61], prev_archived=arch)
        self.assertEqual(book[0]["status"], "OPEN")
        book, arch = pb.update_pullback_book(book, [], sessions, full_series, idx_map, sessions[62], closed_session=sessions[62], prev_archived=arch)
        self.assertEqual(book[0]["status"], "CLOSED")
        self.assertEqual(book[0]["exitDate"], sessions[61])
        self.assertAlmostEqual(book[0]["ret60d"], 19.65, places=2)

    def test_m_halt_across_day60_settles_on_resumption_within_grace(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(75)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        item = [{"code": "005930", "name": "재개주", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 80.0, "currClose": 10000.0}]
        # Halted on sessions[58..63] (vol=0), resumes on sessions[64] at 8000 (-20.35% net).
        series = {"005930": {}}
        for i, d in enumerate(sessions):
            if 58 <= i <= 63:
                series["005930"][d] = (10000.0, 0.0)
            elif i >= 64:
                series["005930"][d] = (8000.0, 1e6)
            else:
                series["005930"][d] = (10000.0, 1e6)

        book, arch = pb.update_pullback_book([], item, sessions, series, idx_map, sessions[0], closed_session=sessions[0])
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        # Day 61 (+60d): halted during grace window -> stays OPEN, NOT CLOSED_MISSING_PRICE.
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[61], closed_session=sessions[61], prev_archived=arch)
        self.assertEqual(book[0]["status"], "OPEN")
        # Day 64: resumes trading -> settles at resumption close 8000 (-20.35% net).
        book, arch = pb.update_pullback_book(book, [], sessions, series, idx_map, sessions[64], closed_session=sessions[64], prev_archived=arch)
        self.assertEqual(book[0]["status"], "CLOSED")
        self.assertEqual(book[0]["exitDate"], sessions[64])
        self.assertEqual(book[0].get("settledNote"), "RESUMED")
        self.assertAlmostEqual(book[0]["ret60d"], -20.35, places=2)

    def test_h_j_k_tier_upgrade_skipped_counts_and_trading_isolation(self):
        import match_high52_pullback as pb

        sessions = self._make_sessions(10)
        idx_map = {"KOSPI": {d: 3000.0 for d in sessions}, "KOSDAQ": {d: 900.0 for d in sessions}}
        c_item = [{"code": "005930", "name": "승급주", "market": "KOSPI", "tier": "C_WATCH", "actionScore": 60.0, "currClose": 10000.0}]
        a_item = [{"code": "005930", "name": "승급주", "market": "KOSPI", "tier": "A_DOUBLE_PASS", "actionScore": 85.0, "currClose": 10500.0}]
        no_px_item = [{"code": "777777", "name": "정지진입불가", "market": "KOSPI", "tier": "B_TREND_READY", "actionScore": 70.0, "currClose": 5000.0}]
        # 777777 series fetched cleanly through sessions[1], with vol=0 (halted) on sessions[1] -> SKIPPED_NO_PRICE.
        series = {
            "005930": {d: (10000.0, 1e6) for d in sessions},
            "777777": {sessions[0]: (5000.0, 1e6), sessions[1]: (5000.0, 0.0)},
        }

        book, arch = pb.update_pullback_book([], c_item + no_px_item, sessions, series, idx_map, sessions[0], closed_session=sessions[0])
        book, arch = pb.update_pullback_book(book, a_item, sessions, series, idx_map, sessions[1], closed_session=sessions[1], prev_archived=arch)
        # H: C_WATCH -> A_DOUBLE_PASS upgrade during cooldown is recorded independently.
        tiers_for_005930 = {r["tier"] for r in book if r["code"] == "005930"}
        self.assertEqual(tiers_for_005930, {"C_WATCH", "A_DOUBLE_PASS"})
        # J: SKIPPED_NO_PRICE counted explicitly in summary.counts.skipped.
        summary = pb.summarize_pullback_book(book, arch)
        self.assertEqual(summary["counts"]["skipped"], 1)

        # K: Trading scripts never read performanceBook/performanceSummary/performanceArchived, and CONSTRAINTS.md documents it.
        for rel in ("scripts/kis_auto_trader.py", "scripts/match_t0_similarity.py", "scripts/evolve_quant_loop.py"):
            with open(os.path.join(ROOT_DIR, rel), encoding="utf-8") as f:
                code_text = f.read()
            self.assertNotIn("performanceBook", code_text)
            self.assertNotIn("performanceSummary", code_text)
            self.assertNotIn("performanceArchived", code_text)
        with open(os.path.join(ROOT_DIR, "CONSTRAINTS.md"), encoding="utf-8") as f:
            self.assertIn("performanceBook", f.read())

    def test_index_html_has_kstock_title_and_track_b_verification_panel(self):
        with open(os.path.join(ROOT_DIR, "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("<title>Kstock", html)
        self.assertIn("<h1>Kstock</h1>", html)
        self.assertIn('id="b-perf-summary"', html)
        self.assertIn('id="b-perf-ledger"', html)
        self.assertIn("CLOSED_MISSING_PRICE", html)
        self.assertIn("진입가 없음", html)
        self.assertIn("최근 고유", html)


if __name__ == "__main__":
    unittest.main()




