import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import growth_research as research
import low52_value_growth as dart
import supply_contracts as contracts


class GrowthTests(unittest.TestCase):
    def test_track_coverage_and_market_cap(self):
        data = dart.candidates_for_page({"candidates": [{"code": "1"}]},
                                        {"items": [{"code": "2"}, {"code": "1"}]},
                                        {"stocks": [{"code": "2", "marketValue": 800}]})
        self.assertEqual(len(data), 2)
        self.assertEqual(data[1]["marketValue"], 800)

    def test_dart_falls_back_to_last_filed_year(self):
        year = datetime.now().astimezone(research.KST).year - 1
        filed = [dict(account_nm=n, thstrm_amount=a, frmtrm_amount=b) for n, a, b in (
            ("매출액", "120", "100"), ("영업이익", "20", "15"), ("자본총계", "200", ""), ("부채총계", "50", ""))]
        asked = []

        def statements(session, params, corp_code, fs_div):
            asked.append(params["bsns_year"])
            return filed if params["bsns_year"] == year - 1 else []

        with patch.object(dart, "_corporations", return_value={"000001": "x"}), patch.object(dart, "_statements", statements):
            first = dart.collect_dart_scores([dict(code="1", marketValue=1)], "mock")
            again = dart.collect_dart_scores([dict(code="1", marketValue=1)], "mock", first)
        row = first["items"]["000001"]
        self.assertEqual((row["financialYear"], asked), (year - 1, [year, year, year - 1]))
        self.assertIsNotNone(row["valueGrowthScore"])
        self.assertEqual((again["cacheHits"], again["items"]["000001"]["financialYear"]), (1, year - 1))

    def test_snapshots_across_midnight_share_a_session(self):
        self.assertEqual(research.session_of("2026-12-23 23:50:00 KST"), "2026-12-23")
        self.assertEqual(research.session_of("2026-12-24 04:10:00 KST"), "2026-12-23")

    def test_growth_requires_cash_and_safety(self):
        r = dict(code="1", tier="C_WATCH", liqPass10Eok=True, riskBlocked=False,
                 priceDate="2026-01-01", fundamentals={"per": 10})
        a = dict(revenue=120, revenuePrev=100, operatingIncome=20, operatingIncomePrev=15,
                 equity=200, liabilities=50, operatingCash=12)
        v = dict(dart.score_fundamentals(a, 180), annualAccounts=a)
        def score():
            return research.discover([r], {"1": v}, {"1": {"priceDate": "20260101"}})["1"]["score"]
        self.assertGreater(score(), 0)
        a["operatingCash"] = -1
        self.assertIsNone(score())
        a["operatingCash"] = 12
        r["riskBlocked"] = True
        self.assertIsNone(score())

    def test_same_period_gap(self):
        a = dict(startDate="20261001", priceDate="20261030", sparkline=[100]*20)
        b = dict(a, sparkline=[100]*19+[110])
        self.assertEqual(research.sector_gap(a,b), (-10, True))
        b["startDate"] = "20261002"
        self.assertEqual(research.sector_gap(a,b), (None, False))

    def test_frozen_next_close_and_exact_horizon(self):
        days = [(datetime(2026,1,1)+timedelta(days=i)).date().isoformat() for i in range(62)]
        book = {}
        cohort = dict(universe={c:[c,"industry",[]] for c in "ABC"},
                      baseline=["B"], growth=["A"], lagging=[])
        research.advance(book,days[:1],{},days[0],cohort)
        research.advance(book,days[:2],dict(A=100,B=100,C=100),days[1],None)
        research.advance(book,days[:2],dict(A=120),days[1],None)
        research.advance(book,days[:-1],dict(A=130),days[-2],None)
        self.assertNotIn("returns",cohort)
        research.advance(book,days,dict(A=110,B=90,C=125),days[-1],None)
        result = research.review(book)
        self.assertEqual(result["comparisons"]["growth"]["excess"],20)
        self.assertEqual(result["missedReasons"],{"순위 밖":1})
        # Selected A (+10%) and baseline B (-10%) against the average of all three candidates (+8.33%).
        self.assertEqual(result["vsPool"]["growth"]["excess"],1.67)
        self.assertEqual(result["vsPool"]["baseline"]["excess"],-18.33)
        self.assertEqual(result["vsPool"]["weighted"]["days"],0)

    def test_contract_evidence_and_reverse_match(self):
        doc = "<table><tr><td>3. 계약상대방</td><td>주식회사 고객기업</td></tr></table>"
        name = contracts.customer(doc)
        self.assertEqual(name, "주식회사 고객기업")
        self.assertIsNone(contracts.customer(doc.replace(name, "공시 유보")))
        self.assertIsNone(contracts.customer(doc.replace(name, "글로벌 IT기업")))
        self.assertIsNone(contracts.customer(doc.replace(name, "해외 메모리 제조사")))
        edge = dict(code="1", customer=name, receipt="20261201000123", date="20261201", supplier="공급기업")
        market = [dict(code="2", name="고객기업")]
        links = contracts.index_contracts([edge],market)
        self.assertEqual(links["2"][0]["role"],"공급사")
        self.assertEqual(links["1"][0]["code"],"2")
        market.append(dict(code="3",name="(주)고객기업"))
        self.assertNotIn("2",contracts.index_contracts([edge],market))

    def test_correction_cancellation_and_pagination(self):
        s = Mock()
        row = dict(stock_code="000001",rcept_no="20261201000123",report_nm="단일판매ㆍ공급계약체결")
        s.get.return_value.json.side_effect = [
            dict(status="000",total_page=2,list=[row]),
            dict(status="000",total_page=2,list=[dict(row, report_nm=row["report_nm"]+"(자회사의 주요경영사항)"),
                                                 dict(row, report_nm="[정정]"+row["report_nm"]),
                                                 dict(row, report_nm="단일판매ㆍ공급계약해지")])]
        self.assertEqual(list(contracts.listings(s,"mock",datetime(2026,12,1))),[row])
