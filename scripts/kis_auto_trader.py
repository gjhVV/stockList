import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

# scripts/ 내부 모듈 import 지원
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_common import load_env, load_json, save_json, send_telegram  # noqa: E402
from evolve_quant_loop import (  # noqa: E402
    PARTIAL_1_ACTIVATE_PCT,
    PARTIAL_1_RATIO,
    PARTIAL_2_ACTIVATE_PCT,
    PARTIAL_2_RATIO,
    ROUND_TRIP_COST_PCT,
    calc_atr_and_tech,
    evaluate_exit_radar,
    fetch_live_flow_and_disclosure,
    fetch_ohlcv,
    infer_t0_price,
)
from quant_execution_core import (  # noqa: E402
    is_current_session,
    EXECUTION_POLICY,
    KRX_HOLIDAYS,
    calc_vol_targeted_budget,
    check_intraday_entry_timing,
    evaluate_stoploss_guard,
    is_krx_holiday,
    is_krx_market_hours,
)
from quant_indicators import calc_return_correlation, compute_portfolio_risk_summary  # noqa: E402
from trade_reflection_memory import recall_trade_lessons  # noqa: E402

KST = timezone(timedelta(hours=9))

SIM_JSON = "data/low52_t0_similarity.json"
AI_REPORT_JSON = "data/ai_evolver_report.json"
EVO_REPORT_JSON = "data/evolution_report.json"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
AI_DUO_BRIDGE_JSON = "data/ai_duo_bridge.json"
NEWS_SENTIMENT_JSON = "data/news_sentiment_snapshot.json"
TRADE_MEMORY_JSON = "data/trade_reflection_memory.json"
KIS_LEDGER_JSON = "data/kis_trade_ledger.json"

VTS_BASE_URL = "https://openapivts.koreainvestment.com:29443"
REAL_BASE_URL = "https://openapi.koreainvestment.com:9443"

# ── 단일 공통 전략·리스크 정책 (quant_execution_core 동기화) ──
COOLDOWN_DAYS = EXECUTION_POLICY["cooldownDays"]
MAX_CASH_ALLOC_RATIO = EXECUTION_POLICY["maxCashAllocRatio"]
MAX_PER_SECTOR = EXECUTION_POLICY["maxPerSector"]
MAX_PORTFOLIO_CORR = EXECUTION_POLICY["maxPortfolioCorr"]
CORR_HAIRCUT_TH = EXECUTION_POLICY["corrHaircutTh"]
MAX_MARKET_SPREAD_PCT = EXECUTION_POLICY["maxMarketSpreadPct"]
MAX_LIMIT_SPREAD_PCT = EXECUTION_POLICY["maxLimitSpreadPct"]
MAX_GAP_UP_PCT = EXECUTION_POLICY["maxGapUpPct"]
MAX_INTRADAY_SURGE_PCT = EXECUTION_POLICY["maxIntradaySurgePct"]
MIN_INTRADAY_VS_OPEN_PCT = EXECUTION_POLICY["minIntradayVsOpenPct"]
PYRAMID_FIRST_RATIO = EXECUTION_POLICY["pyramidFirstRatio"]
PYRAMID_ADD_RATIO = EXECUTION_POLICY["pyramidAddRatio"]
PYRAMID_MIN_PROFIT_PCT = EXECUTION_POLICY["pyramidMinProfitPct"]
PYRAMID_MAX_PROFIT_PCT = EXECUTION_POLICY["pyramidMaxProfitPct"]
ATR_TARGET_PCT = EXECUTION_POLICY["atrTargetPct"]
VOL_SIZE_MIN_MULT = EXECUTION_POLICY["volSizeMinMult"]
VOL_SIZE_MAX_MULT = EXECUTION_POLICY["volSizeMaxMult"]
PORTFOLIO_DD_REDUCE_PCT = EXECUTION_POLICY["portfolioDdReducePct"]
PORTFOLIO_DD_HALT_PCT = EXECUTION_POLICY["portfolioDdHaltPct"]


def parse_bool(val, default=True):
    if val is None or str(val).strip() == "":
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def to_float(v, default=0.0):
    try:
        n = float(str(v).replace(",", "").strip())
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def parse_account_no(raw):
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    if len(digits) >= 10:
        return digits[:8], digits[8:10]
    if len(digits) == 8:
        return digits, "01"
    return "", ""


def format_krw_short(amount):
    n = int(round(to_float(amount, 0.0)))
    if abs(n) >= 100_000_000:
        return f"{n / 100_000_000:.2f}억"
    if abs(n) >= 10_000:
        return f"{n / 10_000:,.0f}만원"
    return f"{n:,}원"


def pyramid_add_ready(r, meta):
    """Whether a held stock may get the second 40% buy. Off unless the policy turns it on."""
    if not EXECUTION_POLICY["pyramidAddEnabled"]:
        return False
    if int(meta.get("pyramidStage") or 0) != 1 or meta.get("pyramidAddDone") or meta.get("partial1Taken"):
        return False
    if not (PYRAMID_MIN_PROFIT_PCT <= to_float(r.get("pnlPct"), 0.0) <= PYRAMID_MAX_PROFIT_PCT):
        return False
    if r.get("exitSignal") != "HOLD" or to_float(r.get("exitScore"), 100.0) >= 35.0:
        return False
    return not (r.get("flowDivergence") or r.get("dangerDisclosures"))


def build_telegram_report(
    kis_env,
    dry_run,
    market_open_now,
    connection_status,
    now_str,
    account_summary,
    live_holdings,
    radar_snapshot,
    planned_orders,
    executed_orders,
    ai_report,
    circuit_breaker="NORMAL",
    stoploss_guard=None,
    port_risk_analytics=None,
):
    """매매 체결·예정 주문·매도 레이더 경보·계좌 요약을 읽기 쉬운 텔레그램 메시지로 구성"""
    if executed_orders:
        header = f"🤖 [KIS {kis_env}] 자동매매 주문 실행"
    elif dry_run:
        header = f"🧪 [KIS {kis_env}] 모의 시뮬레이션 점검 (DRY-RUN)"
    else:
        header = f"📊 [KIS {kis_env}] 장중 자동매매 점검"

    lines = [
        header,
        f"🕒 {now_str} | 상태: {connection_status}",
    ]
    if circuit_breaker and circuit_breaker != "NORMAL":
        sg_note = f" ({(stoploss_guard or {}).get('summary', '')})" if circuit_breaker == "STOPLOSS_GUARD" else ""
        lines.append(f"🛑 보호 서킷 발동: {circuit_breaker}{sg_note}")
    if not market_open_now and not dry_run:
        lines.append("⏸️ 현재 정규장 시간(09:05~15:18) 외 → 주문 보류")

    total_eval = account_summary.get("totalEvalAmt", 0)
    avail_cash = account_summary.get("cashAvailable", 0)
    gen = (ai_report or {}).get("generation") or 1
    auc = ((ai_report or {}).get("cvMetrics") or {}).get("ensembleAuc")
    ai_tag = f"Gen {gen}" + (f" (AUC {auc:.3f})" if isinstance(auc, (int, float)) else "")
    lines.append(
        f"💰 총평가 {format_krw_short(total_eval)} | 가용현금 {format_krw_short(avail_cash)} | 보유 {len(live_holdings)}종목 | AI {ai_tag}"
    )
    if isinstance(port_risk_analytics, dict) and port_risk_analytics.get("var95Pct") is not None:
        top_drv = port_risk_analytics.get("topRiskDriver") or {}
        drv_txt = f" | 최대리스크 {top_drv.get('name')}({top_drv.get('varianceSharePct')}%)" if top_drv.get("name") else ""
        lines.append(
            f"🛡️ VaR95 -{port_risk_analytics['var95Pct']:.1f}% · CVaR -{port_risk_analytics['cvar95Pct']:.1f}% | "
            f"분산효율 N_eff {port_risk_analytics.get('effHoldingsByRisk')}/{port_risk_analytics.get('effHoldingsByWeight')}{drv_txt}"
        )

    if executed_orders:
        lines.append("\n✅ 체결(전송) 주문:")
        for o in executed_orders:
            icon = "🔵" if o.get("side") == "buy" else "🔴"
            st = o.get("status", "")
            est = f" (~{format_krw_short(o['estAmount'])})" if o.get("estAmount") else ""
            drv = f"\n   AI근거: {o['aiDriversTxt']}" if o.get("aiDriversTxt") else ""
            extra = f"\n   응답: {o['msg']}" if o.get("msg") else ""
            lines.append(
                f"{icon} [{st}] {o['action']} {o['name']}({o['code']}) {o['qty']}주 @~{o['refPrice']:,}원{est}\n   사유: {o['reason']}{drv}{extra}"
            )
    elif planned_orders:
        tag = "시뮬 예정 주문 (DRY-RUN)" if dry_run else "예정 주문 (장외/보류)"
        lines.append(f"\n📝 {tag}:")
        for o in planned_orders:
            icon = "🔵" if o.get("side") == "buy" else "🔴"
            est = f" (~{format_krw_short(o['estAmount'])})" if o.get("estAmount") else ""
            drv = f"\n   AI근거: {o['aiDriversTxt']}" if o.get("aiDriversTxt") else ""
            lines.append(
                f"{icon} {o['action']} {o['name']}({o['code']}) {o['qty']}주 @~{o['refPrice']:,}원{est}\n   사유: {o['reason']}{drv}"
            )
    else:
        lines.append("\n📭 이번 회차 신규 매수·매도 주문 없음")

    alerts = [r for r in radar_snapshot if r.get("exitSignal") in ("EXIT_NOW", "TAKE_1ST", "HEAT_WARN")]
    if alerts:
        lines.append("\n🎯 보유종목 매도 레이더 경보:")
        for r in alerts[:8]:
            sig = r.get("exitSignal")
            emoji = "🚨" if sig == "EXIT_NOW" else ("💰" if sig == "TAKE_1ST" else "⚠️")
            ret = r["pnlPct"]
            lines.append(
                f"{emoji} {r['name']}({r['code']}) {ret:+.2f}% | {sig} ({r.get('exitScore', 0)}점)\n   {r.get('guide', '')}"
            )
    elif live_holdings:
        lines.append("\n📦 보유종목 현황:")
        for h in live_holdings[:6]:
            lines.append(f"- {h['name']}({h['code']}) {h['qty']}주 | 수익률 {h.get('pnlPct', 0.0):+.2f}%")

    return "\n".join(lines)


CONNECT_ATTEMPTS = 2  # the workflow then moves to another server
CONNECT_RETRY_SEC = 15


def request_new_server(exc, market_open):
    """Ask the workflow to run again on another server. Only for a failed connection before any order."""
    out = os.environ.get("GITHUB_OUTPUT")
    if not (out and market_open and os.environ.get("KIS_RETRY_LEFT") == "true"
            and isinstance(exc, requests.exceptions.ConnectTimeout)):
        return False
    with open(out, "a", encoding="utf-8") as f:
        f.write("unreachable=true\n")
    print("[WARN] KIS is unreachable from this server; the workflow will try another one")
    return True


class KISClient:
    """한국투자증권 Open API 클라이언트 (VTS 모의투자 기본, REAL 실전 지원)"""

    def __init__(self, app_key, app_secret, cano, acnt_prdt_cd, env="VTS"):
        self.app_key = app_key
        self.app_secret = app_secret
        self.cano = cano
        self.acnt_prdt_cd = acnt_prdt_cd
        self.env = "REAL" if str(env).upper() == "REAL" else "VTS"
        self.base_url = REAL_BASE_URL if self.env == "REAL" else VTS_BASE_URL
        self.token = ""
        self.sess = requests.Session()

    def _tr_id(self, action):
        table = {
            "balance": ("VTTC8434R", "TTTC8434R"),
            "psbl_order": ("VTTC8908R", "TTTC8908R"),
            "daily_ccld": ("VTTC8001R", "TTTC8001R"),
            "psbl_rvsecncl": ("VTTC8036R", "TTTC8036R"),
            "cancel": ("VTTC0803U", "TTTC0803U"),
            "buy": ("VTTC0802U", "TTTC0802U"),
            "sell": ("VTTC0801U", "TTTC0801U"),
            "price": ("FHKST01010100", "FHKST01010100"),
            "asking_price": ("FHKST01010200", "FHKST01010200"),
        }
        vts_id, real_id = table[action]
        return real_id if self.env == "REAL" else vts_id

    def authenticate(self):
        url = f"{self.base_url}/oauth2/tokenP"
        payload = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }
        # The paper server sometimes does not accept connections for a while. A connect timeout means nothing
        # was sent, so only this login step is repeated. Orders are never repeated.
        for attempt in range(CONNECT_ATTEMPTS):
            try:
                res = self.sess.post(url, json=payload, timeout=12)
                break
            except requests.exceptions.ConnectTimeout:
                if attempt == CONNECT_ATTEMPTS - 1:
                    raise
                print(f"[WARN] KIS server did not accept the connection ({attempt + 1}/{CONNECT_ATTEMPTS}); retrying")
                time.sleep(CONNECT_RETRY_SEC)
        res.raise_for_status()
        data = res.json()
        tok = data.get("access_token")
        if not tok:
            raise RuntimeError(f"KIS OAuth token missing: {data.get('msg1') or data}")
        self.token = tok
        return tok

    def _headers(self, tr_id, hashkey=""):
        h = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self.token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }
        if hashkey:
            h["hashkey"] = hashkey
        return h

    def get_hashkey(self, body):
        """KIS Open API hashkey는 선택사항. VTS /uapi/hashkey가 500 오류를 반환해도 주문은 정상 진행."""
        url = f"{self.base_url}/uapi/hashkey"
        h = {
            "content-type": "application/json; charset=utf-8",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }
        try:
            res = self.sess.post(url, headers=h, json=body, timeout=8)
            if res.ok:
                return res.json().get("HASH", "")
            print(f"[WARN] KIS hashkey optional call returned HTTP {res.status_code}; proceeding without hashkey.")
        except Exception as exc:
            print(f"[WARN] KIS hashkey optional call skipped: {exc}")
        return ""

    def get_current_price(self, code):
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
        res = self.sess.get(url, headers=self._headers(self._tr_id("price")), params=params, timeout=10)
        res.raise_for_status()
        data = res.json()
        out = data.get("output") or {}
        return {
            "price": int(to_float(out.get("stck_prpr"), 0.0)),
            "openPrice": int(to_float(out.get("stck_oprc"), 0.0)),
            "prevClose": int(to_float(out.get("stck_sdpr"), 0.0)),
            "changePct": to_float(out.get("prdy_ctrt"), 0.0),
            "volume": int(to_float(out.get("acml_vol"), 0.0)),
        }

    def get_balance(self):
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-balance"
        params = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "AFHR_FLPR_YN": "N",
            "OFL_YN": "",
            "INQR_DVSN": "02",
            "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "00",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }
        data = {}
        for attempt in range(2):
            res = self.sess.get(url, headers=self._headers(self._tr_id("balance")), params=params, timeout=12)
            res.raise_for_status()
            data = res.json()
            if data.get("rt_cd") == "0":
                break
            if attempt == 0 and str(data.get("msg_cd") or "") == "OPSQ0008":
                time.sleep(1.5)
                continue
            raise RuntimeError(f"KIS balance error: {data.get('msg_cd')} {data.get('msg1')}")

        holdings = []
        for r in (data.get("output1") or []):
            qty = int(to_float(r.get("hldg_qty"), 0.0))
            if qty <= 0:
                continue
            holdings.append({
                "code": str(r.get("pdno") or "").strip().zfill(6),
                "name": str(r.get("prdt_name") or "").strip(),
                "qty": qty,
                "sellableQty": int(to_float(r.get("ord_psbl_qty"), qty)),
                "avgPrice": to_float(r.get("pchs_avg_pric"), 0.0),
                "currPrice": int(to_float(r.get("prpr"), 0.0)),
                "evalAmt": int(to_float(r.get("evlu_amt"), 0.0)),
                "pnlPct": to_float(r.get("evlu_pfls_rt"), 0.0),
            })

        out2 = (data.get("output2") or [{}])[0]
        cash_avail = int(to_float(out2.get("prvs_rcdl_excc_amt") or out2.get("dnca_tot_amt"), 0.0))
        tot_eval = int(to_float(out2.get("tot_evlu_amt"), cash_avail))
        return {
            "cashAvailable": max(0, cash_avail),
            "depositTotal": int(to_float(out2.get("dnca_tot_amt"), 0.0)),
            "totalEvalAmt": max(0, tot_eval),
            "holdings": holdings,
        }

    def inquire_psbl_order(self, code, price=0, order_type="01"):
        """한투 공식 매수가능조회(VTTC8908R/TTTC8908R): 시장가 증거금 반영 미수없는 매수가능수량 조회"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-psbl-order"
        params = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "PDNO": code,
            "ORD_UNPR": "0" if order_type == "01" else str(int(price)),
            "ORD_DVSN": order_type,
            "CMA_EVLU_AMT_ICLD_YN": "N",
            "OVRS_ICLD_YN": "N",
        }
        try:
            res = self.sess.get(url, headers=self._headers(self._tr_id("psbl_order")), params=params, timeout=10)
            if not res.ok:
                return None
            data = res.json()
            if data.get("rt_cd") != "0":
                return None
            out = data.get("output") or {}
            return {
                "nrcvbBuyQty": int(to_float(out.get("nrcvb_buy_qty"), 0.0)),
                "nrcvbBuyAmt": int(to_float(out.get("nrcvb_buy_amt"), 0.0)),
                "ordPsblCash": int(to_float(out.get("ord_psbl_cash"), 0.0)),
            }
        except Exception:
            return None

    def inquire_asking_price(self, code):
        """한투 공식 호가/예상체결 조회(FHKST01010200): 매도1·매수1 스프레드(%) 및 잔량 불균형 점검"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-asking-price-exp-ccn"
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
        try:
            res = self.sess.get(url, headers=self._headers(self._tr_id("asking_price")), params=params, timeout=10)
            if not res.ok:
                return None
            data = res.json()
            if data.get("rt_cd") != "0":
                return None
            out1 = data.get("output1") or {}
            ask1 = int(to_float(out1.get("askp1"), 0.0))
            bid1 = int(to_float(out1.get("bidp1"), 0.0))
            tot_ask = int(to_float(out1.get("total_askp_rsqn"), 0.0))
            tot_bid = int(to_float(out1.get("total_bidp_rsqn"), 0.0))
            if ask1 <= 0 or bid1 <= 0:
                return None
            spread_pct = round(((ask1 - bid1) / bid1) * 100.0, 3)
            bid_ask_ratio = round(tot_bid / max(1, tot_ask), 2)
            return {
                "ask1": ask1,
                "bid1": bid1,
                "spreadPct": spread_pct,
                "bidAskVolRatio": bid_ask_ratio,
            }
        except Exception:
            return None

    def inquire_daily_ccld(self, date_yyyymmdd):
        """한투 공식 주식일별주문체결조회(VTTC8001R/TTTC8001R): 실체결가·체결수량 정산"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
        params = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "INQR_STRT_DT": date_yyyymmdd,
            "INQR_END_DT": date_yyyymmdd,
            "SLL_BUY_DVSN_CD": "00",
            "INQR_DVSN": "00",
            "PDNO": "",
            "CCLD_DVSN": "01",
            "ORD_GNO_BRNO": "",
            "ODNO": "",
            "INQR_DVSN_3": "00",
            "INQR_DVSN_1": "",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }
        try:
            res = self.sess.get(url, headers=self._headers(self._tr_id("daily_ccld")), params=params, timeout=10)
            if not res.ok:
                return {}
            data = res.json()
            if data.get("rt_cd") != "0":
                return {}
            fills = {}
            for row in (data.get("output1") or []):
                odno = str(row.get("odno") or "").strip()
                qty = int(to_float(row.get("tot_ccld_qty"), 0.0))
                avg_px = int(round(to_float(row.get("avg_prvs"), 0.0)))
                if odno and qty > 0 and avg_px > 0:
                    fills[odno] = {
                        "filledQty": qty,
                        "avgFillPrice": avg_px,
                        "code": str(row.get("pdno") or "").zfill(6),
                    }
            return fills
        except Exception:
            return {}

    def inquire_psbl_rvsecncl(self):
        """한투 공식 정정취소가능주문조회(VTTC8036R/TTTC8036R): 미체결 지정가 잔여 주문 목록 조회"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-psbl-rvsecncl"
        params = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
            "INQR_DVSN_1": "0",
            "INQR_DVSN_2": "0",
        }
        try:
            res = self.sess.get(url, headers=self._headers(self._tr_id("psbl_rvsecncl")), params=params, timeout=10)
            if not res.ok:
                return []
            data = res.json()
            if data.get("rt_cd") != "0":
                return []
            out = []
            for row in (data.get("output") or []):
                psbl_qty = int(to_float(row.get("psbl_qty"), 0.0))
                if psbl_qty <= 0:
                    continue
                sll_buy = str(row.get("sll_buy_dvsn_cd") or "")
                out.append({
                    "orgNo": str(row.get("ord_gno_brno") or "").strip(),
                    "orderNo": str(row.get("odno") or "").strip(),
                    "code": str(row.get("pdno") or "").zfill(6),
                    "name": str(row.get("prdt_name") or row.get("pdno") or "").strip(),
                    "psblQty": psbl_qty,
                    "side": "buy" if sll_buy == "02" else "sell",
                    "orderPrice": int(to_float(row.get("ord_unpr"), 0.0)),
                })
            return out
        except Exception:
            return []

    def cancel_order(self, org_no, order_no):
        """한투 공식 주문 취소(VTTC0803U/TTTC0803U): 미체결 잔량 전량 취소하여 묶인 현금 즉시 해제"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-rvsecncl"
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "KRX_FWDG_ORD_ORGNO": str(org_no or ""),
            "ORGN_ODNO": str(order_no or ""),
            "ORD_DVSN": "00",
            "RVSE_CNCL_DVSN_CD": "02",
            "ORD_QTY": "0",
            "ORD_UNPR": "0",
            "QTY_ALL_ORD_YN": "Y",
        }
        hk = self.get_hashkey(body)
        try:
            res = self.sess.post(url, headers=self._headers(self._tr_id("cancel"), hashkey=hk), json=body, timeout=12)
            data = res.json() if res.ok else {}
            ok = res.ok and data.get("rt_cd") == "0"
            return {"ok": ok, "msg": data.get("msg1") or f"HTTP {res.status_code}"}
        except Exception as exc:
            return {"ok": False, "msg": str(exc)[:160]}

    def place_cash_order(self, side, code, qty, order_type="01", price=0):
        """side: 'buy' or 'sell', order_type: '01'=시장가, '00'=지정가"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash"
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "PDNO": code,
            "ORD_DVSN": order_type,
            "ORD_QTY": str(int(qty)),
            "ORD_UNPR": "0" if order_type == "01" else str(int(price)),
        }
        hk = self.get_hashkey(body)
        try:
            res = self.sess.post(url, headers=self._headers(self._tr_id(side), hashkey=hk), json=body, timeout=12)
            try:
                data = res.json()
            except ValueError:
                data = {}
            if not res.ok:
                msg = data.get("msg1") or f"HTTP {res.status_code}: {res.text[:160]}"
                return {
                    "ok": False,
                    "orderNo": "",
                    "orderTime": "",
                    "msgCode": data.get("msg_cd") or f"HTTP_{res.status_code}",
                    "msg": msg,
                }
            ok = data.get("rt_cd") == "0"
            out = data.get("output") or {}
            return {
                "ok": ok,
                "orderNo": out.get("ODNO") or "",
                "orderTime": out.get("ORD_TMD") or "",
                "msgCode": data.get("msg_cd") or "",
                "msg": data.get("msg1") or "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "orderNo": "",
                "orderTime": "",
                "msgCode": "EXCEPTION",
                "msg": str(exc)[:200],
            }


def check_portfolio_correlation(cand_code, held_codes, ohlcv_cache):
    """기존 보유 종목들과의 60일 수익률 상관계수 최댓값 계산 (PyPortfolioOpt 분산 원리)"""
    if not held_codes:
        return 0.0, None
    if cand_code not in ohlcv_cache:
        ohlcv_cache[cand_code] = fetch_ohlcv(cand_code, count=70)
    cand_rows = ohlcv_cache.get(cand_code) or []
    if len(cand_rows) < 20:
        return 0.0, None
    max_corr = 0.0
    max_peer = None
    for h_code in held_codes:
        if h_code == cand_code:
            continue
        if h_code not in ohlcv_cache:
            ohlcv_cache[h_code] = fetch_ohlcv(h_code, count=70)
        h_rows = ohlcv_cache.get(h_code) or []
        c_val = calc_return_correlation(cand_rows, h_rows, window=60)
        if c_val is not None and c_val > max_corr:
            max_corr = c_val
            max_peer = h_code
    return round(max_corr, 3), max_peer


def select_buy_candidates(
    sim_data, ai_report, evo_report, existing_codes, cooldown_codes, max_picks,
    sector_counts=None, duo_bridge=None, news_snap=None, trade_memory=None,
):
    """A_DOUBLE_PASS 최우선 + AI OOS 예측승률 + 업종 집중도(최대 2종목) + 가치함정/AI-Duo/뉴스악재/회고메모리 선별"""
    regime_gate = (evo_report.get("regimeGate") or {})
    evolved_params = (ai_report.get("evolvedParams") or {})
    min_ai_prob = float(evolved_params.get("minAiWinProbPct") or 52.0)
    ai_model_validated = bool(ai_report.get("aiScoreValidated") and sim_data.get("aiModelScoreValidated"))

    duo_buy_map = (duo_bridge or {}).get("buyConsensusMap") or {}
    duo_peak_map = (duo_bridge or {}).get("peakExitAlertMap") or {}
    news_by_code = (news_snap or {}).get("byCode") or {}
    ai_top_map = {str(x.get("code")): x for x in (ai_report.get("aiTopPicks") or []) if x.get("code")}
    items = sim_data.get("items") or []

    eligible = []
    for it in items:
        code = str(it.get("code") or "")
        if not code or code in existing_codes or code in cooldown_codes:
            continue
        if (
            it.get("riskBlocked")
            or it.get("valueTrapBlocked")
            or (it.get("bullBear") or {}).get("valueTrapBlocked")
            or not it.get("liqPass10Eok")
        ):
            continue
        if it.get("tier") != "A_DOUBLE_PASS":
            continue
        if it.get("entryZone") == "OVERHEATED":
            continue
        # AI-Duo 독립 고점경고(risk>=50) 종목은 신규 매수 회피
        duo_pk = duo_peak_map.get(code) or it.get("aiDuoPeakExit") or {}
        if to_float(duo_pk.get("peakRiskScore"), 0.0) >= 50.0:
            continue
        # 네이버 속보 뉴스 치명적 악재(유상증자·CB·횡령·어닝쇼크 등) 신규 매수 차단
        ns = news_by_code.get(code) or it.get("newsSentiment") or {}
        if ns.get("riskBlocked"):
            continue

        mkt = str(it.get("market") or "KOSPI").upper()
        if regime_gate.get(mkt, "NEUTRAL") == "RISK_OFF":
            continue

        wd = it.get("watchdog") or {}
        pz = wd.get("priceZ20")
        if pz is not None and to_float(pz, 0.0) >= 2.5:
            continue

        ai_prob = (
            to_float(it.get("aiWinProbPct"), to_float((ai_top_map.get(code) or {}).get("aiWinProbPct")))
            if ai_model_validated else None
        )
        wd_confluence = (
            wd.get("sqzState") == "RELEASE_UP"
            and wd.get("waveletRegime") == "TREND"
            and to_float(it.get("actionScore"), 0.0) >= 75.0
        )
        if ai_model_validated:
            eff_min_prob = max(45.0, min_ai_prob - 5.0) if wd_confluence else min_ai_prob
            if ai_prob is None or ai_prob < eff_min_prob:
                continue

        ai_rank = (
            to_float(it.get("aiRankScore"), to_float(it.get("actionScore"), 0.0))
            if ai_model_validated else to_float(it.get("actionScore"), 0.0)
        )
        if code in duo_buy_map or it.get("aiDuoConsensus"):
            ai_rank = round(ai_rank + 3.0, 1)  # 양대 독립 AI 교차합의 우선순위 가산
        if ns.get("grade") == "CATALYST":
            ai_rank = round(ai_rank + 1.5, 1)  # 호재 뉴스 촉매 우선순위 가산
        mem_rec = recall_trade_lessons(it, trade_memory)
        if mem_rec.get("rankDelta"):
            ai_rank = round(ai_rank + float(mem_rec["rankDelta"]), 1)
        eligible.append((ai_rank, ai_prob, it, ai_top_map.get(code) or {}))

    eligible.sort(key=lambda x: (-x[0], -(x[1] if x[1] is not None else 0.0)))

    # 동일 업종 최대 MAX_PER_SECTOR(2종목) 집중도 제한 적용
    sec_cnt = dict(sector_counts or {})
    selected = []
    for tup in eligible:
        if len(selected) >= max_picks:
            break
        it = tup[2]
        sec = str(((it.get("fundamentals") or {}).get("sectorName")) or "").strip()
        if sec and sec_cnt.get(sec, 0) >= MAX_PER_SECTOR:
            continue
        if sec:
            sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
        selected.append(tup)
    return selected


def main():
    load_env()
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    kis_env = str(os.environ.get("KIS_ENV", "VTS")).strip().upper()
    dry_run = parse_bool(os.environ.get("KIS_DRY_RUN"), default=True)
    run_mode = str(os.environ.get("KIS_MODE", "full")).strip().lower()
    per_stock_budget = int(to_float(os.environ.get("KIS_PER_STOCK_BUDGET"), 1_500_000))
    max_open_holdings = int(to_float(os.environ.get("KIS_MAX_OPEN_HOLDINGS"), 6))
    max_new_buys = int(to_float(os.environ.get("KIS_MAX_NEW_BUYS_PER_DAY"), 2))

    # 실전 계좌 이중 안전 확인
    if kis_env == "REAL" and not dry_run:
        if os.environ.get("KIS_CONFIRM_REAL", "").strip() != "YES_I_UNDERSTAND":
            print("[SAFETY BLOCK] KIS_ENV=REAL requires KIS_CONFIRM_REAL=YES_I_UNDERSTAND. Forcing dry_run=True.")
            dry_run = True

    app_key = os.environ.get("KIS_APP_KEY", "").strip()
    app_secret = os.environ.get("KIS_APP_SECRET", "").strip()
    cano, acnt_prdt = parse_account_no(os.environ.get("KIS_ACCOUNT_NO", ""))
    has_creds = bool(app_key and app_secret and cano)

    sim_data = load_json(SIM_JSON, {})
    sim_map = {str(r.get("code")): r for r in (sim_data.get("items") or []) if r.get("code")}
    ai_report = load_json(AI_REPORT_JSON, {})
    evo_report = load_json(EVO_REPORT_JSON, {})
    deep_data = load_json(DEEP_FLOW_JSON, {})
    deep_map = {str(p.get("code")): p for p in (deep_data.get("picks") or []) if p.get("code")}
    duo_bridge = load_json(AI_DUO_BRIDGE_JSON, {})
    duo_buy_map = duo_bridge.get("buyConsensusMap") or {}
    duo_peak_map = duo_bridge.get("peakExitAlertMap") or {}
    news_snap = load_json(NEWS_SENTIMENT_JSON, {})
    trade_memory = load_json(TRADE_MEMORY_JSON, {})

    ledger_unreadable = os.path.exists(KIS_LEDGER_JSON) and load_json(KIS_LEDGER_JSON) is None
    ledger = load_json(KIS_LEDGER_JSON, {
        "env": kis_env,
        "accountSummary": {},
        "positions": {},
        "orders": [],
        "closedTrades": [],
    })
    pos_meta_map = ledger.get("positions") if isinstance(ledger.get("positions"), dict) else {}
    order_log = list(ledger.get("orders") or [])
    closed_trades = list(ledger.get("closedTrades") or [])

    market_open_now = is_krx_market_hours(now_kst)
    can_send_live = has_creds and (not dry_run) and market_open_now

    client = None
    api_failed = False
    retry_elsewhere = False
    account_summary = ledger.get("accountSummary") or {
        "cashAvailable": 10_000_000,
        "depositTotal": 10_000_000,
        "totalEvalAmt": 10_000_000,
        "holdingsCount": 0,
        "source": "dry_run_estimate",
    }
    live_holdings = list(ledger.get("liveHoldings") or [])
    connection_status = "DRY_RUN_NO_CREDS"

    if has_creds:
        try:
            client = KISClient(app_key, app_secret, cano, acnt_prdt, env=kis_env)
            client.authenticate()
            bal = client.get_balance()
            live_holdings = bal["holdings"]
            account_summary = {
                "cashAvailable": bal["cashAvailable"],
                "depositTotal": bal["depositTotal"],
                "totalEvalAmt": bal["totalEvalAmt"],
                "holdingsCount": len(live_holdings),
                "source": f"KIS_{kis_env}_LIVE",
            }
            connection_status = f"CONNECTED_{kis_env}" + ("_LIVE_ORDER" if can_send_live else "_DRY_OR_CLOSED")
        except Exception as exc:
            api_failed = True
            client = None
            can_send_live = False
            connection_status = f"API_ERROR: {str(exc)[:120]}"
            print(f"[WARN] KIS API connection failed (preserving prior holdings & blocking orders): {exc}")
            retry_elsewhere = request_new_server(exc, market_open_now)
            # GitHub's backup schedules can start hours late. Nothing is traded then, so a timeout needs no alarm.
            late_backup = (not market_open_now and os.environ.get("KIS_TRIGGER") == "scheduled"
                           and isinstance(exc, requests.exceptions.ConnectTimeout))
            if not retry_elsewhere and not late_backup:
                send_telegram(f"⚠️ [KIS {kis_env}] API 연결 실패 (보유종목 보존·주문 차단): {str(exc)[:200]}")

    # 당일 이미 실행한 (code, action) 중복 방지 세트
    done_today = {
        (str(o.get("code")), str(o.get("action")))
        for o in order_log
        if str(o.get("date")) == today_str and o.get("status") in ("FILLED", "SENT")
    }
    buys_today = sum(
        1 for o in order_log
        if str(o.get("date")) == today_str and o.get("action") == "BUY" and o.get("status") in ("FILLED", "SENT")
    )

    planned_orders = []
    executed_orders = []
    radar_snapshot = []

    # ── 1) 보유 종목 매도 레이더 점검 및 자동 매도 ──
    live_codes = {h["code"] for h in live_holdings}
    for h in live_holdings:
        code = h["code"]
        meta = pos_meta_map.setdefault(code, {
            "code": code,
            "name": h["name"],
            "market": (sim_map.get(code) or {}).get("market", "KOSPI"),
            "track": "KIS_PAPER",
            "entryDate": today_str,
            "entryPrice": round(h["avgPrice"], 1),
            "entryT0Price": int(infer_t0_price(sim_map.get(code))),
            "maxClose": max(h["avgPrice"], h["currPrice"]),
            "mfePct": max(0.0, h["pnlPct"]),
            "maePct": min(0.0, h["pnlPct"]),
            "remainingWeight": 1.0,
            "partial1Taken": False,
            "partial2Taken": False,
            "breakevenLocked": False,
            "partialExits": [],
            "entryFeatures": {},
        })
        meta["name"] = h["name"] or meta.get("name", code)
        meta["entryPrice"] = round(h["avgPrice"], 1) if h["avgPrice"] > 0 else meta["entryPrice"]
        curr_px = h["currPrice"]
        if curr_px <= 0:
            continue

        entry_px = float(meta["entryPrice"])
        gross_ret = round(((curr_px - entry_px) / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
        meta["maxClose"] = max(float(meta.get("maxClose") or entry_px), float(curr_px))
        meta["mfePct"] = round(max(float(meta.get("mfePct") or 0.0), gross_ret), 2)
        meta["maePct"] = round(min(float(meta.get("maePct") or 0.0), gross_ret), 2)

        rows = fetch_ohlcv(code, count=80)
        tech = calc_atr_and_tech(rows, len(rows) - 1) if rows else {}
        live_flow = fetch_live_flow_and_disclosure(code, now_kst)
        try:
            d0 = datetime.strptime(str(meta.get("entryDate") or today_str)[:10], "%Y-%m-%d").date()
            hold_td = max(0, int((now_kst.date() - d0).days * 5 / 7))
        except ValueError:
            hold_td = 0

        radar = evaluate_exit_radar(meta, curr_px, gross_ret, meta["maxClose"], hold_td, tech, live_flow, deep_map.get(code))
        meta["lastPrice"] = curr_px
        meta["grossRetPct"] = gross_ret
        meta["exitScore"] = radar["exitScore"]
        meta["exitSignal"] = radar["exitSignal"]
        meta["exitActionGuide"] = radar["exitActionGuide"]
        meta["effectiveStopPrice"] = radar["effectiveStopPrice"]
        meta["effectiveStopLabel"] = radar["effectiveStopLabel"]
        meta["waveletRatio"] = radar.get("waveletRatio")
        meta["waveletRegime"] = radar.get("waveletRegime")
        meta["priceZ20"] = radar.get("priceZ20")
        meta["sqzState"] = radar.get("sqzState")

        radar_snapshot.append({
            "code": code,
            "name": meta["name"],
            "entryDate": meta.get("entryDate") or today_str,
            "holdDays": hold_td,
            "qty": h["qty"],
            "avgPrice": entry_px,
            "currPrice": curr_px,
            "pnlPct": gross_ret,
            "remainingWeight": float(meta.get("remainingWeight") if meta.get("remainingWeight") is not None else 1.0),
            "partial1Taken": bool(meta.get("partial1Taken")),
            "breakevenLocked": bool(meta.get("breakevenLocked")),
            "exitSignal": radar["exitSignal"],
            "exitScore": radar["exitScore"],
            "exitSignals": radar["exitReasons"],
            "effectiveStopPrice": radar["effectiveStopPrice"],
            "effectiveStopLabel": radar["effectiveStopLabel"],
            "ma20DistPct": radar["ma20DistPct"],
            "atr20Pct": radar["atr20Pct"],
            "latestDual5d": radar["dual5dIntensity"],
            "consecDualSellDays": radar["consecDualSellDays"],
            "indivBuyStreak": radar["indivBuyStreak"],
            "winnerRiding": radar["winnerRiding"],
            "aiDuoPeakWarning": duo_peak_map.get(code),
            "flowDivergence": bool(radar.get("flowDivergence")),
            "dangerDisclosures": radar.get("dangerDisclosures") or [],
            "pyramidStage": int(meta.get("pyramidStage") or 0),
            "waveletRatio": radar.get("waveletRatio"),
            "waveletRegime": radar.get("waveletRegime"),
            "sqzState": radar.get("sqzState"),
            "priceZ20": radar.get("priceZ20"),
            "guide": radar["exitActionGuide"],
        })

        if run_mode not in ("full", "sell_only"):
            continue
        sellable = int(h["sellableQty"])
        if sellable <= 0:
            continue

        sell_action = None
        sell_qty = 0
        sell_reason = ""
        if radar["exitSignal"] == "EXIT_NOW":
            sell_action = "SELL_ALL"
            sell_qty = sellable
            sell_reason = radar["hardExitReason"] or f"EXIT_SCORE({radar['exitScore']})"
        elif radar["exitSignal"] == "TAKE_1ST" and not meta.get("partial1Taken"):
            sell_action = "SELL_PARTIAL_1"
            sell_qty = max(1, int(math.floor(sellable * PARTIAL_1_RATIO)))
            sell_reason = f"PARTIAL_1(+{PARTIAL_1_ACTIVATE_PCT:.0f}%)"
        elif (
            radar["exitSignal"] == "HEAT_WARN"
            and meta.get("partial1Taken")
            and not meta.get("partial2Taken")
            and (gross_ret >= PARTIAL_2_ACTIVATE_PCT or (gross_ret >= 15.0 and (radar["exitScore"] >= 60.0 or radar["flowDivergence"])))
        ):
            sell_action = "SELL_PARTIAL_2"
            sell_qty = max(1, int(math.floor(sellable * PARTIAL_2_RATIO)))
            sell_reason = f"PARTIAL_2(HEAT/{radar['exitScore']})"

        if not sell_action or sell_qty <= 0 or (code, sell_action) in done_today:
            continue

        order_rec = {
            "time": now_str,
            "date": today_str,
            "env": kis_env,
            "action": sell_action,
            "side": "sell",
            "code": code,
            "name": meta["name"],
            "qty": sell_qty,
            "refPrice": curr_px,
            "reason": sell_reason,
            "exitScore": radar["exitScore"],
            "status": "DRY_RUN",
        }
        planned_orders.append(order_rec)

        if can_send_live and client:
            res = client.place_cash_order("sell", code, sell_qty, order_type="01")
            order_rec["status"] = "SENT" if res["ok"] else "FAILED"
            order_rec["orderNo"] = res["orderNo"]
            order_rec["msg"] = res["msg"]
            executed_orders.append(order_rec)
            order_log.append(order_rec)
            done_today.add((code, sell_action))
            if res["ok"]:
                net_r = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
                if sell_action == "SELL_PARTIAL_1":
                    meta["partial1Taken"] = True
                    meta["breakevenLocked"] = True
                    meta["remainingWeight"] = round(max(0.0, float(meta.get("remainingWeight", 1.0)) - PARTIAL_1_RATIO), 2)
                elif sell_action == "SELL_PARTIAL_2":
                    meta["partial2Taken"] = True
                    meta["remainingWeight"] = round(max(0.0, float(meta.get("remainingWeight", 0.65)) - PARTIAL_2_RATIO), 2)
                elif sell_action == "SELL_ALL":
                    closed_trades.append({
                        "code": code,
                        "name": meta["name"],
                        "market": meta.get("market", "KOSPI"),
                        "entryDate": meta.get("entryDate"),
                        "exitDate": today_str,
                        "entryPrice": entry_px,
                        "exitPrice": curr_px,
                        "finalRetPct": net_r,
                        "mfePct": meta.get("mfePct"),
                        "maePct": meta.get("maePct"),
                        "exitReason": sell_reason,
                        "entryFeatures": meta.get("entryFeatures") or {},
                    })
                    pos_meta_map.pop(code, None)
            time.sleep(0.25)

    # ── 2) 포트폴리오 낙폭 서킷브레이커 & Freqtrade StoplossGuard & 업종 집중도 점검 ──
    curr_eval = int(to_float(account_summary.get("totalEvalAmt"), 0.0))
    prev_risk = ledger.get("portfolioRisk") if isinstance(ledger.get("portfolioRisk"), dict) else {}
    prev_peak = int(to_float(prev_risk.get("peakEquity"), 0.0))
    peak_equity = max(prev_peak, curr_eval) if curr_eval > 0 else prev_peak
    dd_pct = round(((curr_eval - peak_equity) / peak_equity) * 100.0, 2) if peak_equity > 0 and curr_eval > 0 else 0.0
    stoploss_guard = evaluate_stoploss_guard(closed_trades, today_str)

    if dd_pct <= PORTFOLIO_DD_HALT_PCT:
        cb_state, dd_scale = "HALT_NEW_BUYS", 0.0
    elif stoploss_guard["triggered"]:
        cb_state, dd_scale = "STOPLOSS_GUARD", 0.0
    elif dd_pct <= PORTFOLIO_DD_REDUCE_PCT:
        cb_state, dd_scale = "REDUCED_50", 0.5
    else:
        cb_state, dd_scale = "NORMAL", 1.0

    # 미체결 매수 지정가 자동 정리 (이전 회차 미체결로 묶인 현금 즉시 해제)
    stale_canceled = []
    if can_send_live and client and run_mode in ("full", "buy_only"):
        open_unfilled = client.inquire_psbl_rvsecncl()
        for uo in open_unfilled:
            if uo.get("side") != "buy":
                continue
            cres = client.cancel_order(uo["orgNo"], uo["orderNo"])
            if cres["ok"]:
                stale_canceled.append({
                    "code": uo["code"],
                    "name": uo["name"],
                    "orderNo": uo["orderNo"],
                    "psblQty": uo["psblQty"],
                })
                order_log.append({
                    "time": now_str,
                    "date": today_str,
                    "env": kis_env,
                    "action": "CANCEL_STALE",
                    "side": "cancel",
                    "code": uo["code"],
                    "name": uo["name"],
                    "qty": uo["psblQty"],
                    "refPrice": uo["orderPrice"],
                    "reason": "이전 회차 미체결 지정가 자동 취소(현금 해제)",
                    "status": "SENT",
                    "orderNo": uo["orderNo"],
                    "msg": cres["msg"],
                })
            time.sleep(0.25)
        if stale_canceled:
            time.sleep(0.4)
            try:
                bal_ref = client.get_balance()
                account_summary["cashAvailable"] = bal_ref["cashAvailable"]
                account_summary["depositTotal"] = bal_ref["depositTotal"]
                account_summary["totalEvalAmt"] = bal_ref["totalEvalAmt"]
            except Exception as exc:
                print(f"[WARN] Post-cancel balance refresh failed: {exc}")

    # 현재 보유 종목 업종별 카운트 (동일 업종 최대 MAX_PER_SECTOR=2 제한)
    sector_counts = {}
    for code in live_codes:
        m = pos_meta_map.get(code) or {}
        sec = str(m.get("sectorName") or ((sim_map.get(code) or {}).get("fundamentals") or {}).get("sectorName") or "").strip()
        if sec:
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # ── 3) A_DOUBLE_PASS + AI 승률 + 업종 분산 + 변동성 역가중 자동 매수 ──
    cooldown_cutoff = (now_kst.date() - timedelta(days=COOLDOWN_DAYS)).strftime("%Y-%m-%d")
    cooldown_codes = {
        str(t.get("code")) for t in closed_trades
        if str(t.get("exitDate") or "") >= cooldown_cutoff
    }
    remaining_slots = max(0, max_open_holdings - len(live_codes))
    remaining_buys = max(0, max_new_buys - buys_today)
    stale_candidates = not is_current_session(sim_data.get("sourceUpdatedAt") or sim_data.get("updatedAt"), now_kst)
    if stale_candidates:
        print("[WARN] Candidate data is older than the last session: new buys halted, sells continue")
    if ledger_unreadable:
        print("[WARN] KIS ledger is unreadable, so past orders are unknown: new buys halted, sells continue")
    buys_halted = (
        api_failed or stale_candidates or ledger_unreadable or (cb_state in ("HALT_NEW_BUYS", "STOPLOSS_GUARD"))
    )
    pick_limit = 0 if buys_halted else min(remaining_slots, remaining_buys)

    corr_ohlcv_cache = {}
    corr_blocked = []
    spread_blocked = []
    intraday_blocked = []
    held_for_corr = list(live_codes)
    avail_cash = int(account_summary.get("cashAvailable") or 0)

    # ── 2.5) 상승 확인 2차 피라미딩(불타기 40% 추가 매수 — 하락 물타기 절대 금지) ──
    if run_mode in ("full", "buy_only") and not buys_halted and avail_cash > 0:
        for r in radar_snapshot:
            code = r["code"]
            meta = pos_meta_map.get(code)
            if not meta or not pyramid_add_ready(r, meta):
                continue
            if (code, "PYRAMID_ADD") in done_today or (code, "BUY") in done_today:
                continue

            ref_px = int(r.get("currPrice") or 0)
            order_type = "01"
            order_px = 0
            spread_pct = None
            if client and has_creds:
                try:
                    q = client.get_current_price(code)
                    if q["price"] > 0:
                        ref_px = q["price"]
                    ok_timing, t_reason, _ = check_intraday_entry_timing(
                        q["price"], q.get("openPrice"), q.get("prevClose"), q.get("changePct")
                    )
                    if not ok_timing:
                        intraday_blocked.append({"code": code, "name": r["name"], "stage": "PYRAMID_ADD", "reason": t_reason})
                        continue
                except Exception:
                    pass
                ob = client.inquire_asking_price(code)
                if ob:
                    spread_pct = ob["spreadPct"]
                    if spread_pct > MAX_LIMIT_SPREAD_PCT:
                        spread_blocked.append({"code": code, "name": r["name"], "spreadPct": spread_pct})
                        continue
                    if spread_pct > MAX_MARKET_SPREAD_PCT and ob["ask1"] > 0:
                        order_type = "00"
                        order_px = ob["ask1"]
                        ref_px = ob["ask1"]
            if ref_px <= 0:
                continue

            target_b = int(to_float(meta.get("targetBudgetKrw"), per_stock_budget))
            add_budget = int(round(target_b * PYRAMID_ADD_RATIO * dd_scale))
            alloc_cap = min(add_budget, int(avail_cash * MAX_CASH_ALLOC_RATIO))
            add_qty = alloc_cap // ref_px
            if client and has_creds and add_qty > 0:
                psbl = client.inquire_psbl_order(code, price=order_px, order_type=order_type)
                if psbl and psbl["nrcvbBuyQty"] >= 0:
                    add_qty = min(add_qty, psbl["nrcvbBuyQty"])
            if add_qty <= 0:
                continue

            ord_tag = f"지정가({order_px:,})" if order_type == "00" else "시장가"
            add_rec = {
                "time": now_str,
                "date": today_str,
                "env": kis_env,
                "action": "PYRAMID_ADD",
                "side": "buy",
                "code": code,
                "name": r["name"],
                "sectorName": meta.get("sectorName") or "",
                "qty": int(add_qty),
                "refPrice": ref_px,
                "orderType": order_type,
                "orderPrice": order_px,
                "spreadPct": spread_pct,
                "estAmount": int(add_qty * ref_px),
                "reason": f"상승확인 2차 피라미딩40% (수익 {r['pnlPct']:+.1f}%, Exit {r.get('exitScore', 0)}점, {ord_tag})",
                "status": "DRY_RUN",
            }
            planned_orders.append(add_rec)

            if can_send_live and client:
                res = client.place_cash_order("buy", code, add_qty, order_type=order_type, price=order_px)
                add_rec["status"] = "SENT" if res["ok"] else "FAILED"
                add_rec["orderNo"] = res["orderNo"]
                add_rec["msg"] = res["msg"]
                executed_orders.append(add_rec)
                order_log.append(add_rec)
                done_today.add((code, "PYRAMID_ADD"))
                if res["ok"]:
                    avail_cash = max(0, avail_cash - int(add_qty * ref_px))
                    meta["pyramidStage"] = 2
                    meta["pyramidAddDone"] = True
                    meta["pyramidAddDate"] = today_str
                    meta["pyramidAddPrice"] = ref_px
                time.sleep(0.6)

    if run_mode in ("full", "buy_only") and pick_limit > 0:
        # 상관계수/호가/장중타이밍 차단 여유분까지 넉넉히 후보 추출
        buy_cands = select_buy_candidates(
            sim_data, ai_report, evo_report, live_codes, cooldown_codes, pick_limit + 4,
            sector_counts=sector_counts, duo_bridge=duo_bridge,
            news_snap=news_snap, trade_memory=trade_memory,
        )
        selected_buy_cnt = 0

        for ai_rank, ai_prob, it, ai_rec in buy_cands:
            ai_prob_txt = f"{ai_prob:.1f}%" if ai_prob is not None else "미검증"
            if selected_buy_cnt >= pick_limit:
                break
            code = it["code"]
            if (code, "BUY") in done_today:
                continue

            # 60일 수익률 상관계수 분산 가드 (PyPortfolioOpt 원리)
            max_corr, corr_peer = check_portfolio_correlation(code, held_for_corr, corr_ohlcv_cache)
            if max_corr >= MAX_PORTFOLIO_CORR:
                corr_blocked.append({"code": code, "name": it.get("name") or code, "maxCorr": max_corr, "peer": corr_peer})
                continue
            corr_mult = 0.80 if max_corr >= CORR_HAIRCUT_TH else 1.0

            ref_px = int(it.get("currClose") or 0)
            order_type = "01"  # 기본 시장가
            order_px = 0
            spread_pct = None
            bid_ask_ratio = None
            if client and has_creds:
                try:
                    q = client.get_current_price(code)
                    if q["price"] > 0:
                        ref_px = q["price"]
                    # 장중 시가 갭상승(+5%↑) / 급등(+7%↑) / 시가대비 음봉투매(-3%↓) 진입 차단
                    ok_timing, t_reason, _ = check_intraday_entry_timing(
                        q["price"], q.get("openPrice"), q.get("prevClose"), q.get("changePct")
                    )
                    if not ok_timing:
                        intraday_blocked.append({"code": code, "name": it.get("name") or code, "stage": "BUY_1ST", "reason": t_reason})
                        continue
                except Exception:
                    pass
                # 한투 공식 호가 스프레드 점검 (얇은 호가 시장가 슬리피지 방어)
                ob = client.inquire_asking_price(code)
                if ob:
                    spread_pct = ob["spreadPct"]
                    bid_ask_ratio = ob["bidAskVolRatio"]
                    if spread_pct > MAX_LIMIT_SPREAD_PCT:
                        spread_blocked.append({"code": code, "name": it.get("name") or code, "spreadPct": spread_pct})
                        continue
                    if spread_pct > MAX_MARKET_SPREAD_PCT and ob["ask1"] > 0:
                        order_type = "00"  # 지정가 전환 (매도1호가)
                        order_px = ob["ask1"]
                        ref_px = ob["ask1"]
            if ref_px <= 0:
                continue

            # ATR(20일 변동폭) 역가중 + 상관계수 HRP 감량 + 낙폭 서킷브레이커 → 1차 선발대 60% 투입
            est_atr = to_float((it.get("features") or {}).get("pre20_avg_range_pct"), ATR_TARGET_PCT)
            vol_budget, vol_mult = calc_vol_targeted_budget(per_stock_budget, est_atr, dd_scale=dd_scale * corr_mult)
            first_budget = int(round(vol_budget * PYRAMID_FIRST_RATIO))
            alloc_cap = min(first_budget, int(avail_cash * MAX_CASH_ALLOC_RATIO))
            qty = alloc_cap // ref_px

            # 한투 공식 매수가능조회(VTTC8908R, 미수없는 수량)로 증거금 초과 방지
            if client and has_creds and qty > 0:
                psbl = client.inquire_psbl_order(code, price=order_px, order_type=order_type)
                if psbl and psbl["nrcvbBuyQty"] >= 0:
                    qty = min(qty, psbl["nrcvbBuyQty"])
            if qty <= 0:
                continue

            sec_name = str(((it.get("fundamentals") or {}).get("sectorName")) or "").strip()
            drv_list = it.get("aiDrivers") or ai_rec.get("aiDrivers") or []
            drv_txt = ", ".join(
                f"{d['label']}({d['impactPct']:+.1f}%p)" for d in drv_list[:2] if d.get("label")
            )
            duo_hit = bool(code in duo_buy_map or it.get("aiDuoConsensus"))
            duo_tag = ", 🤝AI-Duo합의" if duo_hit else ""
            ord_tag = f"지정가({order_px:,})" if order_type == "00" else "시장가"
            order_rec = {
                "time": now_str,
                "date": today_str,
                "env": kis_env,
                "action": "BUY",
                "side": "buy",
                "code": code,
                "name": it.get("name") or code,
                "sectorName": sec_name,
                "qty": int(qty),
                "refPrice": ref_px,
                "orderType": order_type,
                "orderPrice": order_px,
                "spreadPct": spread_pct,
                "bidAskVolRatio": bid_ask_ratio,
                "maxCorr60d": max_corr,
                "estAmount": int(qty * ref_px),
                "volSizeMult": vol_mult,
                "pyramidStage": 1,
                "aiDuoConsensus": duo_hit,
                "aiDriversTxt": drv_txt,
                "reason": f"A_DOUBLE_PASS 1차60%(AI {ai_prob_txt}, 종합 {ai_rank:.1f}, ATR {vol_mult:.2f}x, {ord_tag}{duo_tag})",
                "aiWinProbPct": ai_prob,
                "actionScore": it.get("actionScore"),
                "status": "DRY_RUN",
            }
            planned_orders.append(order_rec)
            selected_buy_cnt += 1

            if can_send_live and client:
                res = client.place_cash_order("buy", code, qty, order_type=order_type, price=order_px)
                order_rec["status"] = "SENT" if res["ok"] else "FAILED"
                order_rec["orderNo"] = res["orderNo"]
                order_rec["msg"] = res["msg"]
                executed_orders.append(order_rec)
                order_log.append(order_rec)
                done_today.add((code, "BUY"))
                if res["ok"]:
                    held_for_corr.append(code)
                    avail_cash = max(0, avail_cash - int(qty * ref_px))
                    pos_meta_map[code] = {
                        "code": code,
                        "name": it.get("name") or code,
                        "market": it.get("market", "KOSPI"),
                        "sectorName": sec_name,
                        "track": "KIS_PAPER",
                        "entryDate": today_str,
                        "entryPrice": ref_px,
                        "entryT0Price": int(infer_t0_price(it)),
                        "targetBudgetKrw": vol_budget,
                        "pyramidStage": 1,
                        "pyramidAddDone": False,
                        "maxClose": ref_px,
                        "mfePct": 0.0,
                        "maePct": 0.0,
                        "remainingWeight": 1.0,
                        "partial1Taken": False,
                        "partial2Taken": False,
                        "breakevenLocked": False,
                        "partialExits": [],
                        "aiWinProbPct": ai_prob,
                        "entryActionScore": it.get("actionScore"),
                        "entryFeatures": ai_rec.get("entryFeatures") or {},
                    }
                time.sleep(0.6)

    # ── 4) 당일 실체결가·슬리피지 정산 (inquire-daily-ccld) ──
    if client and has_creds:
        fills_today = client.inquire_daily_ccld(now_kst.strftime("%Y%m%d"))
        if fills_today:
            for o in order_log[-40:]:
                odno = str(o.get("orderNo") or "").strip()
                if odno and odno in fills_today:
                    f_info = fills_today[odno]
                    o["filledQty"] = f_info["filledQty"]
                    o["avgFillPrice"] = f_info["avgFillPrice"]
                    ref_p = to_float(o.get("refPrice"), 0.0)
                    if ref_p > 0:
                        raw_bp = ((f_info["avgFillPrice"] - ref_p) / ref_p) * 10000.0
                        # 매수는 높게 살수록(+bp) 불리, 매도는 낮게 팔수록(+bp) 불리
                        o["slippageBp"] = round(raw_bp if o.get("side") == "buy" else -raw_bp, 1)

    slip_vals = [to_float(o.get("slippageBp"), None) for o in order_log if o.get("slippageBp") is not None]
    slip_vals = [x for x in slip_vals if x is not None]
    exec_quality = {
        "filledOrdersSynced": len(slip_vals),
        "avgSlippageBp": round(sum(slip_vals) / len(slip_vals), 1) if slip_vals else None,
        "corrBlockedCount": len(corr_blocked),
        "spreadBlockedCount": len(spread_blocked),
        "intradayBlockedCount": len(intraday_blocked),
        "staleCanceledCount": len(stale_canceled),
        "staleCandidateData": stale_candidates,
    }

    port_risk_analytics = None
    if live_holdings:
        for h in live_holdings:
            hc = str(h.get("code") or "")
            if hc and hc not in corr_ohlcv_cache:
                corr_ohlcv_cache[hc] = fetch_ohlcv(hc, count=90)
        port_risk_analytics = compute_portfolio_risk_summary(live_holdings, corr_ohlcv_cache)

    has_radar_alert = any(
        r.get("exitSignal") in ("EXIT_NOW", "TAKE_1ST", "HEAT_WARN")
        for r in radar_snapshot
    )
    notify_always = parse_bool(os.environ.get("TELEGRAM_NOTIFY_ALWAYS"), default=False)
    is_manual_run = os.environ.get("KIS_TRIGGER", "").strip() == "manual"
    current_slot = f"{today_str}_{'AM' if now_kst.hour < 12 else 'PM'}"
    prev_slot = str(ledger.get("lastNotifiedSlot") or "")
    routine_ping_due = notify_always and (prev_slot != current_slot)
    should_notify = bool(executed_orders or planned_orders or has_radar_alert or is_manual_run or routine_ping_due)
    sent_ok = False
    if should_notify and not retry_elsewhere:
        msg = build_telegram_report(
            kis_env=kis_env,
            dry_run=dry_run,
            market_open_now=market_open_now,
            connection_status=connection_status,
            now_str=now_str,
            account_summary=account_summary,
            live_holdings=live_holdings,
            radar_snapshot=radar_snapshot,
            planned_orders=planned_orders,
            executed_orders=executed_orders,
            ai_report=ai_report,
            circuit_breaker=cb_state,
            stoploss_guard=stoploss_guard,
            port_risk_analytics=port_risk_analytics,
        )
        sent_ok = send_telegram(msg)

    out_ledger = {
        "updatedAt": now_str,
        "unifiedCore": "quant_execution_core",
        "env": kis_env,
        "dryRun": dry_run,
        "runMode": run_mode,
        "marketOpenNow": market_open_now,
        "isKrxHoliday": is_krx_holiday(now_kst),
        "connectionStatus": connection_status,
        "lastNotifiedSlot": current_slot if sent_ok else prev_slot,
        "portfolioRisk": {
            "peakEquity": peak_equity,
            "drawdownPct": dd_pct,
            "circuitBreaker": cb_state,
            "ddScale": dd_scale,
            "stoplossGuard": stoploss_guard,
            "maxPerSector": MAX_PER_SECTOR,
            "sectorCounts": sector_counts,
            "atrTargetPct": ATR_TARGET_PCT,
            "maxPortfolioCorr": MAX_PORTFOLIO_CORR,
            "corrBlocked": corr_blocked,
            "spreadBlocked": spread_blocked,
            "intradayBlocked": intraday_blocked,
            "staleCanceled": stale_canceled,
            "riskAnalytics": port_risk_analytics,
        },
        "executionQuality": exec_quality,
        "guardrails": {
            "perStockBudgetKrw": per_stock_budget,
            "maxOpenHoldings": max_open_holdings,
            "maxNewBuysPerDay": max_new_buys,
            "maxCashAllocRatio": MAX_CASH_ALLOC_RATIO,
            "cooldownDays": COOLDOWN_DAYS,
            "maxPerSector": MAX_PER_SECTOR,
            "maxPortfolioCorr": MAX_PORTFOLIO_CORR,
            "spreadGuard": f"≤{MAX_MARKET_SPREAD_PCT}% 시장가 / ≤{MAX_LIMIT_SPREAD_PCT}% 지정가",
            "intradayEntryGuard": f"갭<{MAX_GAP_UP_PCT}% · 급등<{MAX_INTRADAY_SURGE_PCT}% · 시가대비>{MIN_INTRADAY_VS_OPEN_PCT}%",
            "pyramiding": f"1차 {int(PYRAMID_FIRST_RATIO*100)}% → +{PYRAMID_MIN_PROFIT_PCT:.0f}~{PYRAMID_MAX_PROFIT_PCT:.1f}% 안착 시 2차 {int(PYRAMID_ADD_RATIO*100)}%"
            if EXECUTION_POLICY["pyramidAddEnabled"] else f"1차 {int(PYRAMID_FIRST_RATIO*100)}%만 매수 (추가 매수 꺼짐)",
            "stoplossGuard": f"{EXECUTION_POLICY['stoplossGuardLookbackDays']}일 내 손절 {EXECUTION_POLICY['stoplossGuardMaxStops']}회 시 매수 자동휴식",
            "unfilledOrderCleanup": "미체결 지정가 다음 회차 자동취소(VTTC8036R/VTTC0803U)",
            "volTargetedSizing": f"{VOL_SIZE_MIN_MULT}x~{VOL_SIZE_MAX_MULT}x (ATR {ATR_TARGET_PCT}%)",
            "ddCircuitBreaker": f"{PORTFOLIO_DD_REDUCE_PCT}% (50%) / {PORTFOLIO_DD_HALT_PCT}% (HALT)",
        },
        "accountSummary": account_summary,
        "liveHoldings": live_holdings,
        "holdingsRadar": radar_snapshot,
        "positions": pos_meta_map,
        "lastPlannedOrders": planned_orders,
        "orders": order_log[-200:],
        "closedTrades": closed_trades[-300:],
    }

    os.makedirs(os.path.dirname(KIS_LEDGER_JSON), exist_ok=True)
    save_json(KIS_LEDGER_JSON, out_ledger)

    print(
        f"[KIS TRADER] env={kis_env} dryRun={dry_run} mode={run_mode} marketOpen={market_open_now} | "
        f"conn={connection_status} | holdings={len(live_holdings)} | "
        f"planned={len(planned_orders)} executed={len(executed_orders)} | closedTotal={len(closed_trades)}"
    )
    for o in planned_orders:
        print(f"  -> [{o['status']}] {o['action']} {o['name']}({o['code']}) {o['qty']}주 @~{o['refPrice']:,}원 | {o['reason']}")


if __name__ == "__main__":
    main()
