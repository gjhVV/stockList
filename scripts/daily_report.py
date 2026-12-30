"""Daily summary of the screener as Markdown, HTML and an optional Telegram message. Reads saved data only."""
import argparse
import html
from datetime import datetime

from quant_common import get_logger, load_config, load_env, load_json, save_text, send_telegram
from quant_execution_core import KST, is_current_session, session_of
from riser_lows_study import VARIANT_NAMES
from stock_ranker import LABELS

OUT_MD = "data/daily_report.md"
OUT_HTML = "data/daily_report.html"
TOP = 10
log = get_logger("report")

STRATEGY_NAMES = {"weighted": "종합 랭킹", "fundamentals": "재무만(성장·가치·건전성)", "priceFlow": "수급·반등만",
                  "baseline": "기존 A·B 순위", "growth": "우량 성장", "lagging": "업종 상승 소외"}


def pct(value, digits=1):
    return "-" if value is None else f"{value:+.{digits}f}%"


def riser_sections(lows):
    """Cheap stocks at lows like those of past risers, what today's risers looked like, and how sure we are."""
    stock = lambda r: f"{r['name']} ({r['code']})"  # noqa: E731
    na = lambda v, unit="": "-" if v is None else f"{v:,.1f}{unit}"  # noqa: E731
    counts = lows["counts"]
    notes = [f"상승 {counts['risers']}개와 신고가 {counts['highs']}개가 오르기 전 저점을 과거 전체 저점과 비교했습니다. "
             f"지금 저점을 지킨 {counts['lows']}개 중 저평가 조건을 통과한 종목은 {counts['undervalued']}개입니다.",
             f"순위 방식: {VARIANT_NAMES[lows['active']]}. 과거 검증: {lows['status']}. 자동매매에 쓰지 않습니다."]
    if lows.get("proposal"):
        notes.append(f"교체 제안: '{VARIANT_NAMES[lows['proposal']]}' 방식이 과거 검증에서 무작위보다 나았습니다. "
                     "config.yaml의 riser_lows.active를 바꾸면 적용됩니다.")
    sections = [(
        f"상승주 저점 닮은 저평가 종목 TOP {TOP}", notes + ([] if lows["picks"] else ["조건을 통과한 종목이 없습니다."]),
        ["순위", "종목", "종합", "저점 모습", "저평가", "PER(기준)", "매출 성장", "분기 영업이익", "저점 대비", "5일 수급", "주의"],
        [[r["rank"], stock(r), r["score"], na(r["pattern"]), r["value"], f"{na(r['fundamentals']['per'])} ({na(r['perLimit'])})",
          pct(r["detail"]["salesGrowthPct"]), (r.get("quarter") or {}).get("text") or "-", pct(r["fromLowPct"]), pct(r["flow5Pct"]), " · ".join(r.get("warnings") or []) or "-"]
         for r in lows["picks"]],
    )]
    if lows["cheapRisers"]:
        sections.append(("이미 올랐지만 아직 싼 종목", ["오늘 상승·신고가 종목 중 저평가 조건을 통과한 종목입니다."],
                         ["종목", "구분", "저평가", "PER(기준)", "등락률", "주의"],
                         [[stock(r), r["kind"], r["value"], f"{na(r['fundamentals']['per'])} ({na(r['perLimit'])})", pct(r["changePct"]),
                           " · ".join(r.get("warnings") or []) or "-"] for r in lows["cheapRisers"]]))
    stable = [t for t in lows["traits"] if t.get("stable")]
    if lows.get("studyUpdatedAt"):
        sections.append(("오른 저점과 떨어진 저점의 차이",
                         ["3개월 뒤 지수 대비 수익 상위 20%와 하위 20%의 저점을 비교합니다. 과거 전반기와 후반기에 같은 방향으로 나타난 차이만 표시합니다. 구분력 0.5는 차이가 없다는 뜻입니다."
                          if stable else "과거 전반기와 후반기에 모두 나타난 차이를 찾지 못했습니다."],
                         ["지표", "오른 저점", "떨어진 저점", "오늘 상승주", "구분력"],
                         [[t["label"], t["riser"], t["other"], t["today"], t["auc"]] for t in stable]))
    return sections


def undervalued_double_pass(rows, max_per=15.0, max_pbr=1.2):
    """A_DOUBLE_PASS stocks that also pass basic valuation sanity (positive low PER, low PBR, no value trap)."""
    picks = []
    for r in rows or []:
        if r.get("tier") != "A_DOUBLE_PASS" or r.get("riskBlocked") is True:
            continue
        if (r.get("bullBear") or {}).get("valueTrapBlocked"):
            continue
        fund = r.get("fundamentals") or {}
        per, pbr = fund.get("per"), fund.get("pbr")
        if per is None or pbr is None:
            continue
        if 0 < float(per) <= max_per and 0 < float(pbr) <= max_pbr:
            picks.append(r)
    picks.sort(key=lambda r: -(float(r.get("actionScore") or 0)))
    return picks


def ml_status_note(study, ai_report):
    """Single-line status of the daily riser-low walk-forward optimizer and 3-family AI evolver."""
    parts = []
    model = (study or {}).get("model") or {}
    if study and study.get("events"):
        ridge = model.get("ridge")
        corr = model.get("cvCorr")
        r_txt = f"Ridge {ridge:g}" if ridge is not None else "Ridge 기본"
        c_txt = f", 내부CV 상관 {corr:+.3f}" if corr is not None else ""
        parts.append(f"저점 ML({study['events']:,}건, {r_txt}{c_txt})")
    if ai_report and ai_report.get("status"):
        gen = ai_report.get("generation")
        p_auc = (ai_report.get("cvMetrics") or {}).get("purgedAuc")
        auc_txt = f", Purged AUC {p_auc:.3f}" if p_auc is not None else ""
        parts.append(f"앙상블 Gen {gen or '-'} {ai_report['status']}{auc_txt}")
    return " · ".join(parts) if parts else None


def build_decision_cards(value_a, limit=5):
    """Compact summary cards for top undervalued A_DOUBLE_PASS candidates."""
    cards = []
    for r in (value_a or [])[:limit]:
        f = r.get("fundamentals") or {}
        fl = r.get("flow") or {}
        wd = r.get("watchdog") or {}
        bb = r.get("bullBear") or {}
        tr = bb.get("tailRisk") or {}
        warns = fl.get("softWarnings") or []
        cvar = tr.get("cvar95Pct")
        cvar_txt = f"1일 CVaR -{cvar:.1f}%" if cvar is not None else "CVaR -"
        raw_risk = " · ".join(warns) if warns else (bb.get("preMortem") or "특이 공시 경고 없음")
        risk_txt = raw_risk.removeprefix("사전부검: ").strip()
        box2_lo = wd.get("box2Lower")
        stop_txt = f"{box2_lo:,.0f}원" if box2_lo else "-"
        cards.append({
            "code": r["code"],
            "name": r["name"],
            "line1": f"{r['name']} ({r['code']}) · 현재가 {r.get('currClose') or 0:,.0f}원 (저점 대비 {pct(r.get('pctFromT0'))})",
            "line2": f"근거: Action {r.get('actionScore')} · PER {f.get('per'):.1f} · PBR {f.get('pbr'):.2f} · 5일수급 {pct(fl.get('recent5dDualIntensity'))}",
            "line3": f"추세/참고: {wd.get('waveletRegime') or '-'}/{wd.get('sqzState') or '-'} · Box2 하단(참고) {stop_txt} · {cvar_txt}",
            "line4": f"리스크: {risk_txt}",
        })
    return cards


def build(track, growth, backtest, ledger, health, now=None, lows=None, study=None, ai_report=None):
    """List of (title, paragraphs, header, rows) sections shared by every output format."""
    rows = track.get("items") or []
    names = {r["code"]: r["name"] for r in rows}
    by_code = {r["code"]: r for r in rows}
    warnings = [a for a in health.get("alerts") or [] if a.startswith(("MISSING", "STALE"))]
    if not is_current_session(track.get("sourceUpdatedAt") or track.get("updatedAt"), now):
        warnings.insert(0, "후보 데이터가 최근 마감 거래일보다 오래됨")
    usable = bool(growth.get("aligned")) and growth.get("trackUpdatedAt") == track.get("updatedAt")
    if not usable:
        warnings.append("재무 점수가 오늘 후보와 맞지 않아 종합 랭킹을 표시하지 않음")
    ranked = {c: x["weighted"] for c, x in (growth.get("items") or {}).items() if x.get("weighted")} if usable else {}
    top = sorted((c for c, x in ranked.items() if x["rank"]), key=lambda c: ranked[c]["rank"])[:TOP]
    current = [r["code"] for r in rows if r.get("riskBlocked") is False][:TOP]
    current_rank = {r["code"]: i for i, r in enumerate((r for r in rows if r.get("riskBlocked") is False), 1)}
    value_a = undervalued_double_pass(rows)[:TOP]
    cards = build_decision_cards(value_a, limit=5)
    ml_note = ml_status_note(study, ai_report)

    sections = []
    if warnings:
        sections.append(("데이터 경고", warnings, None, []))
    if ml_note:
        sections.append(("일일 ML 상태 (연구용)", [ml_note], None, []))
    lows_ready = bool(lows) and is_current_session(lows.get("sourceUpdatedAt"), now)
    if lows_ready:
        sections += riser_sections(lows)
    if value_a:
        sections.append((
            f"52주 저점 수급·추세 이중통과 저PER·저PBR 후보 TOP {TOP} (연구용)",
            ["A_DOUBLE_PASS 종목 중 적자·PER 15 초과·PBR 1.2 초과·밸류트랩을 제외한 후보입니다. 연구용 · 과거 검증: 우위 확인 안 됨 · 자동매매 손절은 매수가 -7%(Box2 하단은 수익 후 참고선)입니다."],
            ["순위", "종목", "현재가", "저점 대비", "Action", "PER", "PBR", "5일 수급", "Watchdog", "Box2 하단(참고)"],
            [[i, f"{r['name']} ({r['code']})", f"{r.get('currClose') or 0:,.0f}", pct(r.get("pctFromT0")),
              r.get("actionScore"), f"{(r.get('fundamentals') or {}).get('per'):.2f}",
              f"{(r.get('fundamentals') or {}).get('pbr'):.2f}",
              pct((r.get("flow") or {}).get("recent5dDualIntensity")),
              f"{(r.get('watchdog') or {}).get('waveletRegime') or '-'}/{(r.get('watchdog') or {}).get('sqzState') or '-'}",
              f"{(r.get('watchdog') or {}).get('box2Lower') or 0:,.0f}"]
             for i, r in enumerate(value_a, 1)],
        ))
        sections.append((
            "핵심 후보 요약 TOP 5 (연구용 · 과거 검증: 우위 확인 안 됨)",
            ["각 후보의 진입 근거·Box2 하단(참고, 자동매매 손절은 매수가 -7%)·꼬리위험(CVaR)·사전부검 요약입니다."],
            ["종목", "현재가·저점대비", "근거(Action·PER·PBR·수급)", "추세·Box2(참고)·CVaR", "리스크·사전부검"],
            [[f"{c['name']} ({c['code']})", c["line1"].split(" · ", 1)[1], c["line2"].replace("근거: ", ""),
              c["line3"].replace("추세/참고: ", ""), c["line4"].replace("리스크: ", "")] for c in cards],
        ))
    sections.append((
        f"저평가 성장주 종합 랭킹 TOP {TOP}",
        ["성장·가치·건전성·수급·반등을 가중 평균한 연구용 순위입니다. 자동매매에 쓰지 않습니다."] if top else ["표시할 종목이 없습니다."],
        ["순위", "종목", "종합", *LABELS.values(), "현재가", "기존 순위"],
        [[ranked[c]["rank"], f"{names[c]} ({c})", ranked[c]["score"], *(ranked[c]["parts"][k] for k in LABELS),
          f"{by_code[c].get('currClose') or 0:,.0f}", current_rank.get(c, "-")] for c in top],
    ))
    sections.append((
        f"기존 순위 TOP {TOP}", [f"두 순위에 함께 오른 종목은 {len(set(top) & set(current))}개입니다."] if top else [],
        ["순위", "종목", "등급", "종합점수", "저점 대비", "종합 랭킹"],
        [[i, f"{names[c]} ({c})", by_code[c].get("tier"), by_code[c].get("actionScore"), pct(by_code[c].get("pctFromT0")),
          (ranked.get(c) or {}).get("rank") or (ranked.get(c) or {}).get("reason") or "-"] for i, c in enumerate(current, 1)],
    ))

    positions = ledger.get("positions") or []
    held = [p for p in positions if p.get("status") == "OPEN"]
    waiting = sum(p.get("status") == "PENDING" for p in positions)
    exits = [p for p in held if p.get("exitSignal") == "EXIT_NOW"]
    sections.append((
        "모의 원장", [f"보유 {len(held)}건, 체결 대기 {waiting}건, 매도 신호 {len(exits)}건"],
        ["종목", "진입일", "수익률", "신호"] if exits else None,
        [[f"{p.get('name')} ({p.get('code')})", p.get("entryDate"), pct(p.get("netRetPct")), "매도"] for p in exits],
    ))

    if backtest.get("status") == "ok":
        cfg = backtest["settings"]
        note = [f"신저가 {cfg['signal_offset_days']}거래일 뒤 점수 상위 {cfg['top_pct']}%를 다음 거래일 종가에 사서 "
                f"{cfg['hold_days']}거래일 보유. 비용 차감. 같은 달 후보에서 무작위로 고른 결과와 비교.",
                "한계: " + ". ".join(backtest["limits"]) + "."]
        table = [[STRATEGY_NAMES[k], s["trades"], pct(s.get("avgNetPct"), 2), pct(s.get("randomAvgNetPct"), 2),
                  "-" if s.get("winRatePct") is None else f"{s['winRatePct']}%", s.get("profitFactor") or "-",
                  "-" if s.get("pValue") is None else f"{s['pValue']:.3f}", s["status"]]
                 for k, s in backtest["strategies"].items()]
        sections.append(("과거 검증", note, ["순위 방식", "거래", "평균", "무작위 평균", "승률", "PF", "p값", "판정"], table))
    else:
        sections.append(("과거 검증", ["백테스트 결과가 아직 없어 검증하지 못했습니다. 이 랭킹의 효과는 확인되지 않았습니다."], None, []))

    forward = (growth.get("review") or {}).get("vsPool") or {}
    table = [[STRATEGY_NAMES[k], v["days"], pct(v["excess"], 2), f"{v['wins']}/{v['distinct']}"]
             for k, v in forward.items() if v["days"]]
    sections.append((
        "실시간 관찰", ["신호 다음 거래일 종가에 진입해 60거래일 뒤 성과를 전체 후보 평균과 비교합니다."
                    + ("" if table else " 아직 만기가 된 기록이 없습니다.")],
        ["순위 방식", "비교일", "후보 평균 대비", "기간 겹침 제외 우위"] if table else None, table,
    ))
    session = session_of(track["updatedAt"]) if track.get("updatedAt") else "-"
    return {"session": session, "warnings": warnings, "sections": sections, "top": top, "ranked": ranked, "names": names,
            "exits": exits, "lows": lows if lows_ready else None, "valueA": value_a, "cards": cards, "mlNote": ml_note,
            "aiValidated": bool((ai_report or {}).get("aiScoreValidated")),
            "verdict": ((backtest.get("strategies") or {}).get("weighted") or {}).get("status")}


def to_markdown(report, now):
    out = [f"# 종목 발굴 리포트 ({report['session']})", "", f"생성: {now}", ""]
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for title, notes, header, rows in report["sections"]:
        out += [f"## {title}", ""]
        for note in notes:
            out += [cell(note), ""]
        if header and rows:
            out += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
            out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows] + [""]
    return "\n".join(out + ["투자 판단의 참고 자료이며 수익을 보장하지 않습니다.", ""])


CSS = """
:root{color-scheme:light dark;--bg:#f7f8fa;--card:#fff;--text:#1b1f27;--sub:#5b6472;--line:#e2e6ec;--warn:#a13b00}
@media(prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--text:#e8ebf0;--sub:#a2abba;--line:#2e3542;--warn:#ffb27a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,-apple-system,"Noto Sans KR",sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 48px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 8px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-top:16px}
p{margin:0 0 8px;color:var(--sub)}.warn,.warn p{color:var(--warn)}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--sub);font-weight:600}
"""


def to_html(report, now):
    e = lambda v: html.escape(str(v))  # noqa: E731
    body = []
    for title, notes, header, rows in report["sections"]:
        table = ""
        if header and rows:
            table = ("<div class='scroll'><table><thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in header) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in row) + "</tr>" for row in rows)
                     + "</tbody></table></div>")
        cls = " class='warn'" if title == "데이터 경고" else ""
        body.append(f"<section{cls}><h2>{e(title)}</h2>" + "".join(f"<p>{e(n)}</p>" for n in notes) + table + "</section>")
    return (f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>종목 발굴 리포트 {e(report['session'])}</title><style>{CSS}</style></head><body><main>"
            f"<h1>종목 발굴 리포트</h1><p>기준 거래일 {e(report['session'])} · 생성 {e(now)}</p>{''.join(body)}"
            "<p style='margin-top:16px'>투자 판단의 참고 자료이며 수익을 보장하지 않습니다.</p></main></body></html>\n")


def to_telegram(report):
    out = [f"📋 종목 발굴 리포트 ({report['session']})"]
    if report["warnings"]:
        out += ["", f"⚠️ 데이터 경고 {len(report['warnings'])}건"] + [f"- {w}" for w in report["warnings"][:3]]
    if report.get("mlNote"):
        ml_tag = "앙상블 검증 통과 · 저점 ML 연구용" if report.get("aiValidated") else "검증 미통과, 매매에 쓰지 않음"
        out += ["", f"🤖 ML 상태({ml_tag}): {report['mlNote']}"]
    if report["lows"]:
        lows = report["lows"]
        out += ["", f"상승주 저점 닮은 저평가 종목 (연구용, 과거 검증: {lows['status']})"]
        out += [f"{r['rank']}. {r['name']} {r['score']}점 (저평가 {r['value']:.0f}, PER {r['fundamentals']['per']}, 저점 대비 {pct(r['fromLowPct'])})"
                for r in lows["picks"][:5]] or ["통과 종목 없음"]
        if lows.get("proposal"):
            out.append(f"💡 순위 방식 교체 제안: {VARIANT_NAMES[lows['proposal']]}")
    if report.get("valueA"):
        out += ["", "52주 저점 이중통과 저PER·저PBR 후보 요약 TOP 3 (과거 검증: 우위 확인 안 됨 · 손절 -7%)"]
        for i, c in enumerate((report.get("cards") or [])[:3], 1):
            out += [f"{i}. {c['line1']}", f"   {c['line2']}", f"   {c['line3']}", f"   {c['line4']}"]
    if report["top"]:
        out += ["", "저평가 성장주 종합 랭킹 (연구용)"]
        for c in report["top"][:5]:
            x = report["ranked"][c]
            detail = " ".join(f"{LABELS[k]}{x['parts'][k]:.0f}" for k in LABELS)
            out.append(f"{x['rank']}. {report['names'][c]} {x['score']}점 ({detail})")
    if report["exits"]:
        out += ["", "모의 원장 매도 신호: " + ", ".join(str(p.get("name")) for p in report["exits"][:8])]
    out += ["", f"과거 검증: {report['verdict'] or '아직 못 함'}"]
    url = load_config()["report"]["url"]
    return "\n".join(out + ([url] if url else []))


def main(send=False):
    load_env()
    now = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    report = build(*(load_json(f"data/{name}.json", {}) for name in
                     ("low52_t0_similarity", "growth_research", "backtest_report", "t0_sim_ledger", "pipeline_health")),
                   lows=load_json("data/riser_lows.json", {}),
                   study=load_json("data/riser_lows_study.json", {}),
                   ai_report=load_json("data/ai_evolver_report.json", {}))
    save_text(OUT_MD, to_markdown(report, now))
    save_text(OUT_HTML, to_html(report, now))
    log.info("saved %s and %s", OUT_MD, OUT_HTML)
    if send:
        log.info("Telegram: %s", "sent" if send_telegram(to_telegram(report)) else "not sent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="also send the summary to Telegram")
    main(parser.parse_args().send)
