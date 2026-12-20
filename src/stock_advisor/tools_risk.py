"""個人化進場前風險評估與多元策略模擬工具（audit_investment_risk）。

設計重點：
1. 確定性 Python 計算，避免 LLM 心算錯誤或編造數據。
2. 支援台股上市（technical_analysis.data.get_prices）與美股 S&P 100（stock_screener.data.load_df），
   完全相容 quiz_mode 測驗模式截止日。
3. 依據預計持有時長（短線／波段／中長線）動態調整風險權重，輸出透明的 0~100 總風險指數與分項拆解。
4. 結合 MemoryStore 做加碼攤平試算、單一持股集中度檢查、價位提醒觸發與歷史類似理由覆盤。
5. 比較「單筆買進 vs. 分批定期定額（DCA）vs. 半倉防禦配置」的歷史最大回撤與潛在虧損金額。
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from langchain.tools import ToolRuntime, tool

from stock_screener import data as screener_data
from stock_screener.indicators import ma, rsi
from stock_screener.tools_screen import find_jump
from technical_analysis import data as pattern_data
from stock_advisor.memory import resolve_runtime_store, resolve_stock_identity, search_decisions, visible_profile

NEGATIVE_OUTCOME_WORDS = ("虧", "賠", "套牢", "停損", "被套", "追高失敗", "大跌")

WEIGHTS_NO_NEWS = {
    "短線": {"technical_heat": 0.45, "volatility_drawdown": 0.30, "personal_fit": 0.25},
    "波段": {"technical_heat": 0.30, "volatility_drawdown": 0.35, "personal_fit": 0.35},
    "中長線": {"technical_heat": 0.15, "volatility_drawdown": 0.45, "personal_fit": 0.40},
}
WEIGHTS_WITH_NEWS = {
    "短線": {"technical_heat": 0.35, "volatility_drawdown": 0.25, "personal_fit": 0.20, "event_sentiment": 0.20},
    "波段": {"technical_heat": 0.25, "volatility_drawdown": 0.30, "personal_fit": 0.25, "event_sentiment": 0.20},
    "中長線": {"technical_heat": 0.15, "volatility_drawdown": 0.40, "personal_fit": 0.35, "event_sentiment": 0.10},
}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, value)), 1)


def _horizon_profile(horizon_days: int) -> str:
    if horizon_days <= 20:
        return "短線"
    if horizon_days <= 90:
        return "波段"
    return "中長線"


def _risk_level(score: float) -> str:
    if score >= 75:
        return "高"
    if score >= 55:
        return "偏高"
    if score >= 35:
        return "中"
    return "低"


def _load_price_df(stock: str, lookback_days: int) -> tuple[dict[str, str], pd.DataFrame]:
    """依規範讀取股價（美股用 stock_screener.data.load_df，台股用 technical_analysis.data.get_prices）。"""
    info = resolve_stock_identity(stock)
    code = info["code"]
    market = info["market"]

    if market == "US":
        try:
            df = screener_data.load_df(code)
        except FileNotFoundError as error:
            raise pattern_data.DataError(
                f"找不到美股 {code} 的本地歷史股價（目前僅收錄 S&P 100 成分股）。"
            ) from error
        if df.empty:
            raise pattern_data.DataError(f"美股 {code} 在目前資料範圍或測驗截止日前沒有股價資料。")
        return info, df

    code = pattern_data.resolve(code)
    info["code"] = code
    info["name"] = pattern_data.stock_name(code) or info["name"]
    rows = pattern_data.get_prices(code, start=pattern_data.start_for(lookback_days), log=lambda _s: None)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return info, df


def _lookup_latest_close_no_fetch(code: str, market: str) -> float | None:
    """估算使用者其他持股現值時使用（不觸發網路補抓，避免延遲）。"""
    try:
        if market == "US":
            rows = screener_data.load_prices(code)
        else:
            cutoff = pattern_data.price_cutoff()
            rows = pattern_data.load_prices(code)
            if cutoff:
                rows = [r for r in rows if r["date"] <= cutoff]
        return float(rows[-1]["close"]) if rows else None
    except Exception:
        return None


def _simulate_rolling_strategies(closes: np.ndarray, horizon_days: int) -> dict:
    """對歷史價格跑滾動視窗，比較「單筆投入」與「分批定期定額（DCA）」的報酬與最壞虧損。"""
    n = len(closes)
    if n < 20:
        return {"available": False, "note": "歷史資料不足 20 個交易日，無法進行持有期壓力測試。"}

    eff_h = min(horizon_days, max(5, n - 10))
    installments = min(6, max(2, eff_h // 5))
    buy_offsets = sorted({int(round(k * (eff_h - 1) / installments)) for k in range(installments)})

    lump_returns: list[float] = []
    lump_mdds: list[float] = []
    dca_returns: list[float] = []

    for i in range(0, n - eff_h):
        window = closes[i : i + eff_h + 1]
        start_px, end_px = float(window[0]), float(window[-1])
        if start_px <= 0:
            continue
        lump_returns.append((end_px / start_px - 1.0) * 100.0)
        peaks = np.maximum.accumulate(window)
        dd = (window / peaks - 1.0) * 100.0
        lump_mdds.append(float(dd.min()))

        shares = sum((1.0 / len(buy_offsets)) / float(window[pos]) for pos in buy_offsets)
        dca_returns.append((shares * end_px - 1.0) * 100.0)

    if not lump_returns:
        return {"available": False, "note": "沒有足夠的滾動視窗可計算。"}

    lump_worst = min(lump_returns)
    dca_worst = min(dca_returns)
    return {
        "available": True,
        "requested_horizon_days": horizon_days,
        "evaluated_horizon_days": eff_h,
        "windows_tested": len(lump_returns),
        "lump_sum": {
            "win_rate_pct": round(sum(1 for r in lump_returns if r > 0) / len(lump_returns) * 100.0, 1),
            "avg_return_pct": round(float(np.mean(lump_returns)), 2),
            "worst_return_pct": round(lump_worst, 2),
            "max_drawdown_pct": round(min(lump_mdds), 2),
        },
        "dca_staged": {
            "installments": len(buy_offsets),
            "win_rate_pct": round(sum(1 for r in dca_returns if r > 0) / len(dca_returns) * 100.0, 1),
            "avg_return_pct": round(float(np.mean(dca_returns)), 2),
            "worst_return_pct": round(dca_worst, 2),
            "worst_case_cushion_pct": round(dca_worst - lump_worst, 2),
        },
    }


def compute_risk_audit(
    code: str,
    name: str,
    market: str,
    df: pd.DataFrame,
    *,
    horizon_days: int = 20,
    reason: str = "",
    invest_amount: float | None = None,
    news_overheated: bool | None = None,
    profile: dict | None = None,
    past_decisions: list[dict] | None = None,
    holding_prices: dict[str, float] | None = None,
) -> dict:
    """純計算層：輸入價格 DataFrame 與個人記憶，輸出完整風險審核報告 dict。"""
    df = df.sort_values("date").reset_index(drop=True)
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    closes_arr = close.to_numpy(dtype=float)

    latest_close = round(float(close.iloc[-1]), 2)
    as_of = df["date"].iloc[-1].strftime("%Y-%m-%d") if hasattr(df["date"].iloc[-1], "strftime") else str(df["date"].iloc[-1])[:10]
    currency = "USD" if market == "US" else "TWD"

    ma20_val = ma(close, 20).iloc[-1] if len(close) >= 20 else float("nan")
    ma60_val = ma(close, 60).iloc[-1] if len(close) >= 60 else float("nan")
    rsi14_val = rsi(close, 14).iloc[-1] if len(close) > 14 else float("nan")

    ma20_num = round(float(ma20_val), 2) if math.isfinite(ma20_val) else None
    ma60_num = round(float(ma60_val), 2) if math.isfinite(ma60_val) else None
    rsi14_num = round(float(rsi14_val), 2) if math.isfinite(rsi14_val) else None
    bias_20d = round((latest_close / ma20_num - 1.0) * 100.0, 2) if ma20_num else None
    bias_60d = round((latest_close / ma60_num - 1.0) * 100.0, 2) if ma60_num else None

    vol_ratio = None
    if len(volume) > 20:
        avg_v20 = float(volume.iloc[-21:-1].mean())
        if avg_v20 > 0:
            vol_ratio = round(float(volume.iloc[-1]) / avg_v20, 2)

    daily_ret = close.pct_change().dropna()
    vol_window = daily_ret.iloc[-20:] if len(daily_ret) >= 20 else daily_ret
    ann_vol_pct = round(float(vol_window.std(ddof=1) * math.sqrt(252) * 100.0), 2) if len(vol_window) >= 5 else None

    jump = find_jump(df, min(len(df), max(60, horizon_days))) if market == "TW" else None

    stress = _simulate_rolling_strategies(closes_arr, horizon_days)
    mdd_pct = stress["lump_sum"]["max_drawdown_pct"] if stress.get("available") else None

    profile = profile or {}
    prefs = profile.get("preferences", {})
    risk_tolerance = prefs.get("risk_tolerance", "穩健")
    holdings = profile.get("holdings", [])
    alerts = profile.get("price_alerts", [])

    existing_holding = next((h for h in holdings if h["code"].upper() == code.upper()), None)
    portfolio_eval: dict = {"has_existing_position": existing_holding is not None}

    if existing_holding:
        old_shares = float(existing_holding["shares"])
        old_avg = float(existing_holding["avg_cost"])
        portfolio_eval["existing_shares"] = old_shares
        portfolio_eval["existing_avg_cost"] = old_avg
        portfolio_eval["unrealized_pnl_pct"] = round((latest_close / old_avg - 1.0) * 100.0, 2)

    weight_after_pct = None
    if invest_amount is not None and invest_amount > 0:
        added_shares = invest_amount / latest_close
        portfolio_eval["planned_invest_amount"] = round(float(invest_amount), 2)
        portfolio_eval["estimated_added_shares"] = round(added_shares, 2)
        if existing_holding:
            old_shares = float(existing_holding["shares"])
            old_avg = float(existing_holding["avg_cost"])
            new_shares = old_shares + added_shares
            new_avg = (old_shares * old_avg + invest_amount) / new_shares
            new_avg_r = round(new_avg, 2)
            move_pct = round((new_avg / latest_close - 1.0) * 100.0, 2)
            portfolio_eval["new_avg_cost_after_add"] = new_avg_r
            portfolio_eval["breakeven_move_needed_pct"] = move_pct
            portfolio_eval["breakeven_explanation"] = (
                f"加碼後新平均成本為 {new_avg_r} {currency}；"
                f"股價跌破 {new_avg_r} {currency}（距目前收盤 {latest_close} {currency} 約 {move_pct:+}%）才會開始虧損。"
            )

        same_ccy_total = 0.0
        target_value_before = 0.0
        for h in holdings:
            if h.get("currency", "TWD") != currency:
                continue
            px = latest_close if h["code"].upper() == code.upper() else (holding_prices or {}).get(h["code"], float(h["avg_cost"]))
            val = float(h["shares"]) * px
            same_ccy_total += val
            if h["code"].upper() == code.upper():
                target_value_before += val
        total_after = same_ccy_total + invest_amount
        if total_after > 0:
            weight_after_pct = round((target_value_before + invest_amount) / total_after * 100.0, 1)
            portfolio_eval["single_stock_weight_before_pct"] = (
                round(target_value_before / same_ccy_total * 100.0, 1) if same_ccy_total > 0 else 0.0
            )
            portfolio_eval["single_stock_weight_after_pct"] = weight_after_pct

        if mdd_pct is not None:
            mdd_ratio = abs(mdd_pct) / 100.0
            portfolio_eval["stress_loss_comparison"] = {
                "currency": currency,
                "historical_mdd_pct": mdd_pct,
                "all_in_single_stock_est_loss": round(invest_amount * mdd_ratio, 2),
                "half_core_half_defensive_est_loss": round(invest_amount * 0.5 * mdd_ratio, 2),
            }

    triggered_alerts = [
        a for a in alerts
        if a["code"].upper() == code.upper()
        and ((a["direction"] == "above" and latest_close >= a["price"])
             or (a["direction"] == "below" and latest_close <= a["price"]))
    ]

    tech_score = 30.0
    tech_reasons: list[str] = []
    if rsi14_num is not None:
        if rsi14_num >= 80:
            tech_score += 35
            tech_reasons.append(f"RSI14={rsi14_num} 嚴重超買")
        elif rsi14_num >= 70:
            tech_score += 22
            tech_reasons.append(f"RSI14={rsi14_num} 進入過熱區")
        elif rsi14_num <= 30:
            tech_score -= 10
            tech_reasons.append(f"RSI14={rsi14_num} 處於超賣區")
    if bias_20d is not None:
        if bias_20d >= 15:
            tech_score += 30
            tech_reasons.append(f"20 日正乖離 +{bias_20d}% 明顯過大")
        elif bias_20d >= 8:
            tech_score += 18
            tech_reasons.append(f"20 日正乖離 +{bias_20d}% 偏高")
        elif bias_20d <= -8:
            tech_score += 10
            tech_reasons.append(f"跌破月線 {bias_20d}%，下檔動能偏弱")
    if vol_ratio is not None and vol_ratio >= 2.0 and (bias_20d or 0) > 5:
        tech_score += 12
        tech_reasons.append(f"高檔爆量（量比 {vol_ratio}x）")
    tech_score = _clamp(tech_score)

    vol_score = 25.0
    vol_reasons: list[str] = []
    if ann_vol_pct is not None:
        vol_score += min(40.0, max(0.0, (ann_vol_pct - 15.0) * 1.1))
        vol_reasons.append(f"近 20 日年化波動率 {ann_vol_pct}%")
    if mdd_pct is not None:
        vol_score += min(40.0, max(0.0, (abs(mdd_pct) - 5.0) * 1.3))
        vol_reasons.append(f"歷史同持有期最大回撤 {mdd_pct}%")
    vol_score = _clamp(vol_score)

    personal_score = 25.0
    personal_reasons: list[str] = []
    if weight_after_pct is not None:
        if weight_after_pct >= 50:
            personal_score += 35
            personal_reasons.append(f"投入後單一標的佔比達 {weight_after_pct}%，過度集中")
        elif weight_after_pct >= 30:
            personal_score += 18
            personal_reasons.append(f"投入後單一標的佔比 {weight_after_pct}%，集中度偏高")
    if risk_tolerance == "保守" and (ann_vol_pct or 0) >= 30:
        personal_score += 25
        personal_reasons.append(f"與你的「保守」風險屬性落差大（波動率 {ann_vol_pct}%）")
    elif risk_tolerance == "穩健" and (ann_vol_pct or 0) >= 45:
        personal_score += 15
        personal_reasons.append(f"波動高於「穩健」屬性常見承受區間（{ann_vol_pct}%）")

    past_decisions = past_decisions or []
    loss_hits = [
        d for d in past_decisions
        if any(w in (d.get("outcome_note") or "") for w in NEGATIVE_OUTCOME_WORDS)
    ]
    if loss_hits:
        personal_score += 18
        personal_reasons.append(f"歷史紀錄中有 {len(loss_hits)} 筆類似標的或理由曾出現虧損／套牢")
    personal_score = _clamp(personal_score)

    h_profile = _horizon_profile(horizon_days)
    sub_scores: dict[str, dict] = {
        "technical_heat": {"score": tech_score, "reasons": tech_reasons or ["技術面位階中性"]},
        "volatility_drawdown": {"score": vol_score, "reasons": vol_reasons or ["歷史波動度尚稱平穩"]},
        "personal_fit": {"score": personal_score, "reasons": personal_reasons or [f"與「{risk_tolerance}」屬性無明顯衝突"]},
    }
    if news_overheated is not None:
        weights = WEIGHTS_WITH_NEWS[h_profile]
        sub_scores["event_sentiment"] = {
            "score": 75.0 if news_overheated else 35.0,
            "reasons": ["近期消息面情緒偏熱或出現重大爭議風險" if news_overheated else "近期消息面未見明顯過熱或重大利空"],
        }
    else:
        weights = WEIGHTS_NO_NEWS[h_profile]

    total_risk = round(sum(sub_scores[k]["score"] * w for k, w in weights.items()), 1)
    level = _risk_level(total_risk)

    notes = [
        f"風險權重依你的預計持有期（{horizon_days} 個交易日 → {h_profile}）動態配置，各項分數皆由程式計算而非猜測。",
        "本審核僅供進場前風險檢視與策略試算參考，不構成買賣建議。",
    ]
    if jump:
        notes.insert(0, f"注意：台股價格未還原，{jump[0]} 出現 {jump[1]:+.1f}% 單日跳動（可能為除權息或減資），歷史波動與回撤可能受影響。")

    return {
        "tool": "audit_investment_risk",
        "as_of": as_of,
        "stock": {"code": code, "name": name, "market": market, "currency": currency, "last_close": latest_close},
        "input_context": {
            "horizon_days": horizon_days,
            "horizon_profile": h_profile,
            "reason": reason,
            "risk_tolerance": risk_tolerance,
        },
        "risk_summary": {
            "risk_index": total_risk,
            "risk_level": level,
            "weights_used": weights,
            "sub_scores": sub_scores,
        },
        "market_metrics": {
            "ma20": ma20_num,
            "ma60": ma60_num,
            "bias_20d_pct": bias_20d,
            "bias_60d_pct": bias_60d,
            "rsi14": rsi14_num,
            "volume_ratio": vol_ratio,
            "annualized_volatility_pct": ann_vol_pct,
        },
        "strategy_simulation": stress,
        "portfolio_check": portfolio_eval,
        "triggered_alerts": triggered_alerts,
        "related_past_decisions": past_decisions[:3],
        "next_step_hint": (
            "總風險指數偏高，建議向使用者說明主要風險來源，並可視需求呼叫條件選股工具尋找 RSI 較低（如 rsi_max=50）或近 20 日漲幅較溫和的替代標的，或比較分批定期定額配置。"
            if total_risk >= 55
            else "風險處於可控範圍，仍請提醒使用者留意歷史最大回撤並自行評估進場節奏。"
        ),
        "note": " ".join(notes),
    }


@tool(parse_docstring=True)
def audit_investment_risk(
    stock: str,
    horizon_days: int = 20,
    reason: str = "",
    invest_amount: float | None = None,
    news_overheated: bool | None = None,
    runtime: ToolRuntime = None,
) -> str:
    """Run a personalized pre-trade risk audit and multi-strategy simulation (lump-sum vs. staged DCA vs.
    50/50 defensive buffer) for one Taiwan listed stock or US S&P 100 stock. Computes a transparent 0-100
    dynamic-weighted risk index based on holding horizon, technical heat (RSI/MA bias), historical rolling
    max drawdown, user holdings (new average cost & concentration), and past decision logs.

    Use it when the user says they want to buy/add a stock, asks for a risk review of an investment idea
    (e.g. after a major news event), wants to calculate new average cost after averaging down, or wants to
    compare lump-sum vs. staged DCA risk.

    Args:
        stock: Stock code or company name, e.g. "2330", "台積電", or "NVDA".
        horizon_days: Planned holding horizon in trading days (short-term ~5-20, swing ~60, long-term ~120-240).
        reason: The user's stated reason for buying, used to match similar past decisions in memory.
        invest_amount: Optional planned capital to invest (TWD for TW stocks, USD for US stocks) for average-down,
            concentration, and stress-loss calculations.
        news_overheated: Optional flag set after checking news: True if market hype/controversy is elevated,
            False if news risk is mild, or omit if news was not checked yet.
    """
    try:
        horizon_days = max(5, min(240, int(horizon_days)))
        lookback = max(260, horizon_days * 3)
        info, df = _load_price_df(stock, lookback)

        store = resolve_runtime_store(runtime)
        profile = visible_profile(store)  # 測驗模式只看截止日以前的持股與提醒
        past_decisions = search_decisions(store, stock=info["code"], query=reason, limit=3)

        holding_prices: dict[str, float] = {}
        for h in profile.get("holdings", []):
            if h["code"].upper() != info["code"].upper():
                px = _lookup_latest_close_no_fetch(h["code"], h.get("market", "TW"))
                if px is not None:
                    holding_prices[h["code"]] = px

        report = compute_risk_audit(
            code=info["code"],
            name=info["name"],
            market=info["market"],
            df=df,
            horizon_days=horizon_days,
            reason=reason,
            invest_amount=invest_amount,
            news_overheated=news_overheated,
            profile=profile,
            past_decisions=past_decisions,
            holding_prices=holding_prices,
        )
        return json.dumps(report, ensure_ascii=False, allow_nan=False)
    except pattern_data.DataError as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    except Exception as error:
        return json.dumps({"error": f"風險審核失敗（{type(error).__name__}）：{error}"}, ensure_ascii=False)