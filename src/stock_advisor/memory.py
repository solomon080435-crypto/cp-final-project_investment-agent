"""跨對話持久化記憶模組（對應台大電機 W15 課堂架構：SqliteStore + ToolRuntime + @dynamic_prompt）。

資料儲存於本地 SQLite 檔案 `data/memory.db`（由 LangGraph `SqliteStore` 管理），
依 namespace 分類保存使用者長期資訊，程式重啟後仍完整保留：
1. `("investor", "preferences")`：風險屬性、預設投資週期、特別關注訊號與偏好備註
2. `("investor", "watchlist")`：自選股清單
3. `("investor", "holdings")`：現有持股與平均成本
4. `("investor", "price_alerts")`：關注價位提醒
5. `("investor", "decisions")`：歷史投資決策與覆盤日誌

設計重點：
- `open_store()` 開啟 `SqliteStore`（`data/memory.db`），亦相容測試用的 `InMemoryStore`。
- `@tool` 透過 LangChain 1.x `ToolRuntime` 存取 `runtime.store`（LLM 看不到 `runtime` 參數）。
- `with_memories(request: ModelRequest)` 搭配 `dynamic_prompt(with_memories)`，在**每一次** LLM 呼叫前即時從 store 讀取最新記憶注入系統提示。
- 所有記憶類別皆支援完整的 Extract（新增）、Manage（更新並回報舊值）與 Forget（刪除單筆或清空）。
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from langchain.agents.middleware import ModelRequest
from langchain.tools import ToolRuntime, tool
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from stock_screener import data as screener_data
from technical_analysis import data as pattern_data

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEMORY_DB = ROOT / "data" / "memory.db"
TAIWAN_TZ = timezone(timedelta(hours=8))

# LangGraph Store Namespaces（對齊 W15 課堂 ("student", "preferences") 設計）
NS_PREFERENCES = ("investor", "preferences")
NS_WATCHLIST = ("investor", "watchlist")
NS_HOLDINGS = ("investor", "holdings")
NS_ALERTS = ("investor", "price_alerts")
NS_DECISIONS = ("investor", "decisions")
ALL_NAMESPACES = (NS_PREFERENCES, NS_WATCHLIST, NS_HOLDINGS, NS_ALERTS, NS_DECISIONS)

DEFAULT_RISK_TOLERANCE = "穩健"
DEFAULT_HORIZON_DAYS = 20


def _today_str() -> str:
    """回傳台灣日期（YYYY-MM-DD）；若處於測驗模式則回傳截止日。"""
    cutoff = pattern_data.price_cutoff()
    if cutoff:
        return cutoff
    return datetime.now(TAIWAN_TZ).date().isoformat()


def format_taiwan_timestamp(ts: object) -> str:
    """將 SqliteStore / InMemoryStore 的 UTC 時間戳記轉成台灣時間（UTC+8，YYYY-MM-DD HH:MM）。"""
    if ts is None:
        return ""
    try:
        if isinstance(ts, datetime):
            dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        else:
            raw = str(ts).strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(TAIWAN_TZ).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def resolve_stock_identity(raw: str) -> dict[str, str]:
    """盡力將使用者輸入的代號或名稱轉為標準 {"code", "name", "market", "currency"}。"""
    text = raw.strip()
    if not text:
        raise ValueError("股票代號或名稱不能是空的。")

    ticker = re.sub(r"\.TWO?$", "", text.upper()).replace("-", ".")
    try:
        stocks = screener_data.load_stocks_all()
    except Exception:
        stocks = []

    for s in stocks:
        if s["code"].upper() == ticker or s["name"].casefold() == text.casefold():
            market = s.get("market", "TW")
            return {
                "code": s["code"],
                "name": s["name"],
                "market": market,
                "currency": "USD" if market == "US" else "TWD",
            }

    if len(text) >= 2:
        partial = [s for s in stocks if text.casefold() in s["name"].casefold()]
        if len(partial) == 1:
            s = partial[0]
            market = s.get("market", "TW")
            return {
                "code": s["code"],
                "name": s["name"],
                "market": market,
                "currency": "USD" if market == "US" else "TWD",
            }

    try:
        code = pattern_data.resolve(text)
        name = pattern_data.stock_name(code) or text
        return {"code": code, "name": name, "market": "TW", "currency": "TWD"}
    except Exception:
        pass

    is_us = bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9.]{0,9}", ticker))
    return {
        "code": ticker if is_us else text,
        "name": text,
        "market": "US" if is_us else "TW",
        "currency": "USD" if is_us else "TWD",
    }


def _split_stocks(raw: str) -> list[str]:
    return [part.strip() for part in re.split(r"[,，、;；\s]+", raw.strip()) if part.strip()]


def _alert_key(code: str, direction: str, price: float) -> str:
    return f"{code.upper()}:{direction}:{round(float(price), 2):g}"


def _pref_item_key(kind: str, text: str) -> str:
    return f"{kind}:{text.strip()}"


# --- Store 開啟與全域實例管理（對齊 W15 open_store()） -----------------------


def open_store(db_path: Path | None = None) -> SqliteStore:
    """開啟 SQLite 長期記憶資料庫（預設 data/memory.db）。"""
    path = Path(db_path) if db_path else DEFAULT_MEMORY_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def close_store(store: BaseStore | None) -> None:
    """安全關閉 SqliteStore 的底層 SQLite 連線。"""
    conn = getattr(store, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


_STORE: BaseStore | None = None


def get_store() -> BaseStore:
    """取得目前使用的 BaseStore（預設開啟 data/memory.db 的 SqliteStore）。"""
    global _STORE
    if _STORE is None:
        _STORE = open_store()
    return _STORE


def set_store(store: BaseStore | None) -> BaseStore | None:
    """測試或切換資料庫用：替換全域 BaseStore 實例。"""
    global _STORE
    prev, _STORE = _STORE, store
    return prev


def resolve_runtime_store(runtime: ToolRuntime | None = None) -> BaseStore:
    """在 Agent 執行期優先使用 LangGraph 注入的 runtime.store；離線單測時退回 get_store()。"""
    store = getattr(runtime, "store", None)
    return store if store is not None else get_store()


# --- 純資料層操作（接受任何 BaseStore：SqliteStore / InMemoryStore） ----------


def count_memories(store: BaseStore) -> int:
    """統計目前所有 namespace 中共保存幾筆長期記憶項目。"""
    return sum(len(store.search(ns, limit=500)) for ns in ALL_NAMESPACES)


def load_profile(store: BaseStore) -> dict:
    """從 BaseStore 組裝出標準化的使用者檔案 dict（相容風險審核與網頁介面）。"""
    preferences: dict = {
        "risk_tolerance": DEFAULT_RISK_TOLERANCE,
        "default_horizon_days": DEFAULT_HORIZON_DAYS,
        "focus_signals": [],
        "notes": [],
    }
    for item in store.search(NS_PREFERENCES, limit=200):
        val = item.value or {}
        if item.key == "risk_tolerance" and val.get("value") in ("保守", "穩健", "積極"):
            preferences["risk_tolerance"] = val["value"]
        elif item.key == "default_horizon_days" and isinstance(val.get("value"), int):
            preferences["default_horizon_days"] = val["value"]
        elif val.get("kind") == "focus_signal" and val.get("text"):
            preferences["focus_signals"].append(str(val["text"]))
        elif val.get("kind") == "note" and val.get("text"):
            preferences["notes"].append(str(val["text"]))
        elif val.get("preference"):
            preferences["notes"].append(f"{item.key}: {val['preference']}")

    preferences["focus_signals"].sort()
    preferences["notes"].sort()

    watchlist = sorted(
        (dict(item.value) for item in store.search(NS_WATCHLIST, limit=200)),
        key=lambda x: str(x.get("code", "")),
    )
    holdings = sorted(
        (dict(item.value) for item in store.search(NS_HOLDINGS, limit=200)),
        key=lambda x: str(x.get("code", "")),
    )
    price_alerts = sorted(
        (dict(item.value) for item in store.search(NS_ALERTS, limit=200)),
        key=lambda x: (str(x.get("code", "")), float(x.get("price", 0))),
    )
    return {
        "watchlist": watchlist,
        "holdings": holdings,
        "preferences": preferences,
        "price_alerts": price_alerts,
    }


def load_decisions(store: BaseStore) -> list[dict]:
    """讀取所有歷史投資決策日誌（依建立順序排序）。"""
    items = [dict(item.value) for item in store.search(NS_DECISIONS, limit=500)]
    items.sort(key=lambda x: (str(x.get("date", "")), str(x.get("id", ""))))
    return items


def add_watchlist(store: BaseStore, raw_stocks: str, note: str = "") -> dict:
    today = _today_str()
    added: list[dict] = []
    updated: list[dict] = []
    for token in _split_stocks(raw_stocks):
        info = resolve_stock_identity(token)
        key = info["code"].upper()
        old = store.get(NS_WATCHLIST, key)
        entry = {
            "code": info["code"],
            "name": info["name"],
            "market": info["market"],
            "note": note.strip(),
            "updated_at": today,
        }
        store.put(NS_WATCHLIST, key, entry)
        if old is None:
            added.append(entry)
        else:
            updated.append({"before": old.value, "after": entry})
    return {"added": added, "updated": updated, "watchlist": load_profile(store)["watchlist"]}


def remove_watchlist(store: BaseStore, raw_stocks: str) -> dict:
    removed: list[str] = []
    for token in _split_stocks(raw_stocks):
        key = resolve_stock_identity(token)["code"].upper()
        if store.get(NS_WATCHLIST, key) is not None:
            store.delete(NS_WATCHLIST, key)
            removed.append(key)
    return {"removed_count": len(removed), "removed_codes": removed, "watchlist": load_profile(store)["watchlist"]}


def set_holding(store: BaseStore, raw_stock: str, shares: float, avg_cost: float) -> dict:
    if shares <= 0 or avg_cost <= 0:
        raise ValueError("shares（股數）與 avg_cost（平均成本）都必須大於 0。")
    info = resolve_stock_identity(raw_stock)
    key = info["code"].upper()
    old = store.get(NS_HOLDINGS, key)
    entry = {
        "code": info["code"],
        "name": info["name"],
        "market": info["market"],
        "shares": round(float(shares), 4),
        "avg_cost": round(float(avg_cost), 4),
        "currency": info["currency"],
        "updated_at": _today_str(),
    }
    store.put(NS_HOLDINGS, key, entry)
    return {
        "saved": entry,
        "before": old.value if old is not None else None,
        "holdings": load_profile(store)["holdings"],
    }


def remove_holding(store: BaseStore, raw_stock: str) -> dict:
    key = resolve_stock_identity(raw_stock)["code"].upper()
    old = store.get(NS_HOLDINGS, key)
    if old is not None:
        store.delete(NS_HOLDINGS, key)
    return {
        "removed_count": 1 if old is not None else 0,
        "removed": old.value if old is not None else None,
        "holdings": load_profile(store)["holdings"],
    }


def set_preference(
    store: BaseStore,
    risk_tolerance: str | None = None,
    default_horizon_days: int | None = None,
    focus_signal: str | None = None,
    note: str | None = None,
) -> dict:
    changes: list[str] = []
    if risk_tolerance:
        if risk_tolerance not in ("保守", "穩健", "積極"):
            raise ValueError("risk_tolerance 只能是「保守」、「穩健」或「積極」。")
        old = store.get(NS_PREFERENCES, "risk_tolerance")
        store.put(NS_PREFERENCES, "risk_tolerance", {"value": risk_tolerance})
        if old is not None and old.value.get("value") != risk_tolerance:
            changes.append(f"風險屬性已更新為「{risk_tolerance}」（原本：{old.value.get('value')}）")
        else:
            changes.append(f"已記住風險屬性：{risk_tolerance}")
    if default_horizon_days is not None:
        if not 1 <= default_horizon_days <= 500:
            raise ValueError("default_horizon_days 必須在 1 到 500 之間。")
        days = int(default_horizon_days)
        old = store.get(NS_PREFERENCES, "default_horizon_days")
        store.put(NS_PREFERENCES, "default_horizon_days", {"value": days})
        if old is not None and old.value.get("value") != days:
            changes.append(f"預設投資週期已更新為 {days} 日（原本：{old.value.get('value')} 日）")
        else:
            changes.append(f"已記住預設投資週期：{days} 日")
    if focus_signal and focus_signal.strip():
        sig = focus_signal.strip()
        key = _pref_item_key("signal", sig)
        store.put(NS_PREFERENCES, key, {"kind": "focus_signal", "text": sig})
        changes.append(f"已記住特別關注訊號：{sig}")
    if note and note.strip():
        text = note.strip()
        key = _pref_item_key("note", text)
        store.put(NS_PREFERENCES, key, {"kind": "note", "text": text})
        changes.append(f"已記住偏好備註：{text}")
    return {"changes": changes, "preferences": load_profile(store)["preferences"]}


def remove_preference(
    store: BaseStore,
    target: str = "",
    reset_risk_tolerance: bool = False,
    reset_horizon_days: bool = False,
) -> dict:
    """刪除指定的關注訊號／偏好備註，或將風險屬性／預設週期還原為預設值（對應 W15 forget）。"""
    removed: list[str] = []
    if reset_risk_tolerance and store.get(NS_PREFERENCES, "risk_tolerance") is not None:
        store.delete(NS_PREFERENCES, "risk_tolerance")
        removed.append("risk_tolerance（已還原預設：穩健）")
    if reset_horizon_days and store.get(NS_PREFERENCES, "default_horizon_days") is not None:
        store.delete(NS_PREFERENCES, "default_horizon_days")
        removed.append("default_horizon_days（已還原預設：20 日）")

    needle = target.strip()
    if needle:
        needle_cf = needle.casefold()
        for item in store.search(NS_PREFERENCES, limit=200):
            val = item.value or {}
            text = str(val.get("text") or val.get("preference") or "")
            if (
                item.key == needle
                or item.key.casefold() == needle_cf
                or (text and needle_cf in text.casefold())
            ):
                store.delete(NS_PREFERENCES, item.key)
                removed.append(text or item.key)

    return {"removed_count": len(removed), "removed": removed, "preferences": load_profile(store)["preferences"]}


def add_alert(
    store: BaseStore,
    raw_stock: str,
    direction: Literal["above", "below"],
    price: float,
    note: str = "",
) -> dict:
    if price <= 0:
        raise ValueError("提醒價位 price 必須大於 0。")
    info = resolve_stock_identity(raw_stock)
    key = _alert_key(info["code"], direction, price)
    old = store.get(NS_ALERTS, key)
    entry = {
        "code": info["code"],
        "name": info["name"],
        "direction": direction,
        "price": round(float(price), 2),
        "currency": info["currency"],
        "note": note.strip(),
        "created_at": _today_str(),
    }
    store.put(NS_ALERTS, key, entry)
    return {
        "added": entry,
        "before": old.value if old is not None else None,
        "price_alerts": load_profile(store)["price_alerts"],
    }


def remove_alert(store: BaseStore, raw_stock: str, price: float | None = None) -> dict:
    code = resolve_stock_identity(raw_stock)["code"].upper()
    removed: list[dict] = []
    for item in store.search(NS_ALERTS, limit=200):
        val = item.value or {}
        if str(val.get("code", "")).upper() == code and (
            price is None or abs(float(val.get("price", -1)) - float(price)) < 1e-6
        ):
            store.delete(NS_ALERTS, item.key)
            removed.append(dict(val))
    return {"removed_count": len(removed), "removed": removed, "price_alerts": load_profile(store)["price_alerts"]}


def _next_decision_id(store: BaseStore) -> str:
    max_num = 0
    for item in store.search(NS_DECISIONS, limit=500):
        m = re.fullmatch(r"dec-(\d+)", item.key)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"dec-{max_num + 1:04d}"


def log_decision(
    store: BaseStore,
    raw_stock: str,
    reason: str,
    horizon_days: int = 20,
    action: str = "評估買入",
    entry_price: float | None = None,
    risk_score: float | None = None,
    outcome_note: str = "",
) -> dict:
    info = resolve_stock_identity(raw_stock)
    dec_id = _next_decision_id(store)
    record = {
        "id": dec_id,
        "date": _today_str(),
        "code": info["code"],
        "name": info["name"],
        "market": info["market"],
        "currency": info["currency"],
        "action": action.strip() or "評估買入",
        "horizon_days": int(horizon_days),
        "reason": reason.strip(),
        "entry_price": None if entry_price is None else round(float(entry_price), 2),
        "risk_score": None if risk_score is None else round(float(risk_score), 1),
        "outcome_note": outcome_note.strip(),
    }
    store.put(NS_DECISIONS, dec_id, record)
    return {"logged": record, "total_decisions": len(load_decisions(store))}


def remove_decision(
    store: BaseStore,
    decision_id: str = "",
    raw_stock: str = "",
    query: str = "",
) -> dict:
    """刪除指定 ID 或符合標的／關鍵字的歷史投資決策日誌。"""
    removed: list[dict] = []
    if decision_id.strip():
        key = decision_id.strip()
        old = store.get(NS_DECISIONS, key)
        if old is not None:
            store.delete(NS_DECISIONS, key)
            removed.append(dict(old.value))
    else:
        target_code = resolve_stock_identity(raw_stock)["code"].upper() if raw_stock.strip() else None
        q = query.strip().casefold()
        for item in store.search(NS_DECISIONS, limit=500):
            val = item.value or {}
            code_ok = target_code is None or str(val.get("code", "")).upper() == target_code
            blob = f"{val.get('name', '')} {val.get('reason', '')} {val.get('outcome_note', '')}".casefold()
            query_ok = not q or q in blob
            if (target_code is not None or q) and code_ok and query_ok:
                store.delete(NS_DECISIONS, item.key)
                removed.append(dict(val))
    return {"removed_count": len(removed), "removed": removed, "total_decisions": len(load_decisions(store))}


def clear_all(store: BaseStore) -> int:
    """清空所有 namespace 內的長期記憶，回傳共刪除幾筆項目。"""
    removed = 0
    for ns in ALL_NAMESPACES:
        for item in store.search(ns, limit=500):
            store.delete(ns, item.key)
            removed += 1
    return removed


def visible_profile(store: BaseStore) -> dict:
    """給 Agent 看的自選股／持股／價位提醒：測驗模式只回傳截止日（含）以前加入或更新的項目。

    寫入時仍用 load_profile()（完整資料）。偏好（風險屬性等）沒有日期，照常回傳。（劉碩文，測驗模式防洩漏）
    """
    profile = load_profile(store)
    cutoff = pattern_data.price_cutoff()
    if not cutoff:
        return profile
    for key, date_field in (("watchlist", "updated_at"), ("holdings", "updated_at"), ("price_alerts", "created_at")):
        profile[key] = [item for item in profile[key] if str(item.get(date_field, "")) <= cutoff]
    return profile


def visible_decisions(store: BaseStore) -> list[dict]:
    """給 Agent 看的決策紀錄：測驗模式只回傳截止日（含）以前的，避免看到「未來」的決定。"""
    decisions = load_decisions(store)
    cutoff = pattern_data.price_cutoff()
    if not cutoff:
        return decisions
    return [d for d in decisions if str(d.get("date", "")) <= cutoff]


def search_decisions(
    store: BaseStore,
    stock: str | None = None,
    query: str = "",
    limit: int = 5,
) -> list[dict]:
    """從歷史投資決策中找出同標的或理由相似的紀錄（依相關性與日期排序）。"""
    decisions = visible_decisions(store)
    if not decisions:
        return []
    target_code = resolve_stock_identity(stock)["code"].upper() if stock else None
    tokens = [
        t.casefold()
        for t in re.findall(r"[A-Za-z0-9]+|[\u3400-\u9fff]{2,}", query or "")
        if len(t) >= 2
    ]
    scored: list[tuple[int, str, dict]] = []
    for idx, rec in enumerate(decisions):
        score = 0
        if target_code and rec.get("code", "").upper() == target_code:
            score += 5
        blob = f"{rec.get('name', '')} {rec.get('reason', '')} {rec.get('outcome_note', '')}".casefold()
        for tok in tokens:
            if tok in blob:
                score += 2
        if not target_code and not tokens:
            score = 1
        if score > 0:
            scored.append((score, f"{rec.get('date', '')}-{idx:04d}", rec))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:limit]]


def format_context_summary(store: BaseStore) -> str:
    """產出精簡的長期記憶摘要，供 with_memories() 每次呼叫 LLM 前動態注入系統提示。"""
    profile = visible_profile(store)
    decisions = visible_decisions(store)
    lines: list[str] = []
    prefs = profile["preferences"]
    lines.append(
        f"- 風險屬性：{prefs.get('risk_tolerance', DEFAULT_RISK_TOLERANCE)}；"
        f"預設投資週期：{prefs.get('default_horizon_days', DEFAULT_HORIZON_DAYS)} 個交易日"
    )
    if prefs.get("focus_signals"):
        lines.append("- 特別關注訊號：" + "、".join(prefs["focus_signals"]))
    if prefs.get("notes"):
        lines.append("- 其他偏好：" + "；".join(prefs["notes"][-5:]))
    if profile["watchlist"]:
        wl = "、".join(f"{x['code']} {x['name']}" for x in profile["watchlist"])
        lines.append(f"- 自選股清單：{wl}")
    if profile["holdings"]:
        hd = "、".join(
            f"{x['code']} {x['name']}（{x['shares']:g} 股，均價 {x['avg_cost']:g} {x['currency']}）"
            for x in profile["holdings"]
        )
        lines.append(f"- 現有持股：{hd}")
    if profile["price_alerts"]:
        al = "、".join(
            f"{x['code']} {x['name']} {'站上' if x['direction'] == 'above' else '跌破'} {x['price']:g}"
            for x in profile["price_alerts"][-5:]
        )
        lines.append(f"- 關注價位提醒：{al}")
    if decisions:
        lines.append(f"- 歷史決策日誌：共 {len(decisions)} 筆（需要細部比對或刪除時請呼叫記憶工具）。")
    return "\n".join(lines)


def with_memories(request: ModelRequest) -> str:
    """W15 TODO 3：動態系統提示函式，搭配 dynamic_prompt(with_memories) 在每次 LLM 呼叫前執行。"""
    base = request.system_message.content if request.system_message is not None else ""
    store = getattr(getattr(request, "runtime", None), "store", None) or get_store()
    summary = format_context_summary(store)
    return (
        f"{base}\n"
        "目前讀取到的使用者長期記憶（存於 data/memory.db，程式重啟後仍保留；"
        "若使用者更新偏好或要求忘記，請呼叫 update_user_memory）：\n"
        f"{summary}\n"
    )


# --- 給 LLM 呼叫的記憶工具（透過 LangChain 1.x ToolRuntime 存取 runtime.store） --

MemoryCategory = Literal["all", "watchlist", "holdings", "preferences", "alerts", "decisions"]
MemoryAction = Literal[
    "add_watchlist",
    "remove_watchlist",
    "set_holding",
    "remove_holding",
    "set_preference",
    "remove_preference",
    "add_alert",
    "remove_alert",
    "log_decision",
    "remove_decision",
    "clear_all",
]


@tool(parse_docstring=True)
def get_user_memory(
    category: MemoryCategory = "all",
    stock: str | None = None,
    query: str = "",
    runtime: ToolRuntime = None,
) -> str:
    """Read the user's persistent cross-session memory stored in SQLite (data/memory.db): watchlist, current
    holdings (shares and average cost), risk preferences, price alerts, and past investment decision logs.
    Use it whenever the user refers to "my watchlist", "my holdings", "my preferences", or "my past investments",
    or before auditing a new investment idea.

    Args:
        category: Which part of memory to read: "all", "watchlist", "holdings", "preferences", "alerts", or "decisions".
        stock: Optional stock code or name to filter past decisions or check a specific stock, e.g. "2330" or "NVDA".
        query: Optional keywords to search similar past investment reasons in decision logs, e.g. "演講" or "追高".
    """
    try:
        store = resolve_runtime_store(runtime)
        profile = visible_profile(store)
        if category == "watchlist":
            payload = {"watchlist": profile["watchlist"]}
        elif category == "holdings":
            payload = {"holdings": profile["holdings"]}
        elif category == "preferences":
            payload = {"preferences": profile["preferences"]}
        elif category == "alerts":
            payload = {"price_alerts": profile["price_alerts"]}
        elif category == "decisions":
            payload = {"decisions": search_decisions(store, stock=stock, query=query, limit=8)}
        else:
            payload = {
                **profile,
                "recent_decisions": search_decisions(store, stock=stock, query=query, limit=5),
            }
        return json.dumps({"tool": "get_user_memory", "category": category, "data": payload}, ensure_ascii=False)
    except Exception as error:
        return json.dumps({"error": f"讀取長期記憶失敗：{error}"}, ensure_ascii=False)


@tool(parse_docstring=True)
def update_user_memory(
    action: MemoryAction,
    stock: str = "",
    shares: float | None = None,
    avg_cost: float | None = None,
    risk_tolerance: Literal["保守", "穩健", "積極"] | None = None,
    default_horizon_days: int | None = None,
    alert_direction: Literal["above", "below"] | None = None,
    alert_price: float | None = None,
    reason: str = "",
    outcome_note: str = "",
    note: str = "",
    decision_id: str = "",
    runtime: ToolRuntime = None,
) -> str:
    """Save, update, or forget/delete the user's persistent cross-session memory in SQLite (data/memory.db)
    so changes survive restarts and immediately refresh the system prompt. Use it when the user states,
    updates, or asks to forget their watchlist, holdings and cost, risk preference/notes, target alert price,
    investment decision logs, or asks to clear all saved memory.

    Args:
        action: Operation to perform: "add_watchlist", "remove_watchlist", "set_holding", "remove_holding",
            "set_preference", "remove_preference", "add_alert", "remove_alert", "log_decision",
            "remove_decision", or "clear_all".
        stock: Stock code(s) or name(s). For watchlist actions, multiple items may be comma-separated like "2330, 聯發科".
        shares: Total shares held (required for "set_holding"; Taiwan stock 1 lot = 1000 shares).
        avg_cost: Average cost per share (required for "set_holding").
        risk_tolerance: Risk profile for "set_preference": "保守", "穩健", or "積極".
        default_horizon_days: Preferred holding horizon in trading days for "set_preference" or "log_decision".
        alert_direction: For "add_alert": "above" (站上) or "below" (跌破).
        alert_price: Target price for "add_alert" or optional filter for "remove_alert".
        reason: Investment rationale to record when action is "log_decision", or keyword filter for "remove_decision".
        outcome_note: Optional actual result or reflection note when action is "log_decision".
        note: Optional memo/focus signal text for "set_preference", or text/keyword to forget for "remove_preference".
        decision_id: Optional decision ID (e.g. "dec-0001") to delete when action is "remove_decision".
    """
    if pattern_data.price_cutoff():
        # 測驗模式（quiz_mode 也會把這個工具拿掉，這裡再擋一次）
        return json.dumps(
            {"error": "測驗模式是假設的情境，不會寫入長期記憶。請直接回答問題。"}, ensure_ascii=False
        )
    try:
        store = resolve_runtime_store(runtime)
        if action == "add_watchlist":
            result = add_watchlist(store, stock, note=note)
        elif action == "remove_watchlist":
            result = remove_watchlist(store, stock)
        elif action == "set_holding":
            if shares is None or avg_cost is None:
                return json.dumps({"error": "set_holding 需要提供 shares（股數）與 avg_cost（平均成本）。"}, ensure_ascii=False)
            result = set_holding(store, stock, shares=shares, avg_cost=avg_cost)
        elif action == "remove_holding":
            result = remove_holding(store, stock)
        elif action == "set_preference":
            result = set_preference(
                store,
                risk_tolerance=risk_tolerance,
                default_horizon_days=default_horizon_days,
                focus_signal=note if note and not risk_tolerance and not default_horizon_days else None,
                note=note if (risk_tolerance or default_horizon_days) else None,
            )
        elif action == "remove_preference":
            result = remove_preference(
                store,
                target=note or reason,
                reset_risk_tolerance=risk_tolerance is not None,
                reset_horizon_days=default_horizon_days is not None,
            )
        elif action == "add_alert":
            if alert_direction is None or alert_price is None:
                return json.dumps({"error": "add_alert 需要提供 alert_direction（above/below）與 alert_price。"}, ensure_ascii=False)
            result = add_alert(store, stock, direction=alert_direction, price=alert_price, note=note)
        elif action == "remove_alert":
            result = remove_alert(store, stock, price=alert_price)
        elif action == "log_decision":
            if not stock or not reason:
                return json.dumps({"error": "log_decision 需要提供 stock（標的）與 reason（理由）。"}, ensure_ascii=False)
            result = log_decision(
                store,
                raw_stock=stock,
                reason=reason,
                horizon_days=default_horizon_days or DEFAULT_HORIZON_DAYS,
                entry_price=avg_cost,
                outcome_note=outcome_note,
            )
        elif action == "remove_decision":
            if not decision_id and not stock and not reason and not note:
                return json.dumps({"error": "remove_decision 需要提供 decision_id、stock 或關鍵字（reason/note）。"}, ensure_ascii=False)
            result = remove_decision(store, decision_id=decision_id, raw_stock=stock, query=reason or note)
        elif action == "clear_all":
            removed_count = clear_all(store)
            result = {"removed_count": removed_count}
        else:
            return json.dumps({"error": f"不支援的操作：{action}"}, ensure_ascii=False)

        return json.dumps(
            {
                "tool": "update_user_memory",
                "action": action,
                "status": "saved",
                "result": result,
                "note": "已同步更新本地 SQLite 長期記憶庫（data/memory.db），重啟後仍會保留並即時反映於系統提示。",
            },
            ensure_ascii=False,
        )
    except Exception as error:
        return json.dumps({"error": f"更新長期記憶失敗：{error}"}, ensure_ascii=False)
