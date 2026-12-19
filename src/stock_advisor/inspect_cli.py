"""免 LLM 的輕量檢查指令（不呼叫模型、不消耗 Token；對應 W15 課堂檢查工具設計）。

提供三個終端機檢查工具：
1. uv run stock-advisor-tools            查看整合版 Agent 載入的所有工具、來源（Python / MCP）與參數 Schema
2. uv run stock-advisor-memory [--clear] 查看或清空 data/memory.db（SqliteStore）內的跨對話長期記憶
3. uv run stock-advisor-prompt           透過 with_memories() 檢視整合版每次呼叫 LLM 前動態組裝的 System Prompt
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Sequence

from langchain_core.messages import SystemMessage

from stock_advisor.agent import PERSONA, load_tools
from stock_advisor.memory import (
    ALL_NAMESPACES,
    DEFAULT_MEMORY_DB,
    clear_all,
    count_memories,
    format_taiwan_timestamp,
    get_store,
    load_decisions,
    load_profile,
    with_memories,
)


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _is_mcp_tool(tool_obj: object) -> bool:
    coroutine = getattr(tool_obj, "coroutine", None)
    module_name = getattr(coroutine, "__module__", "") if coroutine is not None else ""
    if "langchain_mcp_adapters" in module_name:
        return True
    return getattr(tool_obj, "name", "") == "show_chart"


def _extract_schema(tool_obj: object) -> dict:
    # 優先取 tool_call_schema（已自動隱藏 ToolRuntime 等內部注入參數，與送給 LLM 的 Schema 一致）
    for attr in ("tool_call_schema", "args_schema"):
        schema = getattr(tool_obj, attr, None)
        if isinstance(schema, dict):
            return schema
        if hasattr(schema, "model_json_schema"):
            try:
                return schema.model_json_schema()
            except Exception:
                continue
    return {}


def format_system_prompt() -> tuple[str, str]:
    """以 W15 課堂 SimpleNamespace 方式直接呼叫 with_memories()，免 LLM 取得動態 System Prompt。"""
    store = get_store()
    fake_request = SimpleNamespace(
        system_message=SystemMessage(PERSONA),
        runtime=SimpleNamespace(store=store),
    )
    full_prompt = with_memories(fake_request)
    memory_block = full_prompt[len(PERSONA):].lstrip("\n") if full_prompt.startswith(PERSONA) else full_prompt
    return full_prompt, memory_block


def main_tools(argv: Sequence[str] | None = None) -> None:
    """列出整合版 Agent 載入的所有工具（不呼叫 LLM）。"""
    _configure_streams()
    parser = argparse.ArgumentParser(
        prog="stock-advisor-tools",
        description="免 LLM 查看整合版 StockAgent 載入的所有工具（含 Python 工具與 MCP Server 工具）。",
    )
    parser.add_argument(
        "--brief",
        action="store_true",
        help="精簡模式：只顯示工具名稱、來源與單行說明，不展開參數 JSON Schema",
    )
    args = parser.parse_args(argv)

    tools = asyncio.run(load_tools())
    mcp_count = sum(1 for t in tools if _is_mcp_tool(t))
    py_count = len(tools) - mcp_count
    print(f"整合版 StockAgent 共載入 {len(tools)} 個工具（Python 工具 {py_count} 個、MCP Server 工具 {mcp_count} 個）")
    print("=" * 72)

    for idx, tool_obj in enumerate(tools, start=1):
        source = "[MCP server]" if _is_mcp_tool(tool_obj) else "[Python tool]"
        name = getattr(tool_obj, "name", "<unknown>")
        desc = (getattr(tool_obj, "description", "") or "").strip()
        first_line = desc.splitlines()[0] if desc else "（無說明）"

        if args.brief:
            print(f"{idx}. {name}  {source}")
            print(f"   {first_line}")
            continue

        print(f"{idx}. {name}  {source}")
        print(f"   說明：{desc or '（無說明）'}")
        schema = _extract_schema(tool_obj)
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        required = set(schema.get("required", [])) if isinstance(schema, dict) else set()
        if properties:
            print("   參數：")
            for param_name, spec in properties.items():
                req_tag = "必填" if param_name in required else "選填"
                param_type = spec.get("type") or (
                    " | ".join(str(x.get("type", x)) for x in spec.get("anyOf", []))
                    if "anyOf" in spec
                    else "any"
                )
                enum_vals = spec.get("enum")
                enum_text = f"（可選：{', '.join(map(str, enum_vals))}）" if enum_vals else ""
                param_desc = (spec.get("description") or "").strip()
                desc_text = f" — {param_desc}" if param_desc else ""
                print(f"     - {param_name} [{param_type}, {req_tag}]{enum_text}{desc_text}")
        else:
            print("   參數：（無參數）")
        print("-" * 72)


def _describe_store_backend(store: object) -> str:
    cls_name = type(store).__name__
    conn = getattr(store, "conn", None)
    if conn is not None:
        try:
            row = conn.execute("PRAGMA database_list").fetchone()
            if row and row[2]:
                return f"{cls_name}（{row[2]}）"
        except Exception:
            pass
        return f"{cls_name}（{DEFAULT_MEMORY_DB}）"
    return cls_name


def main_memory(argv: Sequence[str] | None = None) -> None:
    """查看或清空 SqliteStore（data/memory.db）中的跨對話長期記憶（不呼叫 LLM）。"""
    _configure_streams()
    parser = argparse.ArgumentParser(
        prog="stock-advisor-memory",
        description="免 LLM 查看或清空整合版 StockAgent 的跨對話長期記憶（SqliteStore：data/memory.db）。",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="清空所有長期記憶項目（移除所有 namespace 資料，還原為預設空白狀態）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以原始 JSON 格式輸出目前記憶內容",
    )
    args = parser.parse_args(argv)

    store = get_store()
    backend_desc = _describe_store_backend(store)

    if args.clear:
        removed = clear_all(store)
        if removed:
            print(f"已清空長期記憶（{backend_desc}）：共移除 {removed} 筆項目。")
        else:
            print(f"長期記憶原本即為空白（{backend_desc} 無既有項目）。")
        return

    profile = load_profile(store)
    decisions = load_decisions(store)
    total_items = count_memories(store)

    if args.json:
        print(
            json.dumps(
                {"store": backend_desc, "total_items": total_items, "profile": profile, "decisions": decisions},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    prefs = profile["preferences"]
    print(f"長期記憶儲存後端：{backend_desc}（共 {total_items} 筆儲存項目）")
    print("=" * 72)

    print("【偏好設定】")
    print(f"  - 風險屬性：{prefs.get('risk_tolerance', '穩健')}")
    print(f"  - 預設投資週期：{prefs.get('default_horizon_days', 20)} 個交易日")
    focus_signals = prefs.get("focus_signals") or []
    notes = prefs.get("notes") or []
    print(f"  - 關注訊號：{'、'.join(focus_signals) if focus_signals else '（無）'}")
    print(f"  - 其他偏好：{'；'.join(notes) if notes else '（無）'}")

    print("\n【自選股清單】")
    watchlist = profile.get("watchlist") or []
    if not watchlist:
        print("  （尚無資料）")
    else:
        for item in watchlist:
            note = f"｜備註：{item['note']}" if item.get("note") else ""
            updated = f"（更新：{item['updated_at']}）" if item.get("updated_at") else ""
            print(f"  - {item['code']} {item['name']} [{item.get('market', 'TW')}]{note} {updated}".rstrip())

    print("\n【現有持股】")
    holdings = profile.get("holdings") or []
    if not holdings:
        print("  （尚無資料）")
    else:
        for item in holdings:
            updated = f"（更新：{item['updated_at']}）" if item.get("updated_at") else ""
            print(
                f"  - {item['code']} {item['name']} [{item.get('market', 'TW')}]："
                f"{item['shares']:g} 股，均價 {item['avg_cost']:g} {item.get('currency', 'TWD')} {updated}".rstrip()
            )

    print("\n【關注價位提醒】")
    alerts = profile.get("price_alerts") or []
    if not alerts:
        print("  （尚無資料）")
    else:
        for item in alerts:
            direction = "站上" if item.get("direction") == "above" else "跌破"
            note = f"｜{item['note']}" if item.get("note") else ""
            print(
                f"  - {item['code']} {item['name']} {direction} {item['price']:g} "
                f"{item.get('currency', 'TWD')}{note}"
            )

    print(f"\n【歷史投資決策日誌】（共 {len(decisions)} 筆）")
    if not decisions:
        print("  （尚無資料）")
    else:
        for rec in decisions:
            entry = f"，進場價 {rec['entry_price']:g} {rec.get('currency', '')}".rstrip() if rec.get("entry_price") is not None else ""
            risk = f"，風險分數 {rec['risk_score']:g}" if rec.get("risk_score") is not None else ""
            outcome = f"\n      覆盤備註：{rec['outcome_note']}" if rec.get("outcome_note") else ""
            print(
                f"  - [{rec.get('id', '-')}] {rec.get('date', '')} {rec.get('code', '')} {rec.get('name', '')} "
                f"({rec.get('action', '評估買入')}，預計 {rec.get('horizon_days', 20)} 日{entry}{risk})\n"
                f"      理由：{rec.get('reason', '')}{outcome}"
            )

    if total_items > 0:
        print("\n【底層 Store 原始鍵值與台灣時間（UTC+8）】")
        for ns in ALL_NAMESPACES:
            for raw_item in store.search(ns, limit=100):
                tw_time = format_taiwan_timestamp(getattr(raw_item, "updated_at", None))
                time_tag = f"  (saved {tw_time})" if tw_time else ""
                print(f"  - {'.'.join(ns)} / {raw_item.key}{time_tag}")


def main_prompt(argv: Sequence[str] | None = None) -> None:
    """透過 with_memories() 檢視整合版每次呼叫 LLM 前動態注入的 System Prompt（不呼叫 LLM）。"""
    _configure_streams()
    parser = argparse.ArgumentParser(
        prog="stock-advisor-prompt",
        description="免 LLM 檢視整合版 StockAgent 透過 @dynamic_prompt(with_memories) 組裝的動態 System Prompt。",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--memory-only",
        action="store_true",
        help="只顯示由 with_memories() 自 SqliteStore 動態注入的長期記憶區塊",
    )
    group.add_argument(
        "--raw",
        action="store_true",
        help="只輸出原始 System Prompt 全文（不附標題分隔線，方便重導向或比對）",
    )
    args = parser.parse_args(argv)

    full_prompt, memory_block = format_system_prompt()

    if args.memory_only:
        print(memory_block, end="")
        return

    if args.raw:
        print(full_prompt, end="")
        return

    print(f"整合版 StockAgent 動態 System Prompt（總長度：{len(full_prompt)} 字元）")
    print("=" * 72)
    print("[1/2] 靜態系統提示（PERSONA = PATTERN_PERSONA + TEAM_RULES）")
    print("-" * 72)
    print(PERSONA.strip())
    print("\n" + "=" * 72)
    print("[2/2] 動態長期記憶區塊（由 dynamic_prompt(with_memories) 每次呼叫 LLM 前即時讀取）")
    print("-" * 72)
    print(memory_block.strip())
