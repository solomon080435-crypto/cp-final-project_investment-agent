"""在終端機印出工具收到什麼參數、回了什麼結果，以及 Agent 最後的回答；出錯時印出重點和提示。"""

import json
import os
import unicodedata

HINTS = [
    ("[401]", "金鑰被拒絕：檢查 .env（等號後面直接接金鑰，不要引號、不要空白），或到 build.nvidia.com 產生新的金鑰。"),
    ("[403]", "金鑰被拒絕：檢查 .env（等號後面直接接金鑰，不要引號、不要空白），或到 build.nvidia.com 產生新的金鑰。"),
    ("[404]", "找不到模型（可能下架了）：修改 .env 裡的 NVIDIA_LLM_MODEL，或問助教。"),
    ("[410]", "模型下架了：修改 .env 裡的 NVIDIA_LLM_MODEL，或問助教。"),
    ("[429]", "免費的伺服器太忙：等一分鐘再問一次。"),
    ("[503]", "免費的伺服器太忙：等一分鐘再問一次。"),
    ("timed out", "等太久沒有回應：再問一次，或把問題問得簡單一點。"),
]
BASIC_FIELDS = ("code", "name", "date", "close", "currency")


def _width(text: str) -> int:
    """在終端機裡佔幾格：中文字佔 2 格，英文數字佔 1 格。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _text(content) -> str:
    """訊息內容可能是字串，也可能是好幾段內容的 list。"""
    if isinstance(content, list):
        return " ".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return str(content)


def print_tool_result(text: str) -> None:
    """把 screen_stock 回傳的 JSON 印成表格：每檔一行，最後是 note。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        print(f"   {text[:300]}")
        return
    if "error" in data:
        print(f"   ✗ 工具回傳錯誤：{data['error']}")
        return
    rows = data.get("results", [])
    print(f"   資料日期 {data.get('as_of')}，列出 {len(rows)} 檔：")
    code_width = max((_width(str(row.get("code", ""))) for row in rows), default=0)
    name_width = max((_width(str(row.get("name", ""))) for row in rows), default=0)
    for row in rows:
        own_date = "" if row.get("date") == data.get("as_of") else f"（{row.get('date')}）"
        values = "  ".join(f"{key}={value}" for key, value in row.items() if key not in BASIC_FIELDS)
        print(f"   {_pad(str(row.get('code', '')), code_width)}  {_pad(str(row.get('name', '')), name_width)}  "
              f"收盤 {row.get('close')} {row.get('currency', '')}{own_date}   {values}")
    print(f"   說明：{data.get('note', '')}")


def print_turn(messages: list, seen: int = 0) -> int:
    """印出 messages[seen:] 裡的工具呼叫、工具結果和最後的回答。回傳 len(messages)。"""
    for message in messages[seen:]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"\n→ 呼叫工具 {call['name']}({json.dumps(call.get('args', {}), ensure_ascii=False)})")
        if message.type == "tool":
            print_tool_result(_text(message.content))
    print(f"\n小幫手：{_text(messages[-1].content).strip()}")
    return len(messages)


def print_error(error: BaseException) -> None:
    """印出錯誤的重點和提示。"""
    message = f"{type(error).__name__}: {error}"
    print(f"✗ {message.strip().splitlines()[0]}")
    if not os.getenv("NVIDIA_API_KEY"):
        print("  提示：找不到 NVIDIA_API_KEY。請在 stock_advisor 資料夾放一個 .env（可以複製 W14 作業的 .env）。")
        return
    for needle, hint in HINTS:
        if needle in message:
            print(f"  提示：{hint}")
            break
