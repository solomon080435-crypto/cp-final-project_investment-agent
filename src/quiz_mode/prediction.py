"""讀取測驗答案最後的「預測」段落（給程式對答案用），格式不對就回傳錯誤說明，讓 Agent 重寫。

規定的格式（寫在 cli.QUIZ_RULES 裡）：

    ## 預測（測驗模式）
    股票：2330
    方向：偏多
    信心：中
    依據：……

對答案、算命中率都由程式做，不交給 LLM。
"""

import re

DIRECTIONS = ("偏多", "偏空", "無法判斷")
CONFIDENCES = ("低", "中", "高")
HEADER = "## 預測（測驗模式）"

_FIELD = re.compile(r"^\s*[-*]?\s*\**\s*(股票|方向|信心|依據)\s*\**\s*[:：]\s*(.*?)\s*$", re.MULTILINE)


class PredictionFormatError(ValueError):
    """預測段落缺欄位或值不在規定的選項裡；訊息可以直接拿給 Agent 看。"""


def parse_prediction(answer: str) -> dict:
    """回傳 {"stock", "direction", "confidence", "reason"}；格式不對時丟 PredictionFormatError。"""
    position = answer.rfind("預測（測驗模式）")
    if position < 0:  # 標題寫成「## 預測」也接受
        headings = list(re.finditer(r"^#+\s*預測", answer, re.MULTILINE))
        position = headings[-1].start() if headings else -1
    if position < 0:
        raise PredictionFormatError(f"找不到「{HEADER}」段落。")
    fields: dict[str, str] = {}
    for name, value in _FIELD.findall(answer[position:]):
        fields.setdefault(name, value.strip().strip("*").strip())

    problems = []
    direction = fields.get("方向", "")
    picked = [d for d in DIRECTIONS if d in direction]
    if len(picked) != 1:
        problems.append(f"「方向：」只能填一個：{'／'.join(DIRECTIONS)}（現在是「{direction or '空白'}」）")
    confidence = fields.get("信心", "")
    picked_conf = [c for c in CONFIDENCES if c in confidence]
    if len(picked_conf) != 1:
        problems.append(f"「信心：」只能填一個：{'／'.join(CONFIDENCES)}（現在是「{confidence or '空白'}」）")
    if not fields.get("依據"):
        problems.append("「依據：」不能空白，要引用工具結果裡的日期與數字")
    if problems:
        raise PredictionFormatError("；".join(problems))
    return {
        "stock": fields.get("股票", ""),
        "direction": picked[0],
        "confidence": picked_conf[0],
        "reason": fields["依據"],
    }


def fix_request(error: PredictionFormatError) -> str:
    """格式錯誤時傳給 Agent 的訊息。"""
    return (
        f"你的預測段落格式不對：{error}。\n"
        f"請只重寫最後一段，完全照這個格式（每行一個欄位）：\n"
        f"{HEADER}\n股票：這題指定的代號\n方向：偏多／偏空／無法判斷（選一個）\n信心：低／中／高（選一個）\n依據：引用工具結果裡的日期與數字"
    )


def score(direction: str, change_pct: float | None) -> bool | None:
    """方向對不對：偏多且漲、偏空且跌算對；無法判斷、沒有資料或剛好平盤回傳 None（不計分）。"""
    if direction == "無法判斷" or change_pct is None or change_pct == 0:
        return None
    return (direction == "偏多") == (change_pct > 0)
