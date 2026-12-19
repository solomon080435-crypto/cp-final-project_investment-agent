"""連到 NVIDIA 的聊天模型（跟課堂作業 CourseMate 的 llm.py 同一個模型、同一組設定）。

金鑰放在專案資料夾的 .env（格式見 .env.example），可以直接複製 W14 作業資料夾裡的 .env。
.env 不要上傳、不要交出去、不要貼給任何人（包括 AI）。
"""

import os
import warnings

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

# 讀 .env，把裡面的值（NVIDIA_API_KEY、NVIDIA_LLM_MODEL…）放進環境變數。
load_dotenv()

# langchain-nvidia-ai-endpoints 還不認得這些比較新的模型，每次都會警告；模型可以正常使用，所以把警告藏起來。
warnings.filterwarnings("ignore", message=".*not known to support tools.*")
warnings.filterwarnings("ignore", message=".*type is unknown.*")


def get_llm() -> ChatNVIDIA:
    """Agent 用來思考、決定要不要呼叫工具的模型。"""
    return ChatNVIDIA(
        model=os.getenv("NVIDIA_LLM_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        temperature=0.0,
        max_tokens=8192,  # 模型會先「思考」再回答，要留空間給思考的內容
        timeout=300,  # 等回覆最多幾秒（思考比較久，預設的 60 秒不夠）
    )
