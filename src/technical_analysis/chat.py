import asyncio
import json

from dotenv import load_dotenv

load_dotenv()

from technical_analysis.agent import build_agent


RETRY = ("429", "500", "502", "503", "504", "timed out", "timeout", "upstream", "connection")


async def ask(agent, msg, cfg):
    data = {"messages": [{"role": "user", "content": msg}]}
    for i in range(4):
        try:
            return await agent.ainvoke(data, cfg)
        except Exception as e:
            if i == 3 or not any(k in str(e).lower() for k in RETRY):
                raise
            wait = 5 * 2 ** i
            print(f"  （NVIDIA 伺服器暫時出錯，{wait} 秒後自動重試，第 {i + 1} 次）")
            await asyncio.sleep(wait)
            data = None


def text_of(m):
    c = m.content
    if isinstance(c, str):
        return c
    return "".join(x.get("text", "") for x in c if isinstance(x, dict))


async def chat():
    agent = await build_agent()
    cfg = {"configurable": {"thread_id": "main"}}
    seen = 0
    print("StockAgent 已啟動，輸入 exit 離開。")
    while True:
        try:
            q = (await asyncio.to_thread(input, "你：")).strip()
        except EOFError:
            break
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        try:
            r = await ask(agent, q, cfg)
        except Exception as e:
            print(f"✗ 錯誤：{e}")
            continue
        msgs = r["messages"]
        if not text_of(msgs[-1]).strip():
            try:
                r = await ask(agent, "你剛剛沒有產生回答。請用繁體中文回答我上一個問題，需要資料就呼叫工具。", cfg)
                msgs = r["messages"]
            except Exception as e:
                print(f"✗ 錯誤：{e}")
                continue
        for m in msgs[seen:]:
            for c in getattr(m, "tool_calls", None) or []:
                print(f"  → 呼叫 {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
        seen = len(msgs)
        ans = text_of(msgs[-1]).strip()
        print("StockAgent：" + (ans or "（模型還是沒有產生回答，請換個說法再問一次）"))


def main():
    asyncio.run(chat())


if __name__ == "__main__":
    main()
