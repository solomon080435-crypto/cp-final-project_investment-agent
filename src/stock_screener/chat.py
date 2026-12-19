"""用中文跟股票小幫手聊天，看它怎麼把問題變成選股條件。執行：uv run stock-screener

需要 .env 裡的 NVIDIA_API_KEY。每一輪會印出：工具收到的參數、工具回傳的結果、小幫手的回答。
輸入 exit 離開。
"""

from stock_screener.show import print_error, print_turn

CONVERSATION = {"configurable": {"thread_id": "chat"}}
EXAMPLES = "例如「美股最近一個月漲最多的 5 檔」「0051 裡 RSI 低於 30 的」「台積電、鴻海、NVDA 現在站上月線了嗎」"


def main() -> None:
    from stock_screener.agent import build_agent  # 放在這裡：agent.py 有錯時也能印出提示

    try:
        agent = build_agent()
    except Exception as error:  # noqa: BLE001
        print_error(error)
        return
    print(f"股票小幫手準備好了（每一輪大約 5～30 秒）。{EXAMPLES}。輸入 exit 離開。")
    seen = 0  # 已經印過的訊息數（對話會越來越長）
    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit") or question == "離開":
            break
        if not question:
            continue
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": question}]}, CONVERSATION)
        except KeyboardInterrupt:
            break
        except Exception as error:  # noqa: BLE001  這一輪失敗就印提示，可以再問一次
            print_error(error)
            continue
        seen = print_turn(result["messages"], seen)


if __name__ == "__main__":
    main()
