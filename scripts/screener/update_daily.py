"""每天收盤後更新股價：先更新台股（fetch_history.py），再更新美股（fetch_us.py）。

- 台股：只抓「資料最後一天之後」的平日，一天一個請求，每天跑的話幾秒鐘就好。
  證交所通常在收盤後一段時間才更新當天資料，太早跑只會抓到前一個交易日，晚一點再跑一次就好。
- 美股：每檔整段重抓（一檔一個請求），大約 6～8 分鐘。沒有 data/stocks_all.json 時跳過。

用法（在 stock_advisor 資料夾執行，Mac 和 Windows 指令一樣）：
    uv run python scripts/screener/update_daily.py
"""

import sys

import fetch_history
import fetch_us


def main() -> int:
    print("=== 台股 ===")
    tw_status = fetch_history.main()
    print("\n=== 美股 ===")
    us_status = fetch_us.main()
    return tw_status or us_status


if __name__ == "__main__":
    sys.exit(main())
