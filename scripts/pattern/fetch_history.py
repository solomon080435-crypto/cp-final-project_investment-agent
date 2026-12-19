from technical_analysis.data import DataError, load_stocks, update


def main():
    for s in load_stocks():
        code = s["code"]
        print(f"檢查 {code} {s['name']}")
        try:
            r = update(code, refresh=False)
            if r["fetched_months"] == 0:
                print("  已經是完整的，跳過")
            else:
                print(f"  完成，補抓 {r['fetched_months']} 個月")
        except DataError as e:
            print(f"  失敗：{e}")
    print("全部完成")


if __name__ == "__main__":
    main()
