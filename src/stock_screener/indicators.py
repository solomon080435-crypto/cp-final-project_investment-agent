"""技術指標的共用模組（參考版）：所有工具都從這裡拿指標，不要各自重算。

組裡如果已經有 indicators.py，就用你們自己的；選股工具只需要 ma(series, n) 和 rsi(series, n)。
KD、MACD 由負責的組員補上。
"""

import numpy as np
import pandas as pd


def ma(series: pd.Series, n: int) -> pd.Series:
    """n 日簡單移動平均（SMA）。前 n-1 天資料不夠，值是 NaN。"""
    return series.rolling(window=n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """n 日 RSI（Wilder 平滑法，一般看盤軟體用的算法），範圍 0～100。前 n 天資料不夠，值是 NaN。

    第一個值：前 n 天漲幅的平均 ÷ 跌幅的平均；之後每天：新平均 = (前一天平均 × (n-1) + 今天) ÷ n。
    RSI = 100 - 100 / (1 + 平均漲幅 / 平均跌幅)。
    """
    values = close.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    if len(values) > n:
        change = np.diff(values)  # change[k] = 第 k+1 天 − 第 k 天
        gain = np.clip(change, 0, None)
        loss = np.clip(-change, 0, None)
        avg_gain, avg_loss = gain[:n].mean(), loss[:n].mean()
        result[n] = _rsi_value(avg_gain, avg_loss)
        for i in range(n + 1, len(values)):
            avg_gain = (avg_gain * (n - 1) + gain[i - 1]) / n
            avg_loss = (avg_loss * (n - 1) + loss[i - 1]) / n
            result[i] = _rsi_value(avg_gain, avg_loss)
    return pd.Series(result, index=close.index)


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 50.0 if avg_gain == 0 else 100.0  # 完全沒漲跌 → 50；只漲不跌 → 100
    return 100 - 100 / (1 + avg_gain / avg_loss)
