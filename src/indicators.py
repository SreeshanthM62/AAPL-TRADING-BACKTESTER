"""Technical indicators: SMA, EMA, RSI, Bollinger Bands, rolling volatility."""

import pandas as pd
import numpy as np


def simple_moving_average(prices: pd.Series, window: int) -> pd.Series:
    return prices.rolling(window, min_periods=window).mean()


def exponential_moving_average(prices: pd.Series, span: int) -> pd.Series:
    return prices.ewm(span=span, adjust=False).mean()


def relative_strength_index(prices: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI: 100 - 100/(1+RS), RS = avg gain / avg loss."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.where(avg_loss != 0, 100)


def bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0):
    """Returns (mid, upper, lower) bands."""
    mid = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    return mid, mid + num_std * std, mid - num_std * std


def rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    """Annualized rolling volatility from daily returns."""
    return returns.rolling(window).std() * np.sqrt(252)
