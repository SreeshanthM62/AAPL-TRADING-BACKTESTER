import pandas as pd

from src.indicators import (
    simple_moving_average,
    relative_strength_index
)


def moving_average_signal(
    prices: pd.Series,
    short_window: int = 20,
    long_window: int = 50
) -> pd.Series:
    """
    Trend-following strategy.

    Hold the asset when the short-term SMA
    is above the long-term SMA.
    """

    short_ma = simple_moving_average(
        prices,
        short_window
    )

    long_ma = simple_moving_average(
        prices,
        long_window
    )

    signal = pd.Series(
        0,
        index=prices.index,
        dtype=int
    )

    signal[short_ma > long_ma] = 1

    return signal


def rsi_signal(
    prices: pd.Series,
    rsi_window: int = 14,
    oversold: float = 30,
    overbought: float = 70
) -> pd.Series:
    """
    Mean-reversion strategy.

    Enter when RSI is below the oversold level
    and exit when RSI reaches the overbought level.
    """

    rsi = relative_strength_index(
        prices,
        rsi_window
    )

    signal = pd.Series(
        0,
        index=prices.index,
        dtype=int
    )

    in_position = False

    for i in range(len(rsi)):

        value = rsi.iloc[i]

        if pd.isna(value):
            continue

        if not in_position and value < oversold:
            in_position = True

        elif in_position and value > overbought:
            in_position = False

        signal.iloc[i] = int(in_position)

    return signal


def buy_and_hold_signal(
    prices: pd.Series
) -> pd.Series:

    return pd.Series(
        1,
        index=prices.index,
        dtype=int
    )


def signal_to_position(
    signal: pd.Series
) -> pd.Series:
    """
    Shift signals by one trading day so that
    today's closing information is not used
    to earn today's return.
    """

    return (
        signal
        .shift(1)
        .fillna(0)
        .astype(int)
    )