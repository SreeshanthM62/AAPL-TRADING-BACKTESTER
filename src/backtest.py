import pandas as pd


def calculate_daily_returns(
    close_prices: pd.Series
) -> pd.Series:

    return close_prices.pct_change()


def apply_transaction_costs(
    position: pd.Series,
    cost_per_trade: float = 0.0005
) -> pd.Series:

    trade_occurred = (
        position
        .diff()
        .abs()
        .fillna(position.abs())
    )

    return trade_occurred * cost_per_trade


def run_backtest(
    close_prices: pd.Series,
    position: pd.Series,
    cost_per_trade: float = 0.0005
) -> pd.DataFrame:

    asset_return = calculate_daily_returns(
        close_prices
    )

    costs = apply_transaction_costs(
        position,
        cost_per_trade
    )

    gross_return = position * asset_return

    net_return = (
        gross_return - costs
    ).fillna(0)

    portfolio_value = (
        1 + net_return
    ).cumprod()

    return pd.DataFrame({
        "asset_return": asset_return,
        "position": position,
        "gross_return": gross_return,
        "cost": costs,
        "net_return": net_return,
        "portfolio_value": portfolio_value
    })