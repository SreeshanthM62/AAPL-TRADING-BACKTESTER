"""Performance, risk, and trade metrics for a backtest result."""

import pandas as pd
import numpy as np

TRADING_DAYS = 252


def total_return(pv: pd.Series) -> float:
    return pv.iloc[-1] / pv.iloc[0] - 1


def annualized_return(pv: pd.Series) -> float:
    years = len(pv) / TRADING_DAYS
    total = pv.iloc[-1] / pv.iloc[0]
    if years <= 0 or total <= 0:
        return np.nan
    return total ** (1 / years) - 1


def annualized_volatility(net_returns: pd.Series) -> float:
    return net_returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(net_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = net_returns - (risk_free_rate / TRADING_DAYS)
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS)


def max_drawdown(pv: pd.Series) -> float:
    return (pv / pv.cummax() - 1).min()


def drawdown_series(pv: pd.Series) -> pd.Series:
    return pv / pv.cummax() - 1


def trade_statistics(position: pd.Series, gross_return: pd.Series) -> dict:
    """Count completed entry->exit trades and classify win/loss."""
    changes = position.diff().fillna(position.iloc[0] if len(position) else 0)
    entries = list(changes[changes == 1].index)
    exits = list(changes[changes == -1].index)

    num_trades = wins = losses = 0
    exit_pointer = 0
    for entry_date in entries:
        while exit_pointer < len(exits) and exits[exit_pointer] <= entry_date:
            exit_pointer += 1
        if exit_pointer >= len(exits):
            break
        exit_date = exits[exit_pointer]
        trade_return = (1 + gross_return.loc[entry_date:exit_date]).prod() - 1
        num_trades += 1
        wins += trade_return > 0
        losses += trade_return <= 0
        exit_pointer += 1

    win_rate = wins / num_trades if num_trades else np.nan
    return {"num_trades": num_trades, "winning_trades": wins, "losing_trades": losses, "win_rate": win_rate}


def compute_all_metrics(bt: pd.DataFrame, name: str) -> dict:
    pv, net_ret = bt["portfolio_value"], bt["net_return"]
    trades = trade_statistics(bt["position"], bt["gross_return"])
    return {
        "Strategy": name,
        "Total Return": total_return(pv),
        "Annualized Return": annualized_return(pv),
        "Annualized Volatility": annualized_volatility(net_ret),
        "Sharpe Ratio": sharpe_ratio(net_ret),
        "Max Drawdown": max_drawdown(pv),
        "Num Trades": trades["num_trades"],
        "Winning Trades": trades["winning_trades"],
        "Losing Trades": trades["losing_trades"],
        "Win Rate": trades["win_rate"],
    }
