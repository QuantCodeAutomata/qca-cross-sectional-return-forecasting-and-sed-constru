"""
Portfolio construction utilities.

Implements decile portfolios, long-short strategies, and value-weighted returns.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple


def construct_decile_portfolios(
    df: pd.DataFrame,
    date_col: str,
    signal_col: str,
    return_col: str,
    weight_col: Optional[str] = None,
    n_portfolios: int = 10
) -> pd.DataFrame:
    """
    Construct decile portfolios based on a signal.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data with dates, signals, and returns
    date_col : str
        Name of date column
    signal_col : str
        Name of signal/characteristic column for sorting
    return_col : str
        Name of return column
    weight_col : str, optional
        Name of weight column for value-weighted portfolios (if None, equal-weighted)
    n_portfolios : int
        Number of portfolios (default 10 for deciles)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with date index and portfolio returns as columns
    """
    result = []
    
    for date, group in df.groupby(date_col):
        # Drop missing signals
        valid = group.dropna(subset=[signal_col, return_col])
        
        if len(valid) < n_portfolios:
            continue
        
        # Assign to portfolios based on signal
        valid['portfolio'] = pd.qcut(
            valid[signal_col], 
            q=n_portfolios, 
            labels=False, 
            duplicates='drop'
        )
        
        # Compute portfolio returns
        port_returns = {}
        for p in range(n_portfolios):
            port_stocks = valid[valid['portfolio'] == p]
            
            if len(port_stocks) == 0:
                port_returns[p] = np.nan
                continue
            
            if weight_col is None:
                # Equal-weighted
                port_ret = port_stocks[return_col].mean()
            else:
                # Value-weighted
                weights = port_stocks[weight_col]
                if weights.sum() == 0:
                    port_ret = np.nan
                else:
                    port_ret = (port_stocks[return_col] * weights).sum() / weights.sum()
            
            port_returns[p] = port_ret
        
        # Add to result
        port_returns['date'] = date
        result.append(port_returns)
    
    # Convert to DataFrame
    result_df = pd.DataFrame(result)
    result_df = result_df.set_index('date')
    
    return result_df


def compute_long_short_returns(
    portfolio_returns: pd.DataFrame,
    long_portfolio: int = 9,
    short_portfolio: int = 0
) -> pd.Series:
    """
    Compute long-short portfolio returns.
    
    Parameters:
    -----------
    portfolio_returns : pd.DataFrame
        DataFrame with portfolio returns (from construct_decile_portfolios)
    long_portfolio : int
        Index of long portfolio (default 9 for top decile)
    short_portfolio : int
        Index of short portfolio (default 0 for bottom decile)
    
    Returns:
    --------
    pd.Series
        Long-short returns
    """
    if long_portfolio not in portfolio_returns.columns or short_portfolio not in portfolio_returns.columns:
        raise ValueError(f"Portfolios {long_portfolio} or {short_portfolio} not found in data")
    
    ls_returns = portfolio_returns[long_portfolio] - portfolio_returns[short_portfolio]
    
    return ls_returns


def compute_factor_returns(
    df: pd.DataFrame,
    date_col: str,
    char_col: str,
    return_col: str,
    weight_col: Optional[str] = None,
    method: str = 'decile'
) -> pd.Series:
    """
    Compute factor returns (long-short) from characteristics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data
    date_col : str
        Name of date column
    char_col : str
        Name of characteristic column
    return_col : str
        Name of return column
    weight_col : str, optional
        Name of weight column
    method : str
        Method for constructing factor ('decile', 'tercile', 'median')
    
    Returns:
    --------
    pd.Series
        Factor returns
    """
    if method == 'decile':
        portfolios = construct_decile_portfolios(
            df, date_col, char_col, return_col, weight_col, n_portfolios=10
        )
        factor_ret = compute_long_short_returns(portfolios, long_portfolio=9, short_portfolio=0)
    
    elif method == 'tercile':
        portfolios = construct_decile_portfolios(
            df, date_col, char_col, return_col, weight_col, n_portfolios=3
        )
        factor_ret = compute_long_short_returns(portfolios, long_portfolio=2, short_portfolio=0)
    
    elif method == 'median':
        factor_ret = []
        
        for date, group in df.groupby(date_col):
            valid = group.dropna(subset=[char_col, return_col])
            
            if len(valid) < 10:
                continue
            
            # Split at median
            median_val = valid[char_col].median()
            high = valid[valid[char_col] >= median_val]
            low = valid[valid[char_col] < median_val]
            
            if weight_col is None:
                ret_high = high[return_col].mean()
                ret_low = low[return_col].mean()
            else:
                ret_high = (high[return_col] * high[weight_col]).sum() / high[weight_col].sum()
                ret_low = (low[return_col] * low[weight_col]).sum() / low[weight_col].sum()
            
            factor_ret.append({'date': date, 'factor_ret': ret_high - ret_low})
        
        factor_ret = pd.DataFrame(factor_ret).set_index('date')['factor_ret']
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return factor_ret


def compute_value_weighted_return(
    returns: pd.Series,
    weights: pd.Series
) -> float:
    """
    Compute value-weighted return.
    
    Parameters:
    -----------
    returns : pd.Series
        Returns
    weights : pd.Series
        Weights (e.g., market capitalization)
    
    Returns:
    --------
    float
        Value-weighted return
    """
    # Align
    common_idx = returns.index.intersection(weights.index)
    r = returns.loc[common_idx]
    w = weights.loc[common_idx]
    
    if w.sum() == 0:
        return np.nan
    
    vw_return = (r * w).sum() / w.sum()
    
    return vw_return


def rebalance_portfolio(
    current_weights: pd.Series,
    target_weights: pd.Series,
    returns: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """
    Rebalance portfolio from current to target weights.
    
    Parameters:
    -----------
    current_weights : pd.Series
        Current portfolio weights before rebalancing
    target_weights : pd.Series
        Target portfolio weights after rebalancing
    returns : pd.Series
        Returns in the period (for drift calculation)
    
    Returns:
    --------
    Tuple[pd.Series, pd.Series]
        Pre-rebalance weights (after drift), trades required
    """
    # Align indices
    all_assets = current_weights.index.union(target_weights.index).union(returns.index)
    
    current = current_weights.reindex(all_assets, fill_value=0)
    target = target_weights.reindex(all_assets, fill_value=0)
    ret = returns.reindex(all_assets, fill_value=0)
    
    # Compute portfolio value after returns
    portfolio_value = (current * (1 + ret)).sum()
    
    if portfolio_value == 0:
        pre_rebalance = pd.Series(0, index=all_assets)
    else:
        # Pre-rebalance weights (after drift)
        pre_rebalance = current * (1 + ret) / portfolio_value
    
    # Compute trades
    trades = target - pre_rebalance
    
    return pre_rebalance, trades


def compute_turnover(
    trades: pd.Series
) -> float:
    """
    Compute portfolio turnover (sum of absolute trades).
    
    Parameters:
    -----------
    trades : pd.Series
        Trades (change in weights)
    
    Returns:
    --------
    float
        Turnover
    """
    return trades.abs().sum()
