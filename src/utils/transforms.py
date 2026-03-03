"""
Transformation utilities for characteristics and forecasts.

Implements rank transformation and expanding-window averaging as specified in the methodology.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple


def rank_transform(
    series: pd.Series,
    method: str = 'average'
) -> pd.Series:
    """
    Transform a series to ranks in the interval [-0.5, 0.5].
    
    Per methodology: For N non-missing observations, compute ranks (1 to N),
    divide by N, then subtract 0.5 to map to [-0.5, 0.5].
    
    Parameters:
    -----------
    series : pd.Series
        Input characteristic values
    method : str
        Method for handling ties ('average', 'min', 'max', 'first')
    
    Returns:
    --------
    pd.Series
        Rank-transformed series in [-0.5, 0.5]
    """
    # Handle missing values
    non_missing = series.dropna()
    
    if len(non_missing) == 0:
        return pd.Series(index=series.index, dtype=float)
    
    # Compute ranks (1 to N)
    ranks = non_missing.rank(method=method)
    
    # Number of non-missing observations
    N = len(non_missing)
    
    # Transform to [-0.5, 0.5]
    transformed = ranks / N - 0.5
    
    # Return with original index
    result = pd.Series(index=series.index, dtype=float)
    result.loc[transformed.index] = transformed
    
    return result


def rank_transform_panel(
    df: pd.DataFrame,
    date_col: str,
    char_cols: list,
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Apply rank transformation to characteristics cross-sectionally each month.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data with date and characteristic columns
    date_col : str
        Name of date column
    char_cols : list
        List of characteristic column names to transform
    group_col : str, optional
        Additional grouping column (e.g., for industry-neutral ranks)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with rank-transformed characteristics
    """
    result = df.copy()
    
    if group_col is not None:
        # Group by date and additional grouping variable
        for char in char_cols:
            result[f'{char}_rank'] = df.groupby([date_col, group_col])[char].transform(rank_transform)
    else:
        # Group by date only
        for char in char_cols:
            result[f'{char}_rank'] = df.groupby(date_col)[char].transform(rank_transform)
    
    return result


def compute_expanding_window_avg(
    series: pd.Series,
    min_periods: int = 1
) -> pd.Series:
    """
    Compute expanding-window average (strictly backward-looking).
    
    At each time t, computes the average of all observations from start through t.
    This implements the Fama-MacBeth style expanding-window coefficient averaging.
    
    Parameters:
    -----------
    series : pd.Series
        Input time series (e.g., monthly regression coefficients)
    min_periods : int
        Minimum number of observations required for a valid average
    
    Returns:
    --------
    pd.Series
        Expanding-window average
    """
    return series.expanding(min_periods=min_periods).mean()


def compute_expanding_window_std(
    series: pd.Series,
    min_periods: int = 2
) -> pd.Series:
    """
    Compute expanding-window standard deviation.
    
    Parameters:
    -----------
    series : pd.Series
        Input time series
    min_periods : int
        Minimum number of observations required
    
    Returns:
    --------
    pd.Series
        Expanding-window standard deviation
    """
    return series.expanding(min_periods=min_periods).std()


def compute_rolling_volatility(
    returns: pd.Series,
    window: int = 60,
    annualize: bool = True
) -> pd.Series:
    """
    Compute rolling volatility from returns.
    
    Parameters:
    -----------
    returns : pd.Series
        Return series (e.g., monthly returns)
    window : int
        Rolling window size in periods
    annualize : bool
        If True, annualize monthly volatility by multiplying by sqrt(12)
    
    Returns:
    --------
    pd.Series
        Rolling volatility
    """
    vol = returns.rolling(window=window, min_periods=min(24, window)).std()
    
    if annualize:
        vol = vol * np.sqrt(12)
    
    return vol


def demean_cross_sectional(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    weight_col: Optional[str] = None
) -> pd.Series:
    """
    Demean values cross-sectionally (within each date).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data
    date_col : str
        Name of date column
    value_col : str
        Name of value column to demean
    weight_col : str, optional
        Name of weight column for weighted demeaning
    
    Returns:
    --------
    pd.Series
        Demeaned values
    """
    if weight_col is None:
        # Equal-weighted demeaning
        means = df.groupby(date_col)[value_col].transform('mean')
    else:
        # Value-weighted demeaning
        def weighted_mean(group):
            values = group[value_col]
            weights = group[weight_col]
            return (values * weights).sum() / weights.sum()
        
        means = df.groupby(date_col).apply(weighted_mean)
        means = df[date_col].map(means)
    
    return df[value_col] - means


def standardize_predictors(
    X: pd.DataFrame,
    mean: Optional[pd.Series] = None,
    std: Optional[pd.Series] = None
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Standardize predictors to mean 0, std 1.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Input predictors
    mean : pd.Series, optional
        Pre-computed means (for out-of-sample standardization)
    std : pd.Series, optional
        Pre-computed standard deviations
    
    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series, pd.Series]
        Standardized predictors, means, standard deviations
    """
    if mean is None:
        mean = X.mean()
    if std is None:
        std = X.std()
    
    # Replace zero std with 1 to avoid division by zero
    std = std.replace(0, 1)
    
    X_std = (X - mean) / std
    
    return X_std, mean, std


def winsorize_series(
    series: pd.Series,
    lower: float = 0.01,
    upper: float = 0.99
) -> pd.Series:
    """
    Winsorize a series at specified percentiles.
    
    Parameters:
    -----------
    series : pd.Series
        Input series
    lower : float
        Lower percentile (0 to 1)
    upper : float
        Upper percentile (0 to 1)
    
    Returns:
    --------
    pd.Series
        Winsorized series
    """
    lower_val = series.quantile(lower)
    upper_val = series.quantile(upper)
    
    return series.clip(lower=lower_val, upper=upper_val)


def compute_lagged_averages(
    series: pd.Series,
    horizons: list
) -> pd.DataFrame:
    """
    Compute lagged averages at multiple horizons.
    
    For each horizon h, computes the backward-looking average:
    avg_t^(h) = (1/h) * sum_{l=1}^{h} series_{t-l}
    
    Parameters:
    -----------
    series : pd.Series
        Input time series
    horizons : list
        List of horizon lengths (e.g., [1, 3, 6, 9, 12, 18, 24])
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with lagged averages for each horizon
    """
    result = pd.DataFrame(index=series.index)
    
    for h in horizons:
        # Rolling mean with h-period window, shifted by 1 to exclude current value
        result[f'lag_avg_{h}'] = series.shift(1).rolling(window=h, min_periods=h).mean()
    
    return result
