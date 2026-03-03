"""
Data loading utilities for CRSP, factor returns, and characteristics.

This module provides functions to load and prepare financial data for analysis.
Due to the unavailability of actual data sources, this implementation includes
synthetic data generation for demonstration purposes.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from datetime import datetime


def load_crsp_data(
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load CRSP monthly stock file with returns, market cap, and delisting returns.
    
    Parameters:
    -----------
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data for demonstration
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: date, permno, ret, mkt_cap, price, shares
    """
    if use_synthetic:
        return _generate_synthetic_crsp(start_date, end_date)
    
    # Real data loading would use Massive API
    # This is a placeholder for actual implementation
    raise NotImplementedError("Real CRSP data loading requires Massive API access")


def _generate_synthetic_crsp(
    start_date: str,
    end_date: str,
    n_stocks: int = 500
) -> pd.DataFrame:
    """Generate synthetic CRSP-like data for testing."""
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    data = []
    for permno in range(1, n_stocks + 1):
        for date in dates:
            # Synthetic return with some persistence
            ret = np.random.normal(0.01, 0.05)
            mkt_cap = np.exp(np.random.normal(18, 2))  # Log-normal market cap
            price = np.exp(np.random.normal(3, 1))
            shares = mkt_cap / price
            
            data.append({
                'date': date,
                'permno': permno,
                'ret': ret,
                'mkt_cap': mkt_cap,
                'price': price,
                'shares': shares
            })
    
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_factor_returns(
    factors: Optional[List[str]] = None,
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load factor returns from various sources.
    
    Parameters:
    -----------
    factors : List[str], optional
        List of factor names to load. If None, loads all standard factors.
        Options: 'MKT', 'SMB', 'HML', 'RMW', 'CMA', 'UMD', 'ROE', 'IA', 'BAB'
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data for demonstration
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with date index and factor returns as columns
    """
    if factors is None:
        factors = ['MKT', 'SMB', 'HML', 'RMW', 'CMA', 'UMD', 'ROE', 'IA', 'BAB']
    
    if use_synthetic:
        return _generate_synthetic_factors(factors, start_date, end_date)
    
    # Real data would come from French library, AQR, HXZ websites
    raise NotImplementedError("Real factor data loading requires external data sources")


def _generate_synthetic_factors(
    factors: List[str],
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """Generate synthetic factor returns for testing."""
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    # Typical annualized means and volatilities for each factor
    factor_params = {
        'MKT': (0.08, 0.16),
        'SMB': (0.03, 0.12),
        'HML': (0.04, 0.14),
        'RMW': (0.03, 0.10),
        'CMA': (0.03, 0.09),
        'UMD': (0.06, 0.18),
        'ROE': (0.04, 0.11),
        'IA': (0.04, 0.10),
        'BAB': (0.05, 0.12),
    }
    
    data = {}
    for factor in factors:
        if factor in factor_params:
            mean_annual, vol_annual = factor_params[factor]
            mean_monthly = mean_annual / 12
            vol_monthly = vol_annual / np.sqrt(12)
            
            # Generate with some autocorrelation
            returns = np.random.normal(mean_monthly, vol_monthly, len(dates))
            data[factor] = returns
        else:
            data[factor] = np.random.normal(0.002, 0.04, len(dates))
    
    df = pd.DataFrame(data, index=dates)
    df.index.name = 'date'
    return df


def load_characteristics(
    n_characteristics: int = 211,
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load Chen-Zimmermann 211 characteristics dataset.
    
    Parameters:
    -----------
    n_characteristics : int
        Number of characteristics to load (default 211)
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data for demonstration
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: date, permno, char_1, char_2, ..., char_n
    """
    if use_synthetic:
        return _generate_synthetic_characteristics(n_characteristics, start_date, end_date)
    
    # Real data from Chen-Zimmermann open-source dataset
    raise NotImplementedError("Real characteristics data requires Chen-Zimmermann dataset")


def _generate_synthetic_characteristics(
    n_chars: int,
    start_date: str,
    end_date: str,
    n_stocks: int = 500
) -> pd.DataFrame:
    """Generate synthetic characteristics for testing."""
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    data = []
    for permno in range(1, n_stocks + 1):
        for date in dates:
            row = {'date': date, 'permno': permno}
            
            for i in range(n_chars):
                # Mix of different distributions for characteristics
                if i % 3 == 0:
                    # Ratio characteristic (e.g., B/M)
                    row[f'char_{i+1}'] = np.exp(np.random.normal(0, 1))
                elif i % 3 == 1:
                    # Profitability characteristic
                    row[f'char_{i+1}'] = np.random.normal(0.05, 0.10)
                else:
                    # Momentum-like characteristic
                    row[f'char_{i+1}'] = np.random.normal(0.10, 0.30)
            
            data.append(row)
    
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_macro_predictors(
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load Welch-Goyal macro predictors (16 variables).
    
    Parameters:
    -----------
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with date index and 16 macro predictor columns
    """
    if use_synthetic:
        return _generate_synthetic_macro(start_date, end_date)
    
    # Real data from Amit Goyal's website
    raise NotImplementedError("Real macro data requires Welch-Goyal dataset")


def _generate_synthetic_macro(start_date: str, end_date: str) -> pd.DataFrame:
    """Generate synthetic Welch-Goyal predictors."""
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    predictors = [
        'dp', 'dy', 'bm', 'ep', 'tbl', 'dfy', 'ltr', 'ntis',
        'svar', 'eqret', 'lty', 'infl', 'dfr', 'tms', 'dpr', 'cbr'
    ]
    
    data = {}
    for pred in predictors:
        # Generate persistent time series
        ar_coef = 0.95
        innovations = np.random.normal(0, 0.01, len(dates))
        values = np.zeros(len(dates))
        values[0] = np.random.normal(0, 0.02)
        
        for i in range(1, len(dates)):
            values[i] = ar_coef * values[i-1] + innovations[i]
        
        data[pred] = values
    
    df = pd.DataFrame(data, index=dates)
    df.index.name = 'date'
    return df


def load_sentiment_series(
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load Baker-Wurgler sentiment series (5 variables).
    
    Parameters:
    -----------
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with date index and 5 sentiment series columns
    """
    if use_synthetic:
        return _generate_synthetic_sentiment(start_date, end_date)
    
    # Real data from Baker-Wurgler
    raise NotImplementedError("Real sentiment data requires Baker-Wurgler dataset")


def _generate_synthetic_sentiment(start_date: str, end_date: str) -> pd.DataFrame:
    """Generate synthetic Baker-Wurgler sentiment."""
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    
    sentiment_vars = ['div_premium', 'ipo_first_day', 'n_ipos', 'cefd', 'turnover']
    
    data = {}
    for var in sentiment_vars:
        # Generate persistent sentiment
        ar_coef = 0.90
        innovations = np.random.normal(0, 0.02, len(dates))
        values = np.zeros(len(dates))
        values[0] = np.random.normal(0, 0.05)
        
        for i in range(1, len(dates)):
            values[i] = ar_coef * values[i-1] + innovations[i]
        
        data[var] = values
    
    df = pd.DataFrame(data, index=dates)
    df.index.name = 'date'
    return df


def load_risk_free_rate(
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True
) -> pd.Series:
    """
    Load risk-free rate (monthly T-bill rate).
    
    Parameters:
    -----------
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str
        End date in YYYY-MM-DD format
    use_synthetic : bool
        If True, generate synthetic data
    
    Returns:
    --------
    pd.Series
        Series with date index and risk-free rates
    """
    if use_synthetic:
        dates = pd.date_range(start=start_date, end=end_date, freq='ME')
        # Simulate risk-free rate with time-varying level
        rf = 0.04 / 12 + np.random.normal(0, 0.01 / 12, len(dates))
        rf = np.maximum(rf, 0)  # Non-negative
        return pd.Series(rf, index=dates, name='rf')
    
    # Real data from French library
    raise NotImplementedError("Real risk-free rate requires external data")
