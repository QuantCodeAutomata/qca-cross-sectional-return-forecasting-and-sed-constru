"""
Metrics and statistical tests for cross-sectional forecasting evaluation.

Implements SED, R-squared, Sharpe ratios, and Newey-West t-statistics.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS


def compute_sed(
    realized: pd.Series,
    forecast: pd.Series,
    weights: Optional[pd.Series] = None,
    demean: bool = True
) -> float:
    """
    Compute Squared Error Difference (SED) metric.
    
    SED measures the improvement in cross-sectional mean squared forecast error
    relative to a zero-forecast benchmark.
    
    SED = (1/N) * sum_i [(dr_i)^2 - (dr_i - dr_hat_i)^2]
    
    where dr denotes demeaned values (if demean=True).
    
    Parameters:
    -----------
    realized : pd.Series
        Realized returns
    forecast : pd.Series
        Forecasted returns
    weights : pd.Series, optional
        Weights for cross-sectional averaging (default: equal-weighted)
    demean : bool
        If True, demean both realized and forecast before computing SED
        Set to False for BAB factor (to preserve market exposure)
    
    Returns:
    --------
    float
        SED value (positive means forecast improves over zero-forecast)
    """
    # Align realized and forecast
    common_idx = realized.index.intersection(forecast.index)
    r = realized.loc[common_idx]
    r_hat = forecast.loc[common_idx]
    
    if len(r) == 0:
        return np.nan
    
    # Set weights
    if weights is None:
        w = pd.Series(1.0 / len(r), index=common_idx)
    else:
        w = weights.loc[common_idx]
        w = w / w.sum()  # Normalize
    
    # Demean if requested
    if demean:
        r_mean = (r * w).sum()
        r_hat_mean = (r_hat * w).sum()
        dr = r - r_mean
        dr_hat = r_hat - r_hat_mean
    else:
        dr = r
        dr_hat = r_hat
    
    # Compute SED
    # SED = mean[(dr)^2] - mean[(dr - dr_hat)^2]
    #     = mean[(dr)^2] - mean[(dr)^2 - 2*dr*dr_hat + (dr_hat)^2]
    #     = 2*mean[dr*dr_hat] - mean[(dr_hat)^2]
    
    term1 = (w * dr**2).sum()
    term2 = (w * (dr - dr_hat)**2).sum()
    
    sed = term1 - term2
    
    return sed


def compute_oos_r2(
    realized: pd.Series,
    forecast: pd.Series,
    weights: Optional[pd.Series] = None
) -> float:
    """
    Compute out-of-sample R-squared.
    
    R2_OOS = 1 - sum[w_i * (dr_i - dr_hat_i)^2] / sum[w_i * (dr_i)^2]
    
    where dr denotes demeaned values.
    
    Parameters:
    -----------
    realized : pd.Series
        Realized returns
    forecast : pd.Series
        Forecasted returns
    weights : pd.Series, optional
        Weights for cross-sectional averaging
    
    Returns:
    --------
    float
        Out-of-sample R-squared (can be negative)
    """
    # Align
    common_idx = realized.index.intersection(forecast.index)
    r = realized.loc[common_idx]
    r_hat = forecast.loc[common_idx]
    
    if len(r) == 0:
        return np.nan
    
    # Set weights
    if weights is None:
        w = pd.Series(1.0, index=common_idx)
    else:
        w = weights.loc[common_idx]
    
    # Demean
    r_mean = (r * w).sum() / w.sum()
    r_hat_mean = (r_hat * w).sum() / w.sum()
    dr = r - r_mean
    dr_hat = r_hat - r_hat_mean
    
    # Compute R2
    ss_res = (w * (dr - dr_hat)**2).sum()
    ss_tot = (w * dr**2).sum()
    
    if ss_tot == 0:
        return np.nan
    
    r2 = 1 - ss_res / ss_tot
    
    return r2


def compute_sharpe_ratio(
    returns: pd.Series,
    annualize: bool = True,
    periods_per_year: int = 12
) -> float:
    """
    Compute Sharpe ratio.
    
    SR = mean(returns) / std(returns)
    
    If annualize=True, multiplies by sqrt(periods_per_year).
    
    Parameters:
    -----------
    returns : pd.Series
        Return series
    annualize : bool
        If True, annualize the Sharpe ratio
    periods_per_year : int
        Number of periods per year (12 for monthly data)
    
    Returns:
    --------
    float
        Sharpe ratio
    """
    if len(returns) == 0:
        return np.nan
    
    mean_ret = returns.mean()
    std_ret = returns.std()
    
    if std_ret == 0:
        return np.nan
    
    sr = mean_ret / std_ret
    
    if annualize:
        sr = sr * np.sqrt(periods_per_year)
    
    return sr


def newey_west_tstat(
    series: pd.Series,
    lags: int = 12
) -> float:
    """
    Compute Newey-West t-statistic for testing mean = 0.
    
    Parameters:
    -----------
    series : pd.Series
        Time series (e.g., monthly returns)
    lags : int
        Number of lags for HAC adjustment (default 12 for monthly data)
    
    Returns:
    --------
    float
        t-statistic
    """
    if len(series) == 0:
        return np.nan
    
    # Drop missing values
    y = series.dropna()
    
    if len(y) == 0:
        return np.nan
    
    # Regress on constant
    X = np.ones((len(y), 1))
    model = OLS(y.values, X)
    
    # Fit with HAC standard errors
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    # Extract t-statistic for the constant
    tstat = results.tvalues[0]
    
    return tstat


def newey_west_regression(
    y: pd.Series,
    X: pd.DataFrame,
    lags: int = 12
) -> Tuple[pd.Series, pd.Series, float]:
    """
    Run OLS regression with Newey-West standard errors.
    
    Parameters:
    -----------
    y : pd.Series
        Dependent variable
    X : pd.DataFrame
        Independent variables
    lags : int
        Number of lags for HAC adjustment
    
    Returns:
    --------
    Tuple[pd.Series, pd.Series, float]
        Coefficients, t-statistics, R-squared
    """
    # Add constant if not present
    if 'const' not in X.columns:
        X = sm.add_constant(X)
    
    # Align data
    common_idx = y.index.intersection(X.index)
    y_aligned = y.loc[common_idx]
    X_aligned = X.loc[common_idx]
    
    # Fit model
    model = OLS(y_aligned, X_aligned)
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    return results.params, results.tvalues, results.rsquared


def compute_appraisal_ratio(
    sr_managed: float,
    sr_unmanaged: float
) -> float:
    """
    Compute appraisal ratio for state management.
    
    AR = sqrt(max(SR_managed^2 - SR_unmanaged^2, 0))
    
    Parameters:
    -----------
    sr_managed : float
        Sharpe ratio of managed strategy
    sr_unmanaged : float
        Sharpe ratio of unmanaged strategy
    
    Returns:
    --------
    float
        Appraisal ratio
    """
    ar_squared = max(sr_managed**2 - sr_unmanaged**2, 0)
    return np.sqrt(ar_squared)


def jobson_korkie_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    use_cederburg_correction: bool = True
) -> Tuple[float, float]:
    """
    Test equality of Sharpe ratios using Jobson-Korkie (1981) test.
    
    Tests H0: SR_A = SR_B against H1: SR_A != SR_B (or SR_A > SR_B for one-sided).
    
    Parameters:
    -----------
    returns_a : pd.Series
        Returns of portfolio A
    returns_b : pd.Series
        Returns of portfolio B
    use_cederburg_correction : bool
        If True, apply Cederburg et al. (2020) finite-sample correction
    
    Returns:
    --------
    Tuple[float, float]
        Test statistic, p-value (one-sided: SR_A > SR_B)
    """
    # Align returns
    common_idx = returns_a.index.intersection(returns_b.index)
    ra = returns_a.loc[common_idx]
    rb = returns_b.loc[common_idx]
    
    n = len(ra)
    
    if n == 0:
        return np.nan, np.nan
    
    # Compute statistics
    mu_a = ra.mean()
    mu_b = rb.mean()
    sigma_a = ra.std()
    sigma_b = rb.std()
    rho_ab = ra.corr(rb)
    
    # Sharpe ratios
    sr_a = mu_a / sigma_a
    sr_b = mu_b / sigma_b
    
    # Jobson-Korkie test statistic
    # Var(SR_A - SR_B) approximation
    var_diff = (1/n) * (
        2 - 2*rho_ab + 
        0.5 * sr_a**2 + 
        0.5 * sr_b**2 - 
        2 * sr_a * sr_b * rho_ab
    )
    
    if var_diff <= 0:
        return np.nan, np.nan
    
    # Test statistic
    z = (sr_a - sr_b) / np.sqrt(var_diff)
    
    # Apply Cederburg correction (simplified version)
    if use_cederburg_correction and n > 10:
        # Adjust for finite-sample bias in SR estimation
        correction_factor = 1 - (3 / (4 * n))
        z = z * correction_factor
    
    # One-sided p-value (H1: SR_A > SR_B)
    p_value = 1 - stats.norm.cdf(z)
    
    return z, p_value


def compute_maximum_drawdown(
    returns: pd.Series
) -> float:
    """
    Compute maximum drawdown from return series.
    
    Parameters:
    -----------
    returns : pd.Series
        Return series
    
    Returns:
    --------
    float
        Maximum drawdown (as positive value)
    """
    # Compute cumulative returns
    cum_returns = (1 + returns).cumprod()
    
    # Compute running maximum
    running_max = cum_returns.expanding().max()
    
    # Compute drawdown
    drawdown = (cum_returns - running_max) / running_max
    
    # Maximum drawdown (as positive value)
    max_dd = -drawdown.min()
    
    return max_dd


def compute_calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 12
) -> float:
    """
    Compute Calmar ratio = annualized return / maximum drawdown.
    
    Parameters:
    -----------
    returns : pd.Series
        Return series
    periods_per_year : int
        Number of periods per year
    
    Returns:
    --------
    float
        Calmar ratio
    """
    annualized_return = returns.mean() * periods_per_year
    max_dd = compute_maximum_drawdown(returns)
    
    if max_dd == 0:
        return np.nan
    
    return annualized_return / max_dd
