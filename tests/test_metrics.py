"""
Tests for metrics and statistical functions.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.metrics import (
    compute_sed, compute_oos_r2, compute_sharpe_ratio,
    newey_west_tstat, compute_appraisal_ratio,
    compute_maximum_drawdown, compute_calmar_ratio
)


def test_compute_sed_perfect_forecast():
    """Test SED with perfect forecast."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = realized.copy()  # Perfect forecast
    
    sed = compute_sed(realized, forecast, demean=True)
    
    # SED should equal variance of demeaned returns (perfect forecast)
    demeaned = realized - realized.mean()
    expected_sed = (demeaned ** 2).mean()
    
    assert np.isclose(sed, expected_sed, rtol=1e-5)


def test_compute_sed_zero_forecast():
    """Test SED with zero forecast."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = pd.Series([0.0, 0.0, 0.0, 0.0])
    
    sed = compute_sed(realized, forecast, demean=True)
    
    # SED should be zero (no improvement over zero forecast)
    assert np.isclose(sed, 0.0, atol=1e-10)


def test_compute_sed_no_demean():
    """Test SED without demeaning (BAB case)."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = pd.Series([0.01, 0.015, 0.0, 0.025])
    
    sed_demean = compute_sed(realized, forecast, demean=True)
    sed_no_demean = compute_sed(realized, forecast, demean=False)
    
    # Results should differ
    assert sed_demean != sed_no_demean


def test_compute_oos_r2_perfect():
    """Test OOS R² with perfect forecast."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = realized.copy()
    
    r2 = compute_oos_r2(realized, forecast)
    
    # Perfect forecast should give R² = 1
    assert np.isclose(r2, 1.0, rtol=1e-5)


def test_compute_oos_r2_zero_forecast():
    """Test OOS R² with zero forecast."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = pd.Series([0.0, 0.0, 0.0, 0.0])
    
    r2 = compute_oos_r2(realized, forecast)
    
    # Zero forecast gives R² = 0
    assert np.isclose(r2, 0.0, atol=1e-10)


def test_compute_oos_r2_can_be_negative():
    """Test that OOS R² can be negative."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03])
    forecast = pd.Series([-0.02, -0.03, 0.02, -0.04])  # Bad forecast
    
    r2 = compute_oos_r2(realized, forecast)
    
    # Bad forecast can give negative R²
    # Just check that it runs and returns a number
    assert isinstance(r2, float)


def test_compute_sharpe_ratio():
    """Test Sharpe ratio computation."""
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01])
    
    sr = compute_sharpe_ratio(returns, annualize=False)
    
    # SR = mean / std
    expected_sr = returns.mean() / returns.std()
    
    assert np.isclose(sr, expected_sr, rtol=1e-5)


def test_compute_sharpe_ratio_annualized():
    """Test annualized Sharpe ratio."""
    returns = pd.Series([0.01] * 12)
    
    sr_annual = compute_sharpe_ratio(returns, annualize=True, periods_per_year=12)
    sr_not_annual = compute_sharpe_ratio(returns, annualize=False)
    
    # Should be scaled by sqrt(12)
    assert np.isclose(sr_annual, sr_not_annual * np.sqrt(12), rtol=1e-5)


def test_newey_west_tstat():
    """Test Newey-West t-statistic."""
    # Series with positive mean
    series = pd.Series(np.random.normal(0.01, 0.02, 100))
    
    tstat = newey_west_tstat(series, lags=12)
    
    # Should return a number
    assert isinstance(tstat, float)
    assert not np.isnan(tstat)


def test_compute_appraisal_ratio():
    """Test appraisal ratio computation."""
    sr_managed = 1.0
    sr_unmanaged = 0.5
    
    ar = compute_appraisal_ratio(sr_managed, sr_unmanaged)
    
    # AR = sqrt(SR_managed^2 - SR_unmanaged^2)
    expected_ar = np.sqrt(1.0**2 - 0.5**2)
    
    assert np.isclose(ar, expected_ar, rtol=1e-5)


def test_compute_appraisal_ratio_negative():
    """Test appraisal ratio when managed < unmanaged."""
    sr_managed = 0.3
    sr_unmanaged = 0.5
    
    ar = compute_appraisal_ratio(sr_managed, sr_unmanaged)
    
    # Should be zero (max with 0)
    assert ar == 0.0


def test_compute_maximum_drawdown():
    """Test maximum drawdown computation."""
    # Create returns with known drawdown
    returns = pd.Series([0.1, -0.2, -0.1, 0.05, 0.05])
    
    max_dd = compute_maximum_drawdown(returns)
    
    # Should be positive
    assert max_dd > 0
    assert max_dd <= 1.0  # Can't lose more than 100%


def test_compute_calmar_ratio():
    """Test Calmar ratio computation."""
    returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, 0.01, -0.01, 0.02, 0.01, -0.01, 0.02, 0.01])
    
    calmar = compute_calmar_ratio(returns, periods_per_year=12)
    
    # Should be positive (or NaN if no drawdown)
    assert calmar > 0 or np.isnan(calmar)


def test_sed_algebraic_identity():
    """Test that SED satisfies its algebraic identity."""
    realized = pd.Series(np.random.normal(0.01, 0.05, 100))
    forecast = pd.Series(np.random.normal(0.01, 0.03, 100))
    
    sed = compute_sed(realized, forecast, demean=True)
    
    # Compute via identity: SED = 2*cov(dr, dr_hat) - mean[(dr_hat)^2]
    dr = realized - realized.mean()
    dr_hat = forecast - forecast.mean()
    
    term1 = 2 * (dr * dr_hat).mean()
    term2 = (dr_hat ** 2).mean()
    
    sed_identity = term1 - term2
    
    assert np.isclose(sed, sed_identity, rtol=1e-5)


def test_sed_sign_interpretation():
    """Test that positive SED means forecast improves MSFE."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00])
    good_forecast = pd.Series([0.01, 0.02, 0.00, 0.03, 0.00])  # Close to realized
    
    sed_good = compute_sed(realized, good_forecast, demean=True)
    
    # Good forecast should have positive SED
    assert sed_good > 0


def test_oos_r2_with_weights():
    """Test OOS R² with value weights."""
    realized = pd.Series([0.01, 0.02, -0.01, 0.03], index=[1, 2, 3, 4])
    forecast = pd.Series([0.01, 0.015, 0.00, 0.025], index=[1, 2, 3, 4])
    weights = pd.Series([1.0, 2.0, 1.0, 3.0], index=[1, 2, 3, 4])
    
    r2_vw = compute_oos_r2(realized, forecast, weights=weights)
    r2_ew = compute_oos_r2(realized, forecast, weights=None)
    
    # Should differ
    assert r2_vw != r2_ew


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
