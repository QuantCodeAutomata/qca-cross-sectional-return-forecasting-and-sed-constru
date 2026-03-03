"""
Tests for transformation utilities.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.transforms import (
    rank_transform, compute_expanding_window_avg,
    compute_lagged_averages, demean_cross_sectional,
    winsorize_series
)


def test_rank_transform_basic():
    """Test that rank transform maps to [-0.5, 0.5]."""
    series = pd.Series([1, 2, 3, 4, 5])
    transformed = rank_transform(series)
    
    # Check range
    # With N=5, ranks are 1,2,3,4,5
    # Transformed: (1/5 - 0.5), (2/5 - 0.5), ..., (5/5 - 0.5)
    # = -0.3, -0.1, 0.1, 0.3, 0.5
    assert np.isclose(transformed.min(), -0.3)
    assert np.isclose(transformed.max(), 0.5)
    
    # Check range bounds
    assert transformed.min() >= -0.5
    assert transformed.max() <= 0.5
    
    # Check length
    assert len(transformed) == len(series)


def test_rank_transform_with_missing():
    """Test rank transform with missing values."""
    series = pd.Series([1, np.nan, 3, 4, np.nan])
    transformed = rank_transform(series)
    
    # Check that missing values remain missing
    assert transformed.isna().sum() == 2
    
    # Check that non-missing values are transformed correctly
    non_missing = transformed.dropna()
    assert non_missing.min() >= -0.5
    assert non_missing.max() <= 0.5


def test_rank_transform_ties():
    """Test rank transform with tied values."""
    series = pd.Series([1, 2, 2, 3, 3, 3])
    transformed = rank_transform(series, method='average')
    
    # Should still be in [-0.5, 0.5]
    assert transformed.min() >= -0.5
    assert transformed.max() <= 0.5


def test_expanding_window_avg():
    """Test expanding window average."""
    series = pd.Series([1, 2, 3, 4, 5])
    avg = compute_expanding_window_avg(series, min_periods=1)
    
    # Check that it's truly expanding
    assert avg.iloc[0] == 1.0
    assert avg.iloc[1] == 1.5  # (1+2)/2
    assert avg.iloc[2] == 2.0  # (1+2+3)/3
    assert avg.iloc[-1] == 3.0  # (1+2+3+4+5)/5


def test_lagged_averages():
    """Test lagged average computation."""
    series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    lags = compute_lagged_averages(series, horizons=[1, 3])
    
    # Check columns exist
    assert 'lag_avg_1' in lags.columns
    assert 'lag_avg_3' in lags.columns
    
    # Check values (1-period lag at t=1 should be value at t=0)
    # lag_avg_1 at index 1 should be series[0]
    assert lags['lag_avg_1'].iloc[1] == 1.0
    
    # lag_avg_3 at index 3 should be mean of series[0:3]
    assert lags['lag_avg_3'].iloc[3] == 2.0  # (1+2+3)/3


def test_demean_cross_sectional():
    """Test cross-sectional demeaning."""
    df = pd.DataFrame({
        'date': ['2020-01', '2020-01', '2020-02', '2020-02'],
        'value': [1.0, 3.0, 2.0, 4.0]
    })
    
    demeaned = demean_cross_sectional(df, 'date', 'value')
    
    # Mean should be zero within each date
    df['demeaned'] = demeaned
    means = df.groupby('date')['demeaned'].mean()
    
    assert np.allclose(means, 0, atol=1e-10)


def test_winsorize_series():
    """Test winsorization."""
    series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    winsorized = winsorize_series(series, lower=0.1, upper=0.9)
    
    # Check that extreme values are capped
    assert winsorized.min() >= series.quantile(0.1)
    assert winsorized.max() <= series.quantile(0.9)


def test_rank_transform_empty():
    """Test rank transform with empty series."""
    series = pd.Series([], dtype=float)
    transformed = rank_transform(series)
    
    assert len(transformed) == 0


def test_rank_transform_all_missing():
    """Test rank transform with all missing values."""
    series = pd.Series([np.nan, np.nan, np.nan])
    transformed = rank_transform(series)
    
    assert transformed.isna().all()


def test_rank_transform_monotonic():
    """Test that rank transform preserves ordering."""
    series = pd.Series([5, 2, 8, 1, 9])
    transformed = rank_transform(series)
    
    # Check that ordering is preserved
    assert transformed.iloc[0] > transformed.iloc[1]  # 5 > 2
    assert transformed.iloc[2] > transformed.iloc[0]  # 8 > 5
    assert transformed.iloc[4] > transformed.iloc[2]  # 9 > 8
    assert transformed.iloc[3] < transformed.iloc[1]  # 1 < 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
