"""
Utility functions for cross-sectional return forecasting
"""

from .data_loader import load_crsp_data, load_factor_returns, load_characteristics
from .transforms import rank_transform, compute_expanding_window_avg
from .metrics import compute_sed, compute_oos_r2, compute_sharpe_ratio, newey_west_tstat
from .portfolio import construct_decile_portfolios, compute_long_short_returns

__all__ = [
    'load_crsp_data',
    'load_factor_returns',
    'load_characteristics',
    'rank_transform',
    'compute_expanding_window_avg',
    'compute_sed',
    'compute_oos_r2',
    'compute_sharpe_ratio',
    'newey_west_tstat',
    'construct_decile_portfolios',
    'compute_long_short_returns',
]
