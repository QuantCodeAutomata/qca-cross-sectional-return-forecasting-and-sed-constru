"""
Experiment 1: Cross-Sectional Return Forecasting and SED Construction

Implements:
- Rank-based characteristic transformation
- Monthly cross-sectional regressions (Fama-MacBeth style)
- Expanding-window coefficient averaging
- SED (Squared Error Difference) metric computation
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import os
from pathlib import Path

from ..utils.data_loader import (
    load_crsp_data, load_characteristics, load_risk_free_rate
)
from ..utils.transforms import rank_transform, compute_expanding_window_avg
from ..utils.metrics import compute_sed, compute_oos_r2


def run_cross_sectional_regression(
    returns: pd.Series,
    characteristics: pd.DataFrame,
    weights: Optional[pd.Series] = None,
    min_obs: int = 20
) -> Tuple[float, np.ndarray, int]:
    """
    Run monthly cross-sectional WLS regression.
    
    r_i = a + b' * C_i + epsilon
    
    Parameters:
    -----------
    returns : pd.Series
        Stock returns for the month
    characteristics : pd.DataFrame
        Rank-transformed characteristics
    weights : pd.Series, optional
        Market cap weights
    min_obs : int
        Minimum observations required
    
    Returns:
    --------
    Tuple[float, np.ndarray, int]
        Intercept, slope coefficients, number of observations
    """
    # Align data
    common_idx = returns.index.intersection(characteristics.index)
    
    if weights is not None:
        common_idx = common_idx.intersection(weights.index)
    
    if len(common_idx) < min_obs:
        return np.nan, np.full(characteristics.shape[1], np.nan), 0
    
    y = returns.loc[common_idx].values
    X = characteristics.loc[common_idx].values
    
    # Add intercept
    X_with_const = np.column_stack([np.ones(len(X)), X])
    
    # Weights
    if weights is None:
        w = np.ones(len(y))
    else:
        w = weights.loc[common_idx].values
    
    # Weighted least squares
    W = np.diag(w)
    
    try:
        # (X'WX)^(-1) X'Wy
        XtWX = X_with_const.T @ W @ X_with_const
        XtWy = X_with_const.T @ W @ y
        
        coeffs = np.linalg.solve(XtWX, XtWy)
        
        intercept = coeffs[0]
        slopes = coeffs[1:]
        
        return intercept, slopes, len(common_idx)
    
    except np.linalg.LinAlgError:
        return np.nan, np.full(characteristics.shape[1], np.nan), 0


def construct_forecast(
    characteristics: pd.DataFrame,
    intercept: float,
    slopes: np.ndarray
) -> pd.Series:
    """
    Construct return forecast from characteristics and coefficients.
    
    r_hat_i = a + b' * C_i
    
    Parameters:
    -----------
    characteristics : pd.DataFrame
        Rank-transformed characteristics
    intercept : float
        Intercept coefficient
    slopes : np.ndarray
        Slope coefficients
    
    Returns:
    --------
    pd.Series
        Forecasted returns
    """
    if np.isnan(intercept) or np.any(np.isnan(slopes)):
        return pd.Series(index=characteristics.index, dtype=float)
    
    X = characteristics.values
    forecasts = intercept + X @ slopes
    
    return pd.Series(forecasts, index=characteristics.index)


def run_exp_1(
    output_dir: str = "results",
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    oos_start: str = "1975-01-01",
    use_synthetic: bool = True,
    save_results: bool = True
) -> Dict:
    """
    Run Experiment 1: Cross-Sectional Return Forecasting and SED Construction.
    
    Parameters:
    -----------
    output_dir : str
        Directory to save results
    start_date : str
        Sample start date
    end_date : str
        Sample end date
    oos_start : str
        Out-of-sample evaluation start date
    use_synthetic : bool
        If True, use synthetic data
    save_results : bool
        If True, save results to files
    
    Returns:
    --------
    Dict
        Results dictionary with SED series and forecasts
    """
    print("=" * 80)
    print("EXPERIMENT 1: Cross-Sectional Return Forecasting and SED Construction")
    print("=" * 80)
    
    # Load data
    print("\n[1/6] Loading data...")
    crsp = load_crsp_data(start_date, end_date, use_synthetic=use_synthetic)
    chars = load_characteristics(n_characteristics=5, start_date=start_date, 
                                 end_date=end_date, use_synthetic=use_synthetic)
    rf = load_risk_free_rate(start_date, end_date, use_synthetic=use_synthetic)
    
    # Compute excess returns
    crsp = crsp.merge(
        pd.DataFrame({'date': rf.index, 'rf': rf.values}),
        on='date',
        how='left'
    )
    crsp['excess_ret'] = crsp['ret'] - crsp['rf']
    
    print(f"  Loaded {len(crsp['permno'].unique())} stocks")
    print(f"  Period: {crsp['date'].min()} to {crsp['date'].max()}")
    print(f"  Characteristics: {len([c for c in chars.columns if c.startswith('char_')])}")
    
    # Rank-transform characteristics
    print("\n[2/6] Rank-transforming characteristics...")
    char_cols = [c for c in chars.columns if c.startswith('char_')]
    
    for char in char_cols:
        chars[f'{char}_rank'] = chars.groupby('date')[char].transform(rank_transform)
    
    rank_cols = [f'{c}_rank' for c in char_cols]
    
    # Merge with CRSP
    data = crsp.merge(chars[['date', 'permno'] + rank_cols], on=['date', 'permno'], how='left')
    
    # Run monthly cross-sectional regressions
    print("\n[3/6] Running monthly cross-sectional regressions...")
    dates = sorted(data['date'].unique())
    
    results = []
    for i, date in enumerate(dates):
        if i == 0:
            continue  # Skip first month (need lagged characteristics)
        
        # Get data for this month
        current_month = data[data['date'] == date]
        prior_month = data[data['date'] == dates[i-1]]
        
        # Merge current returns with prior characteristics
        reg_data = current_month[['permno', 'excess_ret', 'mkt_cap']].merge(
            prior_month[['permno'] + rank_cols],
            on='permno',
            how='inner'
        )
        
        if len(reg_data) < 20:
            continue
        
        # Run regression for each characteristic
        for char in char_cols:
            char_rank = f'{char}_rank'
            
            if char_rank not in reg_data.columns:
                continue
            
            # Drop missing
            valid = reg_data.dropna(subset=['excess_ret', char_rank, 'mkt_cap'])
            
            if len(valid) < 20:
                continue
            
            # Single-variable regression
            intercept, slopes, n_obs = run_cross_sectional_regression(
                returns=valid['excess_ret'],
                characteristics=valid[[char_rank]],
                weights=valid['mkt_cap'],
                min_obs=20
            )
            
            if not np.isnan(intercept):
                results.append({
                    'date': date,
                    'char': char,
                    'intercept': intercept,
                    'slope': slopes[0],
                    'n_obs': n_obs
                })
    
    results_df = pd.DataFrame(results)
    print(f"  Completed {len(results_df)} regressions")
    
    # Compute expanding-window averages
    print("\n[4/6] Computing expanding-window coefficient averages...")
    forecast_results = []
    
    for char in char_cols:
        char_results = results_df[results_df['char'] == char].copy()
        char_results = char_results.sort_values('date')
        
        # Expanding averages
        char_results['intercept_avg'] = compute_expanding_window_avg(
            char_results.set_index('date')['intercept']
        ).values
        char_results['slope_avg'] = compute_expanding_window_avg(
            char_results.set_index('date')['slope']
        ).values
        
        forecast_results.append(char_results)
    
    forecast_df = pd.concat(forecast_results, ignore_index=True)
    
    # Generate forecasts and compute SED
    print("\n[5/6] Generating forecasts and computing SED...")
    sed_results = []
    
    for char in char_cols:
        char_forecast = forecast_df[forecast_df['char'] == char].copy()
        char_rank = f'{char}_rank'
        
        for i in range(len(char_forecast)):
            row = char_forecast.iloc[i]
            forecast_date = row['date']
            
            # Find next month's data
            date_idx = dates.index(forecast_date)
            if date_idx >= len(dates) - 1:
                continue
            
            next_date = dates[date_idx + 1]
            
            # Get current characteristics and next month's returns
            current_data = data[data['date'] == forecast_date]
            next_data = data[data['date'] == next_date]
            
            # Generate forecasts
            char_data = current_data.dropna(subset=[char_rank])
            
            if len(char_data) == 0:
                continue
            
            forecasts = construct_forecast(
                characteristics=char_data[[char_rank]],
                intercept=row['intercept_avg'],
                slopes=np.array([row['slope_avg']])
            )
            forecasts.index = char_data['permno']
            
            # Align with realized returns
            realized_data = next_data[['permno', 'excess_ret', 'mkt_cap']].set_index('permno')
            
            common_stocks = forecasts.index.intersection(realized_data.index)
            
            if len(common_stocks) < 20:
                continue
            
            # Compute SED
            sed = compute_sed(
                realized=realized_data.loc[common_stocks, 'excess_ret'],
                forecast=forecasts.loc[common_stocks],
                weights=realized_data.loc[common_stocks, 'mkt_cap'],
                demean=True
            )
            
            # Compute OOS R2
            r2 = compute_oos_r2(
                realized=realized_data.loc[common_stocks, 'excess_ret'],
                forecast=forecasts.loc[common_stocks],
                weights=realized_data.loc[common_stocks, 'mkt_cap']
            )
            
            sed_results.append({
                'date': next_date,
                'char': char,
                'sed': sed,
                'r2': r2,
                'n_stocks': len(common_stocks)
            })
    
    sed_df = pd.DataFrame(sed_results)
    
    # Filter to OOS period
    oos_start_dt = pd.to_datetime(oos_start)
    sed_oos = sed_df[sed_df['date'] >= oos_start_dt].copy()
    
    print(f"  Generated {len(sed_oos)} SED observations (OOS)")
    
    # Compute summary statistics
    print("\n[6/6] Computing summary statistics...")
    summary = {}
    
    for char in char_cols:
        char_sed = sed_oos[sed_oos['char'] == char]
        
        if len(char_sed) > 0:
            summary[char] = {
                'mean_sed': char_sed['sed'].mean(),
                'std_sed': char_sed['sed'].std(),
                'frac_positive': (char_sed['sed'] > 0).mean(),
                'mean_r2': char_sed['r2'].mean(),
                'n_months': len(char_sed)
            }
    
    # Save results
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        sed_oos.to_parquet(output_path / 'exp_1_sed_series.parquet')
        forecast_df.to_parquet(output_path / 'exp_1_coefficients.parquet')
        
        with open(output_path / 'exp_1_summary.txt', 'w') as f:
            f.write("EXPERIMENT 1 SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            for char, stats in summary.items():
                f.write(f"{char}:\n")
                f.write(f"  Mean SED: {stats['mean_sed']:.6f}\n")
                f.write(f"  Std SED: {stats['std_sed']:.6f}\n")
                f.write(f"  Fraction positive: {stats['frac_positive']:.2%}\n")
                f.write(f"  Mean R2: {stats['mean_r2']:.6f}\n")
                f.write(f"  Months: {stats['n_months']}\n\n")
        
        print(f"\n✓ Results saved to {output_dir}/")
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS (Out-of-Sample)")
    print("=" * 80)
    for char, stats in summary.items():
        print(f"\n{char}:")
        print(f"  Mean SED: {stats['mean_sed']:.6f}")
        print(f"  Fraction positive: {stats['frac_positive']:.2%}")
        print(f"  Mean R²: {stats['mean_r2']:.6f}")
    
    return {
        'sed_series': sed_oos,
        'coefficients': forecast_df,
        'summary': summary
    }


if __name__ == "__main__":
    run_exp_1(save_results=True)
