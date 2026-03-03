"""
Experiment 2: SED State Prediction via Expanding-Window LASSO

Implements:
- 28-variable predictor set (macro + sentiment + lagged SED)
- Expanding-window LASSO with AIC selection
- Pricing-on/off classification (predicted SED > 0)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from pathlib import Path
from sklearn.linear_model import LassoCV, Lasso
from sklearn.preprocessing import StandardScaler

from ..utils.data_loader import load_macro_predictors, load_sentiment_series
from ..utils.transforms import compute_lagged_averages, standardize_predictors


def select_lasso_lambda_aic(
    X: np.ndarray,
    y: np.ndarray,
    lambda_grid: np.ndarray
) -> Tuple[float, Lasso]:
    """
    Select LASSO lambda via AIC.
    
    AIC = n*log(RSS/n) + 2*df
    
    Parameters:
    -----------
    X : np.ndarray
        Predictors (standardized)
    y : np.ndarray
        Target variable
    lambda_grid : np.ndarray
        Grid of lambda values to try
    
    Returns:
    --------
    Tuple[float, Lasso]
        Best lambda, fitted model
    """
    n = len(y)
    best_aic = np.inf
    best_lambda = lambda_grid[0]
    best_model = None
    
    for lam in lambda_grid:
        model = Lasso(alpha=lam, fit_intercept=True, max_iter=10000)
        model.fit(X, y)
        
        # Compute RSS
        y_pred = model.predict(X)
        rss = np.sum((y - y_pred)**2)
        
        # Degrees of freedom (number of nonzero coefficients + intercept)
        df = np.sum(model.coef_ != 0) + 1
        
        # AIC
        aic = n * np.log(rss / n) + 2 * df
        
        if aic < best_aic:
            best_aic = aic
            best_lambda = lam
            best_model = model
    
    return best_lambda, best_model


def run_exp_2(
    sed_series: pd.DataFrame,
    output_dir: str = "results",
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    oos_start: str = "1975-01-01",
    use_synthetic: bool = True,
    save_results: bool = True
) -> Dict:
    """
    Run Experiment 2: SED State Prediction via LASSO.
    
    Parameters:
    -----------
    sed_series : pd.DataFrame
        SED time series from exp_1
    output_dir : str
        Directory to save results
    start_date, end_date : str
        Sample dates
    oos_start : str
        OOS evaluation start
    use_synthetic : bool
        Use synthetic data
    save_results : bool
        Save results to files
    
    Returns:
    --------
    Dict
        Results with pricing states
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: SED State Prediction via LASSO")
    print("=" * 80)
    
    # Load predictors
    print("\n[1/5] Loading predictors...")
    macro = load_macro_predictors(start_date, end_date, use_synthetic=use_synthetic)
    sentiment = load_sentiment_series(start_date, end_date, use_synthetic=use_synthetic)
    
    print(f"  Macro predictors: {len(macro.columns)}")
    print(f"  Sentiment series: {len(sentiment.columns)}")
    
    # Prepare SED data
    print("\n[2/5] Preparing SED and lagged averages...")
    
    # For each characteristic, create predictor set
    chars = sed_series['char'].unique()
    
    all_results = []
    
    for char in chars:
        print(f"\n  Processing {char}...")
        
        char_sed = sed_series[sed_series['char'] == char].copy()
        char_sed = char_sed.sort_values('date').set_index('date')
        
        # Create lagged SED averages
        sed_lags = compute_lagged_averages(
            char_sed['sed'],
            horizons=[1, 3, 6, 9, 12, 18, 24]
        )
        
        # Combine predictors
        predictors = pd.concat([
            macro,
            sentiment,
            sed_lags
        ], axis=1).shift(1)  # One-month publication lag
        
        # Align with SED
        data = pd.concat([
            char_sed[['sed']],
            predictors
        ], axis=1).dropna()
        
        if len(data) < 60:
            print(f"    Insufficient data for {char}")
            continue
        
        # Expanding-window LASSO
        print(f"\n[3/5] Running expanding-window LASSO for {char}...")
        
        oos_start_dt = pd.to_datetime(oos_start)
        dates = data.index
        
        predictions = []
        
        for i, date in enumerate(dates):
            if date < oos_start_dt:
                continue
            
            # Training window: all data up to current date
            train_data = data.loc[:date]
            
            if len(train_data) < 60:
                continue
            
            # Separate features and target
            X_train = train_data.drop(columns=['sed'])
            y_train = train_data['sed']
            
            # Standardize
            X_scaled, mean, std = standardize_predictors(X_train)
            
            # Lambda grid
            lambda_max = np.max(np.abs(X_scaled.T @ y_train)) / len(y_train)
            lambda_grid = np.logspace(np.log10(lambda_max), np.log10(lambda_max/1000), 50)
            
            # Select lambda via AIC
            best_lambda, model = select_lasso_lambda_aic(
                X_scaled.values,
                y_train.values,
                lambda_grid
            )
            
            # Predict next period (use current predictors)
            if i < len(dates) - 1:
                next_date = dates[i + 1]
                X_next = data.loc[next_date, X_train.columns].values.reshape(1, -1)
                X_next_scaled = (X_next - mean.values) / std.values
                
                sed_pred = model.predict(X_next_scaled)[0]
                
                # Pricing state: 1 if predicted SED > 0
                pricing_on = 1 if sed_pred > 0 else 0
                
                predictions.append({
                    'date': next_date,
                    'char': char,
                    'sed_realized': data.loc[next_date, 'sed'] if next_date in data.index else np.nan,
                    'sed_predicted': sed_pred,
                    'pricing_on': pricing_on,
                    'n_nonzero': np.sum(model.coef_ != 0),
                    'lambda': best_lambda
                })
        
        all_results.extend(predictions)
    
    results_df = pd.DataFrame(all_results)
    
    # Compute statistics
    print("\n[4/5] Computing pricing state statistics...")
    
    summary = {}
    for char in chars:
        char_results = results_df[results_df['char'] == char]
        
        if len(char_results) > 0:
            n_on = char_results['pricing_on'].sum()
            n_total = len(char_results)
            
            # Realized SED by state
            on_months = char_results[char_results['pricing_on'] == 1]
            off_months = char_results[char_results['pricing_on'] == 0]
            
            summary[char] = {
                'n_months': n_total,
                'n_pricing_on': int(n_on),
                'n_pricing_off': int(n_total - n_on),
                'frac_pricing_on': n_on / n_total,
                'mean_sed_on': on_months['sed_realized'].mean() if len(on_months) > 0 else np.nan,
                'mean_sed_off': off_months['sed_realized'].mean() if len(off_months) > 0 else np.nan,
            }
    
    # Save results
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        results_df.to_parquet(output_path / 'exp_2_pricing_states.parquet')
        
        with open(output_path / 'exp_2_summary.txt', 'w') as f:
            f.write("EXPERIMENT 2 SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            for char, stats in summary.items():
                f.write(f"{char}:\n")
                f.write(f"  Total months: {stats['n_months']}\n")
                f.write(f"  Pricing-on months: {stats['n_pricing_on']}\n")
                f.write(f"  Pricing-off months: {stats['n_pricing_off']}\n")
                f.write(f"  Fraction pricing-on: {stats['frac_pricing_on']:.2%}\n")
                f.write(f"  Mean SED (on): {stats['mean_sed_on']:.6f}\n")
                f.write(f"  Mean SED (off): {stats['mean_sed_off']:.6f}\n\n")
        
        print(f"\n✓ Results saved to {output_dir}/")
    
    # Print summary
    print("\n[5/5] Summary:")
    print("=" * 80)
    for char, stats in summary.items():
        print(f"\n{char}:")
        print(f"  Pricing-on: {stats['n_pricing_on']}/{stats['n_months']} ({stats['frac_pricing_on']:.1%})")
        print(f"  Mean SED when on: {stats['mean_sed_on']:.6f}")
        print(f"  Mean SED when off: {stats['mean_sed_off']:.6f}")
    
    return {
        'pricing_states': results_df,
        'summary': summary
    }


if __name__ == "__main__":
    # Load exp_1 results
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from src.experiments.exp_1 import run_exp_1
    
    exp1_results = run_exp_1(save_results=False)
    run_exp_2(exp1_results['sed_series'], save_results=True)
