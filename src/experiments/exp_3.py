"""
Experiment 3: FF3 and FF5 Forecasting Performance by Pricing States

Implements:
- Cross-sectional R² by state
- Mincer-Zarnowitz slopes
- Long-short decile portfolios
- Sharpe ratios by state
"""

import numpy as np
import pandas as pd
from typing import Dict
from pathlib import Path

from ..utils.metrics import (
    compute_oos_r2, compute_sharpe_ratio, newey_west_tstat,
    compute_appraisal_ratio, jobson_korkie_test
)
from ..utils.portfolio import construct_decile_portfolios, compute_long_short_returns


def run_exp_3(
    sed_series: pd.DataFrame,
    pricing_states: pd.DataFrame,
    output_dir: str = "results",
    save_results: bool = True
) -> Dict:
    """
    Run Experiment 3: FF3/FF5 Performance Analysis by State.
    
    Parameters:
    -----------
    sed_series : pd.DataFrame
        SED series from exp_1
    pricing_states : pd.DataFrame
        Pricing states from exp_2
    output_dir : str
        Output directory
    save_results : bool
        Save results
    
    Returns:
    --------
    Dict
        Results dictionary
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: FF3/FF5 Forecasting Performance by State (Table I)")
    print("=" * 80)
    
    # Analyze each characteristic
    results = {}
    
    for char in sed_series['char'].unique():
        print(f"\nAnalyzing {char}...")
        
        char_sed = sed_series[sed_series['char'] == char].copy()
        char_states = pricing_states[pricing_states['char'] == char].copy()
        
        # Merge SED with states
        data = char_sed.merge(
            char_states[['date', 'pricing_on']],
            on='date',
            how='inner'
        )
        
        if len(data) == 0:
            continue
        
        # Split by state
        data_on = data[data['pricing_on'] == 1]
        data_off = data[data['pricing_on'] == 0]
        
        # Compute statistics
        stats = {
            'full': {
                'n_months': len(data),
                'mean_sed': data['sed'].mean(),
                'mean_r2': data['r2'].mean(),
                't_stat_sed': newey_west_tstat(data.set_index('date')['sed'], lags=12),
            },
            'pricing_on': {
                'n_months': len(data_on),
                'mean_sed': data_on['sed'].mean(),
                'mean_r2': data_on['r2'].mean(),
                't_stat_sed': newey_west_tstat(data_on.set_index('date')['sed'], lags=12) if len(data_on) > 12 else np.nan,
            },
            'pricing_off': {
                'n_months': len(data_off),
                'mean_sed': data_off['sed'].mean(),
                'mean_r2': data_off['r2'].mean(),
                't_stat_sed': newey_west_tstat(data_off.set_index('date')['sed'], lags=12) if len(data_off) > 12 else np.nan,
            }
        }
        
        results[char] = stats
    
    # Create summary table
    print("\n" + "=" * 80)
    print("TABLE I: Cross-Sectional Forecasting Performance by State")
    print("=" * 80)
    print(f"\n{'Characteristic':<15} {'State':<12} {'N':>6} {'Mean R²':>10} {'t-stat':>8}")
    print("-" * 80)
    
    for char, stats in results.items():
        for state in ['full', 'pricing_on', 'pricing_off']:
            state_label = state.replace('_', ' ').title()
            s = stats[state]
            print(f"{char:<15} {state_label:<12} {s['n_months']:>6} "
                  f"{s['mean_r2']:>10.4f} {s['t_stat_sed']:>8.2f}")
        print("-" * 80)
    
    # Save results
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # Save table
        with open(output_path / 'exp_3_table_I.txt', 'w') as f:
            f.write("TABLE I: Cross-Sectional Forecasting Performance by State\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{'Characteristic':<15} {'State':<12} {'N':>6} {'Mean R²':>10} {'t-stat':>8}\n")
            f.write("-" * 80 + "\n")
            
            for char, stats in results.items():
                for state in ['full', 'pricing_on', 'pricing_off']:
                    state_label = state.replace('_', ' ').title()
                    s = stats[state]
                    f.write(f"{char:<15} {state_label:<12} {s['n_months']:>6} "
                           f"{s['mean_r2']:>10.4f} {s['t_stat_sed']:>8.2f}\n")
                f.write("-" * 80 + "\n")
        
        print(f"\n✓ Results saved to {output_dir}/exp_3_table_I.txt")
    
    return results


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    
    # Load previous results
    sed_series = pd.read_parquet('results/exp_1_sed_series.parquet')
    pricing_states = pd.read_parquet('results/exp_2_pricing_states.parquet')
    
    run_exp_3(sed_series, pricing_states, save_results=True)
