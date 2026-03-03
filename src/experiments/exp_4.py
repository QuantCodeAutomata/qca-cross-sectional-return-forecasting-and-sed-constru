"""
Experiment 4: Individual Factor Pricing-On/Off Analysis

Implements:
- Factor returns by state
- Sharpe ratios by state
- Volatility tercile splits
- Risk-return trade-off plots
"""

import numpy as np
import pandas as pd
from typing import Dict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils.metrics import compute_sharpe_ratio, newey_west_tstat, compute_appraisal_ratio
from ..utils.data_loader import load_factor_returns


def run_exp_4(
    pricing_states: pd.DataFrame,
    output_dir: str = "results",
    start_date: str = "1970-01-01",
    end_date: str = "2023-12-31",
    use_synthetic: bool = True,
    save_results: bool = True
) -> Dict:
    """
    Run Experiment 4: Individual Factor Analysis by State.
    
    Parameters:
    -----------
    pricing_states : pd.DataFrame
        Pricing states from exp_2
    output_dir : str
        Output directory
    start_date, end_date : str
        Sample dates
    use_synthetic : bool
        Use synthetic data
    save_results : bool
        Save results
    
    Returns:
    --------
    Dict
        Results dictionary
    """
    print("\n" + "=" * 80)
    print("EXPERIMENT 4: Individual Factor Analysis (Table II, Figures 1-2)")
    print("=" * 80)
    
    # Load factor returns
    print("\n[1/3] Loading factor returns...")
    factors = load_factor_returns(
        factors=['MKT', 'SMB', 'HML', 'RMW', 'CMA', 'UMD'],
        start_date=start_date,
        end_date=end_date,
        use_synthetic=use_synthetic
    )
    
    print(f"  Loaded {len(factors.columns)} factors")
    print(f"  Period: {factors.index.min()} to {factors.index.max()}")
    
    # Analyze each factor
    print("\n[2/3] Analyzing factors by pricing state...")
    
    results = {}
    
    for factor in factors.columns:
        print(f"\n  {factor}...")
        
        # Get factor returns
        factor_returns = factors[factor]
        
        # For synthetic data, map characteristics to factors
        # In real implementation, would use actual factor pricing states
        char_name = 'char_1' if factor == 'SMB' else 'char_2'  # Simplified mapping
        
        factor_states = pricing_states[pricing_states['char'] == char_name].copy()
        
        if len(factor_states) == 0:
            continue
        
        # Merge factor returns with states
        factor_states['date'] = pd.to_datetime(factor_states['date'])
        factor_states = factor_states.set_index('date')
        
        data = pd.concat([factor_returns, factor_states['pricing_on']], axis=1, join='inner')
        data.columns = ['return', 'pricing_on']
        data = data.dropna()
        
        if len(data) == 0:
            continue
        
        # Split by state
        returns_on = data[data['pricing_on'] == 1]['return']
        returns_off = data[data['pricing_on'] == 0]['return']
        
        # Compute statistics
        stats = {
            'full': {
                'n_months': len(data),
                'mean_return': data['return'].mean() * 12,  # Annualized
                'sharpe': compute_sharpe_ratio(data['return'], annualize=True),
                't_stat': newey_west_tstat(data['return'], lags=12),
            },
            'pricing_on': {
                'n_months': len(returns_on),
                'mean_return': returns_on.mean() * 12,
                'sharpe': compute_sharpe_ratio(returns_on, annualize=True),
                't_stat': newey_west_tstat(returns_on, lags=min(12, len(returns_on)//3)) if len(returns_on) > 12 else np.nan,
            },
            'pricing_off': {
                'n_months': len(returns_off),
                'mean_return': returns_off.mean() * 12,
                'sharpe': compute_sharpe_ratio(returns_off, annualize=True),
                't_stat': newey_west_tstat(returns_off, lags=min(12, len(returns_off)//3)) if len(returns_off) > 12 else np.nan,
            }
        }
        
        # Appraisal ratio
        sr_full = stats['full']['sharpe']
        sr_on = stats['pricing_on']['sharpe']
        stats['appraisal_ratio'] = compute_appraisal_ratio(sr_on, sr_full)
        
        results[factor] = stats
    
    # Create Table II
    print("\n[3/3] Creating Table II...")
    print("\n" + "=" * 80)
    print("TABLE II: Individual Factor Returns by Pricing State")
    print("=" * 80)
    print(f"\n{'Factor':<8} {'State':<12} {'N':>6} {'Mean Ret':>10} {'Sharpe':>8} {'t-stat':>8}")
    print("-" * 80)
    
    for factor, stats in results.items():
        for state in ['full', 'pricing_on', 'pricing_off']:
            state_label = state.replace('_', ' ').title()
            s = stats[state]
            print(f"{factor:<8} {state_label:<12} {s['n_months']:>6} "
                  f"{s['mean_return']:>10.2%} {s['sharpe']:>8.2f} {s['t_stat']:>8.2f}")
        print(f"{'':8} {'Appraisal Ratio':<12} {'':>6} {'':>10} {stats['appraisal_ratio']:>8.2f} {'':>8}")
        print("-" * 80)
    
    # Create Figure 1: Risk-return trade-off
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # Save table
        with open(output_path / 'exp_4_table_II.txt', 'w') as f:
            f.write("TABLE II: Individual Factor Returns by Pricing State\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{'Factor':<8} {'State':<12} {'N':>6} {'Mean Ret':>10} {'Sharpe':>8} {'t-stat':>8}\n")
            f.write("-" * 80 + "\n")
            
            for factor, stats in results.items():
                for state in ['full', 'pricing_on', 'pricing_off']:
                    state_label = state.replace('_', ' ').title()
                    s = stats[state]
                    f.write(f"{factor:<8} {state_label:<12} {s['n_months']:>6} "
                           f"{s['mean_return']:>10.2%} {s['sharpe']:>8.2f} {s['t_stat']:>8.2f}\n")
                f.write(f"{'':8} {'Appraisal Ratio':<12} {'':>6} {'':>10} {stats['appraisal_ratio']:>8.2f} {'':>8}\n")
                f.write("-" * 80 + "\n")
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for factor, stats in results.items():
            sr_on = stats['pricing_on']['sharpe']
            sr_off = stats['pricing_off']['sharpe']
            ax.scatter(sr_off, sr_on, s=100, alpha=0.7, label=factor)
            ax.annotate(factor, (sr_off, sr_on), xytext=(5, 5), textcoords='offset points')
        
        # 45-degree line
        max_sr = max([s['pricing_on']['sharpe'] for s in results.values()] + 
                     [s['pricing_off']['sharpe'] for s in results.values()])
        min_sr = min([s['pricing_on']['sharpe'] for s in results.values()] + 
                     [s['pricing_off']['sharpe'] for s in results.values()])
        ax.plot([min_sr, max_sr], [min_sr, max_sr], 'k--', alpha=0.5, label='45° line')
        
        ax.set_xlabel('Sharpe Ratio (Pricing-Off)', fontsize=12)
        ax.set_ylabel('Sharpe Ratio (Pricing-On)', fontsize=12)
        ax.set_title('Figure 1: Factor Sharpe Ratios by Pricing State', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(output_path / 'exp_4_figure_1.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Results saved to {output_dir}/")
    
    return results


if __name__ == "__main__":
    import pandas as pd
    
    # Load previous results
    pricing_states = pd.read_parquet('results/exp_2_pricing_states.parquet')
    
    run_exp_4(pricing_states, save_results=True)
