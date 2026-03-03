# Episodic Cross-Sectional Return Forecasting and Factor Pricing

This repository implements the methodology for cross-sectional return forecasting and factor pricing state prediction as described in the research on episodic factor pricing.

## Overview

The project implements eight comprehensive experiments:

1. **exp_1**: Cross-Sectional Return Forecasting and SED Construction
2. **exp_2**: SED State Prediction via Expanding-Window LASSO
3. **exp_3**: FF3 and FF5 Forecasting Performance by Pricing States
4. **exp_4**: Individual Factor Pricing-On/Off Analysis
5. **exp_5**: Mean-Variance Efficient Factor Portfolios (UMP/PMP)
6. **exp_6**: Transaction-Cost-Aware Factor Portfolio Optimization
7. **exp_7**: State-Dependent Risk Prices and Conditional SDF Analysis
8. **exp_8**: Breadth Analysis Across 211 Chen-Zimmermann Factors

## Repository Structure

```
.
├── src/
│   ├── experiments/      # Individual experiment implementations
│   ├── utils/            # Utility functions and data loaders
│   └── __init__.py
├── data/                 # Data storage (not included in repo)
├── results/              # Experiment results, metrics, and plots
├── tests/                # Pytest test suite
├── requirements.txt      # Python dependencies
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Data Requirements

This project requires:
- CRSP monthly stock file (Jan 1970 - Dec 2023)
- Chen and Zimmermann (2022) 211 characteristics dataset
- Fama-French factor returns
- Hou-Xue-Zhang factor returns
- Frazzini-Pedersen BAB factor
- Welch-Goyal macro predictors
- Baker-Wurgler sentiment series

Data is accessed via the Massive API (set `MASSIVE_TOKEN` environment variable).

## Running Experiments

```bash
# Run all experiments
python -m src.main

# Run specific experiment
python -m src.experiments.exp_1

# Run tests
pytest tests/
```

## Results

All results are saved to the `results/` folder:
- Metrics and statistics in `results/RESULTS.md`
- Tables in CSV and LaTeX format
- Plots and figures in PNG format

## Key Findings

See `results/RESULTS.md` for detailed metrics and findings from each experiment.

## License

This research implementation is for academic and educational purposes.
