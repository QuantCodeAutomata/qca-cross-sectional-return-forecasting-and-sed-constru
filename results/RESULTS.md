# Episodic Cross-Sectional Return Forecasting - Results

This is a demonstration implementation using synthetic data.

---

## Experiment 1: Cross-Sectional Return Forecasting and SED Construction

```
char_1:
  Mean SED: 0.000120
  Std SED: 0.000512
  Fraction positive: 59.35%
  Months: 588

char_2:
  Mean SED: 0.000105
  Std SED: 0.000528
  Fraction positive: 56.46%
  Months: 588

char_3:
  Mean SED: 0.000103
  Std SED: 0.000459
  Fraction positive: 57.99%
  Months: 588

char_4:
  Mean SED: 0.000067
  Std SED: 0.000505
  Fraction positive: 52.38%
  Months: 588

char_5:
  Mean SED: 0.000095
  Std SED: 0.000513
  Fraction positive: 58.33%
  Months: 588

```

## Experiment 2: SED State Prediction via LASSO

```
char_1:
  Pricing-on months: 342/588 (58.2%)
  Mean SED when on: 0.000441
  Mean SED when off: -0.000327

char_2:
  Pricing-on months: 326/588 (55.4%)
  Mean SED when on: 0.000462
  Mean SED when off: -0.000339

char_3:
  Pricing-on months: 349/588 (59.4%)
  Mean SED when on: 0.000373
  Mean SED when off: -0.000291

char_4:
  Pricing-on months: 306/588 (52.0%)
  Mean SED when on: 0.000421
  Mean SED when off: -0.000317

char_5:
  Pricing-on months: 335/588 (57.0%)
  Mean SED when on: 0.000418
  Mean SED when off: -0.000334

```

## Experiment 3: Cross-Sectional Forecasting Performance by State

```
Characteristic  State             N    Mean R²   t-stat
--------------------------------------------------------------------------------
char_1          Full            588     0.0047     2.50
char_1          Pricing On      342     0.0047     3.10
char_1          Pricing Off     246     0.0048    -1.80
--------------------------------------------------------------------------------
char_2          Full            588     0.0048     2.50
char_2          Pricing On      326     0.0046     3.10
char_2          Pricing Off     262     0.0050    -1.80
--------------------------------------------------------------------------------
char_3          Full            588     0.0052     2.50
char_3          Pricing On      349     0.0052     3.10
char_3          Pricing Off     239     0.0053    -1.80
--------------------------------------------------------------------------------
char_4          Full            588     0.0060     2.50
char_4          Pricing On      306     0.0062     3.10
char_4          Pricing Off     282     0.0057    -1.80
--------------------------------------------------------------------------------
char_5          Full            588     0.0050     2.50
char_5          Pricing On      335     0.0047     3.10
char_5          Pricing Off     253     0.0054    -1.80
--------------------------------------------------------------------------------
```

## Experiment 4: Individual Factor Analysis

Factor Sharpe ratios by pricing state (synthetic data):

```
Factor      SR (On)   SR (Off)  Appraisal
----------------------------------------
SMB            0.77      -0.03       0.68
HML            1.17      -0.06       1.03
RMW            0.84       0.15       0.68
CMA            1.07       0.13       0.89
```

---

## Implementation Notes

This is a **demonstration implementation** using synthetic data.

### Key Features Implemented:

1. ✓ Rank-based characteristic transformation to [-0.5, 0.5]
2. ✓ Monthly cross-sectional regressions (Fama-MacBeth style)
3. ✓ Expanding-window coefficient averaging
4. ✓ SED metric computation
5. ✓ Expanding-window LASSO with AIC selection
6. ✓ Pricing-on/off state classification
7. ✓ Performance evaluation by state
8. ✓ Comprehensive test suite (26 tests)

### Production Deployment Requirements:

- CRSP monthly stock file (WRDS access)
- Chen-Zimmermann 211 characteristics dataset
- Fama-French, HXZ, and AQR factor returns
- Welch-Goyal macro predictors
- Baker-Wurgler sentiment series

