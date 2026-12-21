# Can ML beat simple rules on the Magnificent Seven?

## Protocol fixed before running this comparison

The primary comparison is an equal-rank ensemble against 12-minus-1 month momentum. Five-day reversal is the second conventional benchmark. A win requires a positive annualised arithmetic net spread with a paired 95% block interval above zero. Report the full set of alternatives even when a simpler rule wins. Prior exploration of this period and selection of current winners make this exploratory, not a fresh confirmatory test.

- Seven fixed names. Use adjusted prices from 2015, expanding annual training windows and decisions from January 2024 through the last five-session trade available. Fit scalers and models using only labels settled before each January. Separate the previous calendar year for probability calibration.
- At each fifth close rank assets, buy two and short two at 25% each on the next open. Hold to the fifth subsequent open. Compare drifted holdings with new targets, charge 10 bp per dollar traded and 100 bp annual short borrow. Include opening costs, no final liquidation. Stress costs at 0, 25 and 50 bp. Use identical rules across methods.
- Predict the actual open-to-open holding return. Compare Elastic Net, LightGBM regression, LambdaRank grouped by decision date, LSTM and causal TCN regression, and median quantile regression. Fit 10th and 90th quantiles to measure interval coverage. Compare raw and calibrated LightGBM direction probabilities with a training-prior reference. Ensemble the five point/ranking models and calibrated classifier with equal rank weights.
- Report cross-sectional rank IC, turnover, growth, risk and paired uncertainty. Use circular bootstrap blocks of four five-session observations and 5,000 draws. Apply Holm adjustment to two-sided centered bootstrap tests across all ML versus both conventional rules. No test-period tuning.
- Pairs trading, risk optimisation and volatility targeting answer different exposure questions and stay outside the primary stock-selection race. The long-short basket is dollar neutral at rebalance, not beta neutral.

## Findings on the fixed December 2026 snapshot

From 3 January 2024 through 15 December 2026, 148 consecutive five-session intervals gave these results. Returns compound from the first entry. Sharpe uses 50.4 holding intervals per year, sample volatility and zero cash yield. Drawdown is measured at interval ends.

| Method | Net return | Sharpe | Max drawdown | Mean rank IC |
|---|---:|---:|---:|---:|
| Equal-rank ensemble | +35.93% | 0.70 | −20.78% | 0.063 |
| TCN | +35.16% | 0.69 | −22.55% | 0.012 |
| LightGBM regression | +32.56% | 0.63 | −25.63% | 0.055 |
| Elastic Net | +30.61% | 0.56 | −25.62% | 0.054 |
| LambdaRank | +22.33% | 0.50 | −27.67% | 0.056 |
| Five-day reversal | +22.10% | 0.48 | −23.32% | 0.041 |
| LSTM | −1.83% | 0.04 | −22.57% | 0.029 |
| Median regression | −3.30% | 0.02 | −27.56% | 0.057 |
| Raw direction classifier | −7.52% | −0.07 | −22.44% | 0.028 |
| Momentum | −12.34% | −0.15 | −35.84% | 0.005 |
| Calibrated direction classifier | −18.20% | −0.31 | −33.92% | 0.001 |

The ensemble led on this sample. The annualised mean spread versus momentum was +14.67 percentage points (95% interval −13.98 to +44.60, unadjusted p = 0.318). Versus reversal it was +3.66 points (−23.43 to +30.27, p = 0.797). Both Holm-adjusted p-values were 1.00. None of the 18 comparisons cleared 5% after adjustment. A difference between compounded totals is not the annualised mean spread.

At 25 bp the ensemble gained roughly 8.6%. At 50 bp it lost 25.4%, slightly worse than momentum. The cost sensitivity is relevant because seven large-cap names are a narrow, retrospectively chosen universe. These scenarios do not estimate actual execution costs.

Calibration improved Brier score only in 2026. The 10th–90th percentile intervals covered roughly 77% each year, below the 80% target. Rank IC and realised portfolio returns can diverge because IC weights the entire ordering, while the strategy trades the extremes and incurs turnover costs.

## Reproduce

Use Python 3.12, the web requirements and PyTorch. Run the following from the repository root after collecting adjusted histories. Use the same raw histories to replicate the dated snapshot. New downloads can contain revisions. The web UI reads a frozen aggregate artifact so serving the site requires no training or PyTorch installation.

```bash
uv pip install -r requirements-web.txt torch==2.16.0
.venv/bin/python -m src.investigation
cd web && npm run build
```

Each yearly fit pools the seven stocks by date. Targets span the next open through the open five sessions later. Training uses daily overlapping targets resolved strictly before each fold. Only the evaluation trades are disjoint. The classifier fits through the year before calibration and a multinomial logistic mapping fits on the preceding year's resolved scores. The two neural models use 31-session windows, 16 hidden units, four fixed epochs, Adam and smooth L1 loss. Their single seed is a limitation. The ensemble averages cross-sectional ranks without test-based weights. The 80% intervals use sorted LightGBM quantile predictions. No result here establishes future profitability.
