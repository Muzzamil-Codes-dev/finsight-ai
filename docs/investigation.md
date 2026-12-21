# Can ML beat simple rules on the Magnificent Seven?

## Protocol fixed before running this comparison

The primary comparison is an equal-rank ensemble against 12-minus-1 month momentum. Five-day reversal is the second conventional benchmark. A win requires a positive annualised arithmetic net spread with a paired 95% block interval above zero. Report the full set of alternatives even when a simpler rule wins. Prior exploration of this period and selection of current winners make this exploratory, not a fresh confirmatory test.

- Seven fixed names. Use adjusted prices from 2015, expanding annual training windows and decisions from January 2024 through the last five-session trade available. Fit scalers and models using only labels settled before each January. Separate the previous calendar year for probability calibration.
- At each fifth close rank assets, buy two and short two at 25% each on the next open. Hold to the fifth subsequent open. Compare drifted holdings with new targets, charge 10 bp per dollar traded and 100 bp annual short borrow. Include opening costs, no final liquidation. Stress costs at 0, 25 and 50 bp. Use identical rules across methods.
- Predict the actual open-to-open holding return. Compare Elastic Net, LightGBM regression, LambdaRank grouped by decision date, LSTM and causal TCN regression, and median quantile regression. Fit 10th and 90th quantiles to measure interval coverage. Compare raw and calibrated LightGBM direction probabilities with a training-prior reference. Ensemble the five point/ranking models and calibrated classifier with equal rank weights.
- Report cross-sectional rank IC, turnover, growth, risk and paired uncertainty. Use circular bootstrap blocks of four five-session observations and 5,000 draws. Apply Holm adjustment to two-sided centered bootstrap tests across all ML versus both conventional rules. No test-period tuning.
- Pairs trading, risk optimisation and volatility targeting answer different exposure questions and stay outside the primary stock-selection race. The long-short basket is dollar neutral at rebalance, not beta neutral.
