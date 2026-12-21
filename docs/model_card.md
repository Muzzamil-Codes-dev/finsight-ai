> Historical study. These results predate label purging and the current next-open simulator. See the README for the current walk-forward methodology.

# Model Card — FinSight AI

This card documents the predictive models in FinSight AI, following the spirit of
[Model Cards for Model Reporting (Mitchell et al., 2019)](https://arxiv.org/abs/1810.03993).

---

## Model details

- **Developed by:** FinSight AI portfolio project.
- **Date:** 2026.
- **Model family:** A suite of short-term stock-movement classifiers, evaluated head-to-head:
  - **Baselines:** Logistic Regression, Random Forest, LightGBM.
  - **Deep learning:** LSTM, GRU, encoder-only Transformer (30-day sequence windows).
- **Task:** 3-class classification — **UP / DOWN / SIDEWAYS** over the next 5 trading days.
- **Per-ticker models:** one model is trained per ticker (AAPL, MSFT, NVDA, TSLA, JPM, BCS), not a single pooled model.
- **Frameworks:** scikit-learn, LightGBM, PyTorch.
- **License / use:** educational and research use only.

## Intended use

- **Intended:** demonstrating end-to-end ML methodology — feature engineering, model comparison, leakage-free time-series evaluation, explainability, and backtesting.
- **Out of scope:** real trading, investment decisions, or any use implying reliable profit. **This is not financial advice.**

## Inputs and outputs

- **Input:** 21 leakage-safe daily technical features derived from OHLCV — multi-horizon returns, rolling volatility, SMA/EMA ratios, RSI, MACD (line/signal/histogram), Bollinger %B and width, ATR, and volume features. Deep models receive a 30-day window of these; baselines receive the single most recent day. Optional: 6 daily FinBERT sentiment features.
- **Output:** a predicted class (UP/DOWN/SIDEWAYS) and class probabilities.

## Training data and split

- **Source:** Yahoo Finance daily OHLCV via `yfinance`, split/dividend adjusted, 2015-01 → 2026-06 (~2,823 labelled rows per ticker).
- **Chronological split (never random):**
  - **Train:** start → 2022-12-31
  - **Validation:** 2023 (early stopping / model selection)
  - **Test:** 2024-01 → 2026-06 (reported metrics)
- **Leakage controls:** features use only past data; labels use only future returns; the `StandardScaler` is fit on **train only**; sequence windows are assigned to a split by their **label date**; unit tests assert no look-ahead.
- **Class imbalance:** handled with balanced class weights (sklearn `class_weight="balanced"`; inverse-frequency weighted cross-entropy for the deep models).

## Performance

Test-set **macro-F1** (2024 → mid-2026), mean across six tickers:

| Model | Mean macro-F1 |
|-------|:---:|
| LightGBM | 0.344 |
| Random Forest | 0.342 |
| LSTM | 0.340 |
| Transformer | 0.336 |
| GRU | 0.320 |
| Logistic Regression | 0.318 |
| *Random / always-UP reference* | *≈0.20–0.33* |

Additional metrics computed and saved per model in `results/`: accuracy, per-class precision/recall/F1, **directional accuracy** (accuracy on days the market actually moved ±1%), and confusion matrices.

**Interpretation:** all models cluster just above the random baseline. No model is decisively best; the winner varies by ticker. The signal is weak — consistent with the near-efficiency of liquid large-cap markets at a daily horizon.

## Explainability

SHAP (TreeExplainer on LightGBM) shows the models rely on **volatility** (`vol_20d`, `atr_14`, Bollinger width) and **momentum** (MACD, multi-day returns) features across all tickers — economically sensible drivers rather than spurious ones. See `results/shap_importance_*.png`.

## Backtesting

A long-on-UP (flat otherwise) strategy with 0.1% transaction costs **did not beat buy-and-hold on any of the six tickers** over the test period (mean Sharpe 0.63 vs 1.13). Above-random classification did not translate into a tradeable edge.

## Ethical considerations and risks

- **Financial harm:** acting on these predictions could cause losses. The UI and docs carry explicit not-financial-advice disclaimers.
- **Overfitting to a regime:** the test period is largely a bull market; performance could differ in other regimes.
- **Data/label sensitivity:** the ±1% threshold and 5-day horizon strongly shape the class balance and the apparent difficulty.
- **Sentiment caveat:** the historical headline stream is a reproducible *sample* (no free dated archive to 2015); FinBERT scoring is real but the ablation is a methodology demonstration, not a conclusive sentiment study.

## Caveats and recommendations

- Use macro-F1 and the confusion matrix, not accuracy, given class imbalance.
- For any real study, replace the sample news feed with a dated news API and use walk-forward validation.
- Re-fit periodically; do not assume stationarity of the relationships.
