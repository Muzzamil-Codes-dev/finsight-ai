> Historical study. These results predate label purging and the current next-open simulator. See the README for the current walk-forward methodology.

# FinSight AI — Final Report

**A Multi-Modal Deep Learning System for Stock Movement Prediction and Financial Document Intelligence**

---

## 1. Introduction

Short-term stock-movement prediction is a classic, deceptively hard problem: liquid markets are close to efficient, so daily-horizon direction carries little predictable signal. The value of a project like this is therefore less about the headline accuracy and more about **methodological rigour** — building a pipeline that would surface a real edge if one existed, and that reports honestly when one does not.

FinSight AI predicts whether each of six stocks (AAPL, MSFT, NVDA, TSLA, JPM, BCS) will move **UP** (5-day return > +1%), **DOWN** (< −1%), or **SIDEWAYS** over the next five trading days, using price action, technical indicators, news sentiment, and document retrieval.

## 2. Research question

> Can combining financial sentiment and technical indicators with deep learning models improve short-term stock movement prediction compared with price-only models?

We answer this with a controlled ablation: identical models and time split, trained on price-only features versus price + FinBERT sentiment features.

## 3. Data

- **Source:** Yahoo Finance daily OHLCV (`yfinance`), split/dividend adjusted.
- **Span:** 2015-01-02 → 2026-06-11, **2,823 labelled rows per ticker** after feature warm-up and dropping unlabellable tail rows.
- **Documents:** an illustrative 10-K-style filing for the RAG component (real filings can be dropped in).

## 4. Methodology

### 4.1 Feature engineering
21 technical features, all expressed as **stationary ratios** (e.g. `Close/SMA − 1`, MACD ÷ price, ATR ÷ price) so they are comparable across years and tickers: multi-horizon returns, rolling volatility (5/20d), SMA/EMA ratios, RSI-14, MACD (line/signal/histogram), Bollinger %B and width, ATR-14, and two volume features.

### 4.2 Labelling
`future_return(t) = Close(t+5) / Close(t) − 1`, thresholded at ±1% into UP/DOWN/SIDEWAYS. The final five rows per ticker are unlabellable and dropped.

### 4.3 Leakage controls (the core discipline)
- **Chronological split:** train ≤ 2022, validation = 2023, test = 2024 →. Never shuffled.
- Features depend only on the past; labels only on the future.
- `StandardScaler` fit on **train only**.
- Sequence windows assigned to a split by **label date**.
- **Unit tests** (`tests/test_features.py`) assert: labels match thresholds, future-return arithmetic is exact, the final rows are unlabelled, and — critically — recomputing features on a truncated series leaves past values **bit-identical** (a direct look-ahead test).

### 4.4 Models
- **Baselines:** Logistic Regression, Random Forest, LightGBM (balanced class weights).
- **Deep learning:** LSTM, GRU, encoder-only Transformer (sinusoidal positional encoding, mean-pooled), over 30-day windows, sharing one training loop with inverse-frequency weighted cross-entropy, Adam, and **early stopping on validation macro-F1**.

### 4.5 Evaluation
Accuracy, per-class and macro precision/recall/F1, directional accuracy, confusion matrices (classification); plus a backtest and SHAP explainability. **Macro-F1 is the headline metric** because the classes are imbalanced.

## 5. Results

### 5.1 Class distribution
At a 5-day horizon and ±1% threshold the classes are imbalanced and ticker-dependent: UP dominates (43–52%) in the 2015–2026 bull market, while SIDEWAYS is the *minority* class for volatile names (TSLA 12%, NVDA 14%) because ±1% is a narrow band relative to their daily moves. This is why accuracy alone is misleading (an always-UP model scores ~0.45–0.52 accuracy but ~0.20 macro-F1).

### 5.2 Model comparison (test macro-F1)

| Ticker | LogReg | RF | LightGBM | LSTM | GRU | Transformer |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| AAPL | 0.314 | 0.387 | 0.359 | **0.391** | 0.347 | 0.321 |
| MSFT | 0.302 | 0.309 | 0.326 | **0.367** | 0.310 | 0.331 |
| NVDA | 0.321 | **0.362** | 0.361 | 0.317 | 0.289 | 0.300 |
| TSLA | 0.314 | 0.299 | 0.300 | 0.288 | 0.306 | **0.333** |
| JPM | 0.335 | 0.327 | 0.347 | 0.318 | 0.343 | **0.373** |
| BCS | 0.324 | 0.368 | **0.373** | 0.358 | 0.328 | 0.361 |
| **Mean** | 0.318 | 0.342 | **0.344** | 0.340 | 0.320 | 0.336 |

**Finding:** all six models cluster just above the random baseline (0.333). No architecture dominates — LSTM wins AAPL/MSFT, Transformer wins TSLA/JPM, tree models win NVDA/BCS. This dispersion with no clear winner is the signature of a low signal-to-noise problem.

### 5.3 Research question — sentiment ablation

Same baselines, same split, price-only vs price+sentiment:

- Sentiment improved **11/18** ticker-model combinations.
- **Mean macro-F1 delta = +0.0020** — i.e. no systematic improvement.
- **But:** MSFT improved consistently (+0.027/+0.035/+0.036 across LogReg/RF/LightGBM), and NVDA degraded consistently.

**Answer:** on this *non-leaking sample* news feed, sentiment does **not** systematically improve short-term prediction. This is the expected and honest result given the sample feed — it is deliberately uncorrelated with returns so it cannot fabricate signal. The pipeline is built so that swapping in a real dated news API turns this into a conclusive study; the MSFT result suggests where a real signal might appear.

### 5.4 Explainability (SHAP)
Across all tickers the LightGBM models are driven by **volatility** (`vol_20d`, `atr_14`, Bollinger width) and **momentum** (MACD, multi-day returns). The models rely on economically meaningful features, not artifacts — an important sanity check.

### 5.5 Backtest
A long-on-UP / flat-otherwise strategy (0.1% costs), test period:

| Ticker | Strategy return | Buy & hold | Strat Sharpe | B&H Sharpe |
|--------|:---:|:---:|:---:|:---:|
| AAPL | +21% | +71% | 0.40 | 0.91 |
| MSFT | −4% | +18% | −0.08 | 0.29 |
| NVDA | +182% | +360% | 1.41 | 1.81 |
| TSLA | −14% | +76% | −0.14 | 0.44 |
| JPM | +5% | +92% | 0.14 | 1.28 |
| BCS | +136% | +245% | 2.07 | 2.07 |

**Strategy beat buy-and-hold on 0/6 tickers** (mean Sharpe 0.63 vs 1.13). Sitting in cash misses bull-market upside, and ~150–190 trades/ticker bleed costs. The lone bright spot: BCS matched buy-and-hold's Sharpe with a smaller drawdown, i.e. competitive on a *risk-adjusted* basis. **A classification metric above random is not a tradeable edge.**

## 6. Discussion

The central, honest conclusion: **for liquid large-caps at a daily horizon, short-term direction is close to unpredictable**, and our models reflect that. This is not a failure of the pipeline — it is what a correctly-built pipeline reveals. The components that *do* work well (leakage-free evaluation, model comparison, SHAP, backtesting) are exactly the parts that make the negative result trustworthy.

The sentiment study is inconclusive **by construction** (sample feed) but the machinery is real and reusable. The RAG component works end-to-end on filings and is independent of the price-prediction difficulty.

## 6.5 Improvement attempts (v2 series)

To verify the v1 ceiling was real, two further variants were trained:

**v2 (pooled, wider labels, tuned).** Single LightGBM over all six tickers concatenated with `ticker_id` as a feature; added Stochastic %K/%D, OBV, return skew/kurtosis, SPY market-context features (return / volatility / 20-day return), wider labels (±2% / 10-day), and TimeSeriesSplit hyperparameter search. **Outcome: mean test macro-F1 dropped from 0.344 to 0.325 (lost on 6/6 tickers).** The hyperparameter search scored 0.365 on training CV folds but 0.325 on test — a clean generalization gap. Diagnosis: pooling washed out per-ticker dynamics (each ticker has different volatility and drift), and the wider label band on the bull-market test period made UP more dominant, not the classes more separable.

**v2.1 (per-ticker, v1 labels, v2 features, tuned).** Kept only the v2 changes with the cleanest rationale (extra features + SPY context + per-ticker hyperparameter tuning) and preserved v1's labels for an apples-to-apples comparison. **Outcome: a tie at 0.346 (+0.002 vs v1).** But the per-ticker pattern is the real finding: the two improvements (MSFT +0.022, TSLA +0.027) are both tickers tightly correlated with the broad market (so SPY context paid off), while the worst losses (BCS −0.008, JPM −0.014) are both banks whose returns are driven by interest rates and the yield curve, not the S&P 500.

**Takeaway.** Macro-F1 will not break ~0.35 on this universe from price + broad-market features alone. The 3-class daily-direction signal is genuinely close to exhausted in this configuration. The v2.1 sector pattern points to where real gains would come from: **sector-specific context features** (XLF for banks, QQQ for tech), **real dated news headlines** (vs the v1 sample feed), **fundamentals** (earnings, multiples), or **intraday data**. The v2 series is documented in full alongside v1 because publishing a *worked-but-unfruitful* improvement attempt is more credible than a single round of headline numbers.

Artifacts: `results/v2_vs_v1.csv`, `results/v21_vs_v1.csv`, plus matching PNGs and `v21_metrics.json` (best hyperparameters per ticker).

---

## 7. Limitations

See [README](../README.md#limitations) and the [model card](model_card.md). In brief: not financial advice; single market, daily resolution, six tickers; bull-market-dominated test period; sample news feed; simplified backtest frictions.

## 8. Future work

Real dated news API; sentiment in the deep models; walk-forward validation; probability calibration and confidence-based sizing; Optuna + MLflow; FastAPI service; FAISS-scaled RAG over many real 10-Ks.

## 9. Conclusion

FinSight AI delivers an end-to-end, reproducible, multi-modal ML system and — just as importantly — an honest account of its own limits. It demonstrates that the author can build the full stack (data → features → classical & deep models → NLP → RAG → evaluation → backtest → app → deployment) **and** reason correctly about leakage, imbalance, and the gap between a metric and a profit. The research question is answered cleanly: on a non-leaking sample feed, sentiment does not measurably improve daily-horizon prediction, and no model meaningfully beats random — results that are credible precisely because the methodology is sound.
