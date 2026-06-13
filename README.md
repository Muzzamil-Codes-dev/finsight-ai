# FinSight AI 📈

**A Multi-Modal Deep Learning System for Stock Movement Prediction and Financial Document Intelligence**

FinSight AI predicts whether a stock will move **UP**, **DOWN**, or **SIDEWAYS** over the next few trading days by combining four signal sources — price action, technical indicators, financial-news sentiment (FinBERT), and retrieval over company filings — and benchmarks classical ML against deep learning under a rigorous, leakage-free, time-based evaluation.

> ⚠️ **Educational project — not financial advice.** Short-term markets are noisy and largely unpredictable. This repository demonstrates ML engineering, not a profitable trading system. See [Limitations](#limitations).

---

## Table of contents
- [Project overview](#project-overview)
- [Business problem](#business-problem)
- [Research question](#research-question)
- [Key results](#key-results)
- [Features](#features)
- [Tech stack](#tech-stack)
- [Folder structure](#folder-structure)
- [How to run](#how-to-run)
- [Screenshots](#screenshots)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

---

## Project overview

FinSight AI is built as a **real ML product**, not a single notebook: modular Python packages, a single config file, reproducible experiments, unit tests, a Streamlit dashboard, Docker, and CI.

**Prediction task.** For each ticker, using only information available on day *t*, predict the direction of the return over the next **5 trading days**:

| Label | Rule |
|-------|------|
| **UP** | future 5-day return > **+1%** |
| **DOWN** | future 5-day return < **−1%** |
| **SIDEWAYS** | between −1% and +1% |

**Tickers:** AAPL, MSFT, NVDA, TSLA, JPM, BCS (Barclays NYSE ADR) — ~11 years of daily data each (2015 → 2026).

---

## Business problem

Active investors and trading desks want an early, probabilistic read on short-term direction to size positions and manage risk. The hard part isn't building a model — it's building one **honestly**: avoiding look-ahead bias, respecting the arrow of time, and proving whether any apparent "edge" survives transaction costs. FinSight AI is structured around exactly those disciplines, so the result is trustworthy whether the answer is flattering or not.

---

## Research question

> **Can combining financial sentiment and technical indicators with deep learning models improve short-term stock movement prediction compared with price-only models?**

This is tested directly via a **controlled ablation** (same models, same time split, price-only vs price+sentiment features) in `src/evaluation/evaluate.py`.

---

## Key results

All metrics are on the **held-out test period (2024 → mid-2026)**, which the models never saw during training or validation. Headline metric is **macro-F1** (not accuracy), because the classes are imbalanced (UP dominates a bull market).

**Model comparison — mean test macro-F1 across all six tickers:**

| Model | Mean macro-F1 |
|-------|:---:|
| LightGBM | **0.344** |
| Random Forest | 0.342 |
| LSTM | 0.340 |
| Transformer | 0.336 |
| GRU | 0.320 |
| Logistic Regression | 0.318 |
| *random baseline* | *0.333* |

**What we learned (the honest version):**
- **No model has a decisive edge.** All six cluster just above random — 5-day direction is close to a coin flip. Deep models (LSTM/Transformer) win on some tickers (AAPL, MSFT, TSLA, JPM); gradient boosting wins on others (NVDA, BCS).
- **Research question — sentiment ablation:** adding sample-feed sentiment changed macro-F1 by only **+0.002 on average** (helped 11/18 ticker-model combos). On a *non-leaking sample* news feed there is no systematic gain; the experiment becomes meaningful with a real dated news API (MSFT did improve +0.03–0.04 across all models — a hint worth following up).
- **Backtest reality check:** a long-on-UP strategy (with 0.1% costs) **beat buy-and-hold on 0/6 tickers** during the test bull market — mean Sharpe **0.63 vs 1.13**. A classification metric above random does **not** equal a tradeable edge. (BCS matched buy-and-hold's Sharpe of 2.07 with a smaller drawdown — the one risk-adjusted bright spot.)
- **Explainability (SHAP):** every ticker's model leans on **volatility** (`vol_20d`, `atr_14`, Bollinger width) and **momentum** (MACD, multi-day returns) — sensible signals, not artifacts.

> Honest negative results are a feature here, not a bug: they demonstrate correct methodology. A repo claiming to "beat the market" with a 0.34-F1 model would be a red flag to anyone who knows finance.

---

## Improvement attempts (v2 series)

To stress-test the v1 results, two further model variants were trained and reported alongside the originals.

**v2 — pooled training with wider labels.** Single LightGBM trained on all six tickers concatenated (with `ticker_id` as a feature) with extra features (Stochastic %K/%D, OBV, return skew/kurtosis), broad-market context (SPY return / volatility), wider labels (±2% / 10-day), and TimeSeriesSplit hyperparameter tuning. **Result: lost on all 6 tickers.** Mean test macro-F1 dropped from 0.344 → **0.325**. Diagnosis: pooling averaged out per-ticker dynamics, and the wider/longer label band made the bull-market test period *less* separable, not more.

**v2.1 — per-ticker tuning with v1 labels and v2 features.** Stripped the changes that hurt (pooling, wider labels); kept extra features + SPY context + per-ticker LightGBM hyperparameter tuning. **Result: a tie.** Mean test macro-F1 0.344 → **0.346** (+0.002). But the per-ticker pattern is informative:

| Ticker | v1 | v2.1 | Delta | Sector |
|--------|:---:|:---:|:---:|---|
| **MSFT** | 0.326 | **0.348** | **+0.022** | Tech |
| **TSLA** | 0.300 | **0.327** | **+0.027** | Auto/Tech |
| AAPL | 0.359 | 0.347 | −0.012 | Tech |
| NVDA | 0.361 | 0.356 | −0.005 | Tech |
| BCS  | 0.373 | 0.364 | −0.008 | Bank |
| JPM  | 0.347 | 0.333 | −0.014 | Bank |

The wins are tickers tightly correlated with the S&P 500 — SPY context helped. The biggest losses are banks (BCS, JPM), whose returns are driven by interest rates rather than the broad equity market.

**Conclusion of the v2 series.** Macro-F1 will not break ~0.35 on this universe from price + broad-market features alone. The signal is genuinely exhausted at the 3-class daily-direction task. Real gains require fundamentally different data: **sector-specific context** (XLF for banks, QQQ for tech — strongly suggested by the v2.1 sector pattern), **real dated news headlines** (paid feed), **fundamentals** (earnings, multiples), or **intraday data**. Documenting what doesn't work is part of the engineering — a model claiming 0.50 macro-F1 on this setup would not survive scrutiny.

Reproduce: `python -m src.models.v2 --mode v2` or `--mode v21`. Artifacts: [results/v2_vs_v1.csv](results/v2_vs_v1.csv), [results/v21_vs_v1.csv](results/v21_vs_v1.csv), and the matching PNGs.

---

## Features

- **Data pipeline** — `yfinance` OHLCV download, split/dividend adjusted (`src/data/collect.py`).
- **Feature engineering** — 21 leakage-safe technical features: returns, rolling volatility, SMA/EMA ratios, RSI, MACD, Bollinger bands, ATR, volume features (`src/data/features.py`). All stored as *ratios* so they're stationary and comparable across tickers and time.
- **Baselines** — Logistic Regression, Random Forest, LightGBM with balanced class weights (`src/models/baselines.py`).
- **Deep learning** — LSTM, GRU, and an encoder-only Transformer over 30-day sequence windows, sharing one training loop with early stopping (`src/models/`).
- **Sentiment** — real **FinBERT** scoring of news headlines, aggregated to daily features and merged leakage-safely (`src/sentiment/finbert.py`).
- **RAG document Q&A** — chunk + embed filings (sentence-transformers) into a local numpy vector store, retrieve + answer, fully offline (optional Claude synthesis) (`src/rag/`).
- **Evaluation** — unified comparison table, the sentiment ablation, confusion matrices, and SHAP explainability (`src/evaluation/`).
- **Backtesting** — strategy vs buy-and-hold with transaction costs and equity curves (`src/backtest/`).
- **Dashboard** — 5-tab Streamlit app over all of the above (`app/streamlit_app.py`).
- **Engineering** — single YAML config, unit tests, Dockerfile, GitHub Actions CI.

---

## Tech stack

**Language:** Python 3.11
**ML / DL:** PyTorch, scikit-learn, LightGBM
**NLP:** Hugging Face Transformers (FinBERT), sentence-transformers
**Data:** pandas, NumPy, yfinance
**Explainability:** SHAP
**App / serving:** Streamlit
**Tooling:** pytest, Docker, GitHub Actions, PyYAML

---

## Folder structure

```
finsight-ai/
├── config/config.yaml          # single source of truth for every setting
├── data/
│   ├── raw/                     # OHLCV CSVs (gitignored)
│   ├── processed/               # feature matrices + labels (gitignored)
│   └── documents/               # filings for RAG (sample 10-K included)
├── models/                      # saved weights + scalers (gitignored)
├── results/                     # metrics, comparison tables, plots
├── src/
│   ├── config.py                # typed config loader
│   ├── data/{collect,features}.py
│   ├── models/{baselines,datasets,train_dl,lstm,gru,transformer,common}.py
│   ├── sentiment/finbert.py
│   ├── rag/{ingest,qa}.py
│   ├── evaluation/{evaluate,explain,metrics}.py
│   └── backtest/backtest.py
├── app/streamlit_app.py
├── tests/test_features.py
├── docs/{model_card.md,final_report.md}
├── requirements.txt
├── Dockerfile
└── .github/workflows/ci.yml
```

---

## How to run

### 1. Setup
```bash
git clone <your-repo-url> && cd finsight-ai
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build data and models (in order)
```bash
python -m src.data.collect            # download OHLCV  -> data/raw/
python -m src.data.features           # features+labels -> data/processed/
python -m src.models.baselines        # LogReg / RF / LightGBM
python -m src.models.lstm             # LSTM   (downloads torch on first install)
python -m src.models.gru              # GRU
python -m src.models.transformer      # Transformer
python -m src.sentiment.finbert       # FinBERT sentiment (downloads ~400MB once)
python -m src.rag.ingest              # embed sample filing into the vector store
```

### 3. Evaluate, explain, backtest
```bash
python -m src.evaluation.evaluate     # comparison table + ablation + confusion matrices
python -m src.evaluation.explain --all  # SHAP importance per ticker
python -m src.backtest.backtest       # strategy vs buy-and-hold
```

### 4. Launch the dashboard
```bash
streamlit run app/streamlit_app.py    # http://localhost:8501
```

> **Windows + Anaconda note:** if you have Anaconda installed, its `streamlit`
> can shadow the project venv and fail with `ModuleNotFoundError: lightgbm`.
> Launch with the venv's Python explicitly to avoid this:
> ```powershell
> & .venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
> ```

#### (Optional) Gemini answers in the Document Q&A tab
The Q&A tab runs **local extractive retrieval by default — no API key needed**.
To also get LLM-synthesised answers, add a Gemini key (free tier is fine):
```bash
echo "GEMINI_API_KEY=your_key_here" > .env     # .env is gitignored
```
Then pick **"Gemini AI answer"** in the Q&A tab, or run
`python -m src.rag.qa --question "..." --mode gemini`. A hard daily call cap
(`gemini.daily_limit` in `config/config.yaml`, default 50) protects your quota.

### 5. (Optional) Docker
```bash
docker build -t finsight-ai .
docker run -p 8501:8501 finsight-ai
```

### Run the tests
```bash
python -m pytest tests/ -v
```

---

## Screenshots

> _Placeholders — replace with your own captures (`results/*.png` are generated by the pipeline)._

| Dashboard — Prediction | Model comparison |
|---|---|
| _![prediction](docs/screenshot_prediction.png)_ | _![comparison](results/model_comparison.png)_ |

| Backtest equity curves | SHAP feature importance |
|---|---|
| _![backtest](results/backtest_equity.png)_ | _![shap](results/shap_importance_AAPL.png)_ |

---

## Limitations

- **This is not financial advice.** Nothing here should be used to make real trades.
- **Markets are near-efficient and noisy.** Short-horizon direction is close to unpredictable; our models sit just above random, as expected.
- **A metric above random ≠ profit.** The backtest shows the signal does not beat buy-and-hold after costs.
- **The historical news feed is a reproducible *sample*.** No free dated headline archive exists back to 2015, so the sentiment ablation is a methodology demonstration; FinBERT scoring itself is real. Swap in a real news API for a genuine sentiment study.
- **Single-market, daily resolution, six large-caps.** Results may not generalize to other assets, intraday horizons, or small-caps.
- **No transaction slippage / liquidity / borrow-cost modelling** in the backtest beyond a flat fee.

---

## Future improvements

- Real dated news feed (NewsAPI / Finnhub / FMP) to make the sentiment study conclusive.
- Add sentiment features to the deep models (currently the ablation covers baselines).
- Walk-forward / expanding-window cross-validation instead of a single split.
- Probability calibration + threshold tuning per ticker; position sizing by confidence.
- FastAPI inference service alongside the Streamlit app.
- Scale RAG to many real 10-Ks with FAISS and section-aware chunking.
- Hyperparameter search (Optuna) and experiment tracking (MLflow / Weights & Biases).

---

*Built as a portfolio project to demonstrate end-to-end ML engineering: data pipelines, classical + deep models, NLP, RAG, rigorous time-series evaluation, explainability, backtesting, and deployment.*
