# FinSight AI — Build Roadmap

**Project:** Multi-Modal Deep Learning System for Stock Movement Prediction and Financial Document Intelligence

**Prediction task:** Classify whether a stock will go **UP** (future return > +1%), **DOWN** (< −1%), or **SIDEWAYS** (between) over the next 1–5 trading days.

**Research question:** Can combining financial sentiment and technical indicators with deep learning models improve short-term stock movement prediction compared with price-only models?

**Tickers:** AAPL, MSFT, NVDA, TSLA, JPM, BCS (Barclays NYSE ADR — available on yfinance)

---

## Architecture

```
finsight-ai/
├── README.md                  # Recruiter-facing project overview
├── ROADMAP.md                 # This file — build progress tracker
├── requirements.txt           # Pinned dependencies (torch==2.6.0 on this PC — see notes)
├── Dockerfile                 # Containerised app
├── .gitignore
├── .github/
│   └── workflows/ci.yml       # Lint + tests on push
├── config/
│   └── config.yaml            # Tickers, dates, horizons, thresholds, model hyperparams
├── data/
│   ├── raw/                   # Per-ticker OHLCV CSVs from yfinance
│   ├── processed/             # Feature matrices with labels
│   └── documents/             # 10-Ks / earnings transcripts for RAG
├── models/                    # Saved weights, scalers, encoders (gitignored)
├── results/                   # Metrics JSON, comparison tables, plots, backtest curves
├── src/
│   ├── config.py              # Loads config.yaml into a typed config object
│   ├── data/
│   │   ├── collect.py         # Download OHLCV via yfinance, save to data/raw
│   │   └── features.py        # Technical indicators + UP/DOWN/SIDEWAYS labels
│   ├── models/
│   │   ├── baselines.py       # Logistic Regression, Random Forest, LightGBM
│   │   ├── datasets.py        # Sliding-window PyTorch Dataset (no leakage)
│   │   ├── lstm.py            # LSTM classifier
│   │   ├── gru.py             # GRU classifier
│   │   ├── transformer.py     # Encoder-only Transformer classifier
│   │   └── train_dl.py        # Shared training loop: early stopping, checkpointing
│   ├── sentiment/
│   │   └── finbert.py         # FinBERT headline scoring → daily sentiment features
│   ├── rag/
│   │   ├── ingest.py          # Chunk + embed documents into a local vector store
│   │   └── qa.py              # Retrieve relevant chunks + answer questions
│   ├── evaluation/
│   │   ├── evaluate.py        # Metrics, confusion matrices, model comparison table
│   │   └── explain.py         # SHAP / feature importance
│   └── backtest/
│       └── backtest.py        # Signal strategy vs buy-and-hold, with transaction costs
├── app/
│   └── streamlit_app.py       # Dashboard: predictions, charts, sentiment, doc Q&A
├── tests/                     # Pytest unit tests (labels, features, splits)
└── docs/
    ├── model_card.md
    └── final_report.md
```

## Key design decisions

- **Time-based splits, never random:** train → validation → test in chronological order (e.g. train ≤ 2022, val = 2023, test = 2024→). Scalers fit on train only, applied to val/test.
- **No leakage:** all features use only past data; labels use only future returns; sliding windows never cross the split boundary.
- **Class imbalance:** with a ±1% threshold, SIDEWAYS dominates at short horizons for low-volatility tickers (JPM, BCS). Handle with class weights and report macro-F1, not just accuracy.
- **Sentiment:** FinBERT (ProsusAI/finbert) scores news headlines; aggregated to daily features (mean sentiment, news volume). Cached sample headlines included so the pipeline is reproducible without a paid news API.
- **RAG:** sentence-transformers embeddings + ChromaDB local vector store; extractive/local answering by default so no API key is required (optional Claude API hook).
- **Evaluation:** accuracy, precision, recall, F1 (per-class + macro), confusion matrix, directional accuracy; MAE/RMSE/MAPE for the return-regression variant.
- **Backtest:** long-on-UP / flat-otherwise strategy vs buy-and-hold, including simple transaction costs.
- **Disclaimer everywhere:** this is an educational project, not financial advice.

## Local environment notes (this PC)

- Use venv `.venv-ml` conventions from the other ML projects, or a fresh `.venv` in this repo.
- **Pin `torch==2.6.0`** — newer torch wheels fail with WinError 1114 on this machine.

---

## Build steps

- [x] **1. Repo folder structure** — all folders, `__init__.py` files, `.gitignore`, `config/config.yaml`, `src/config.py`
- [x] **2. Data collection** — `src/data/collect.py` (yfinance OHLCV → `data/raw/`)
- [x] **3. Feature engineering** — `src/data/features.py` (indicators: SMA, EMA, RSI, MACD, Bollinger, ATR, returns, volatility, volume features + 3-class labels)
- [x] **4. Baseline models** — `src/models/baselines.py` (LogReg, Random Forest, LightGBM) + time-based split + saved metrics
- [x] **5. LSTM model** — `src/models/datasets.py`, `src/models/lstm.py`, `src/models/train_dl.py`
- [x] **6. GRU model** — `src/models/gru.py` (reuses training loop)
- [x] **7. Transformer model** — `src/models/transformer.py` (positional encoding, encoder blocks)
- [x] **8. Sentiment analysis** — `src/sentiment/finbert.py` (FinBERT scoring + daily aggregation + merge into features)
- [x] **9. RAG document Q&A** — `src/rag/ingest.py`, `src/rag/qa.py`
- [x] **10. Evaluation & comparison** — `src/evaluation/evaluate.py` + `explain.py` (SHAP)
- [x] **11. Backtesting** — `src/backtest/backtest.py` (strategy vs buy-and-hold)
- [x] **12. Streamlit app** — `app/streamlit_app.py`
- [x] **13. README.md** — recruiter-friendly project page
- [x] **14. model_card.md**
- [x] **15. final_report.md**
- [x] **16. requirements.txt** (finalised pins)
- [x] **17. Dockerfile**
- [x] **18. GitHub Actions workflow** — `.github/workflows/ci.yml`

**Progress log:**
- 2026-06-12 — Project created, roadmap written. Next: Step 1.
- 2026-06-12 — Step 1 done: full folder skeleton, `config/config.yaml`, `src/config.py` (verified loading), `.gitignore`, git initialized. Next: Step 2 (data collection).
- 2026-06-12 — Step 2 done: `src/data/collect.py` ran successfully — 2877 rows per ticker (2015-01-02 → 2026-06-11) for all 6 tickers in `data/raw/`. `load_raw()` round-trip verified. yfinance 1.4.1 installed in `.venv-ml`. Next: Step 3 (feature engineering).
- 2026-06-12 — Step 3 done: `src/data/features.py` built 21 features + labels for all 6 tickers (2823 rows each) → `data/processed/` incl. pooled `all_tickers.csv`. 5 unit tests in `tests/test_features.py` pass (thresholds, future-return math, no look-ahead, sanity ranges). Label dist at 5d/±1%: UP 43–52%, DOWN 29–41%, SIDEWAYS 12–27% — class weights needed. Next: Step 4 (baseline models).
- 2026-06-12 — Step 4 done: `src/models/baselines.py` + shared `src/models/common.py` (time_split) + `src/evaluation/metrics.py`. 18 models trained (1965/250/608 split rows), saved to `models/`; metrics in `results/baseline_metrics.json` + `baseline_comparison.csv`. Test macro-F1 ~0.30–0.39 vs naive always-UP ~0.20–0.23 — baselines beat naive but signal is weak (expected). Best: RF on AAPL 0.387, LGBM on BCS 0.373. Next: Step 5 (LSTM: datasets.py + lstm.py + train_dl.py).
- 2026-06-12 — Step 5 done: torch 2.6.0+cpu installed OK (no DLL error). `src/models/datasets.py` (sliding windows, split by label date, train-only scaler), `src/models/train_dl.py` (shared loop: seeds, class-weighted CE, Adam, early stop on val macro-F1), `src/models/lstm.py`. 6 LSTMs trained (1936/250/608 sequences, seq_len 30), saved as `models/{ticker}_lstm.pt`; metrics in `results/dl_metrics.json`. Test macro-F1: AAPL .391, MSFT .367, BCS .358, NVDA .317, JPM .318, TSLA .288 — beats best baseline on AAPL/MSFT, loses on NVDA/TSLA/JPM/BCS. Next: Step 6 (GRU, reuses train_dl).
- 2026-06-12 — Step 6 done: `src/models/gru.py` trained for all 6 tickers via shared loop, saved as `models/{ticker}_gru.pt`, metrics merged into `dl_metrics.json`. Test macro-F1: AAPL .347, MSFT .310, NVDA .289, TSLA .306, JPM .343, BCS .328 — beats LSTM on TSLA/JPM only; big val→test drops (e.g. TSLA .436→.306) show 250-row val set is noisy. Next: Step 7 (Transformer).
- 2026-06-12 — Step 7 done: `src/models/transformer.py` (linear proj → sinusoidal pos-enc → encoder → mean-pool → head) trained for all 6 tickers via shared loop, saved `models/{ticker}_transformer.pt`, metrics merged. Test macro-F1: AAPL .321, MSFT .331, NVDA .300, TSLA .333, JPM .373, BCS .361 — best DL model on TSLA/JPM/BCS, most consistent across tickers. Price-only model family now complete (3 baselines + LSTM/GRU/Transformer). No single winner: LGBM/RF lead 3 tickers, LSTM 2, Transformer ties JPM. Next: Step 8 (FinBERT sentiment).
- 2026-06-12 — Step 8 done: `src/sentiment/finbert.py` — real FinBERT (ProsusAI/finbert, ~400MB, cached) scoring + daily aggregation + leakage-safe merge. transformers 4.57.6 installed. 6 daily sentiment features (sent_score, pos/neg ratio, news_count, 5d rolling) merged → `data/processed/{ticker}_sentiment.csv` (34 cols). HONESTY: FinBERT scoring/aggregation/merge are real & production-shaped, but historical headlines are a reproducible SAMPLE (no free dated archive to 2015); deliberately uncorrelated w/ returns so no fake signal. Swap `load_headlines()` for NewsAPI/Finnhub in prod, or drop CSV at `data/documents/news/{ticker}.csv`. Demo: "beats earnings" → +0.61. Next: Step 9 (RAG doc Q&A).
- 2026-06-12 — Step 9 done: `src/rag/ingest.py` + `src/rag/qa.py`. sentence-transformers 5.5.1 (all-MiniLM-L6-v2, ~90MB) + bundled `data/documents/SAMPLE_10K_AAPL.txt`. GOTCHA: chromadb 1.5.9 segfaults (0xC0000005) on `add()` on this PC even minimal/in-memory — Rust bindings broken on Windows, same pattern as torch DLL issue. Replaced with pure-numpy `VectorStore` (cosine sim, .npz+.json persist, same add/query/count API). Ingest=9 chunks; retrieval verified on 2 questions (supply-chain risks, Services revenue/margin) — correct passages surfaced. qa.py: local extractive default (no key) + optional `--mode claude` (ANTHROPIC_API_KEY, claude-opus-4-8). Next: Step 10 (evaluation & comparison + SHAP).
- 2026-06-12 — Step 10 done: `src/evaluation/evaluate.py` (pooled comparison table + bar chart, sentiment ablation, confusion-matrix grid) + `explain.py` (SHAP on LightGBM). matplotlib 3.10.9 + shap 0.52.0. Mean test macro-F1 by model: lightgbm .344, RF .342, lstm .340, transformer .336, gru .320, logreg .318 — all clustered ~0.33 (near random), no clear winner. RESEARCH QUESTION: sentiment ablation mean delta +0.002 macro-F1 (helped 11/18 combos) → no systematic gain on the SAMPLE feed (honest, expected). SHAP: volatility (vol_20d/atr_14/bb_width) + momentum (macd/returns) dominate every ticker — sensible. Artifacts in results/: model_comparison.csv/png, sentiment_ablation.csv, confusion_matrices.png, shap_importance_{ticker}.csv/png. Next: Step 11 (backtesting).
- 2026-06-12 — Step 11 done: `src/backtest/backtest.py` — long_flat/long_short strategy on saved baseline preds, transaction costs (0.1%), vs buy-and-hold, equity-curve grid. HONEST RESULT: strategy beat buy-and-hold on 0/6 tickers (test 2024→2026 bull market); mean strat Sharpe 0.63 vs B&H 1.13. Sitting flat misses upside + ~150-190 trades/ticker bleed costs. Nuance: BCS strat Sharpe 2.07 ≈ B&H 2.07 with smaller drawdown (-13.7%). Artifacts: backtest_summary.csv, backtest_details.json, backtest_equity.png. Next: Step 12 (Streamlit app).
- 2026-06-12 — Step 12 done: `app/streamlit_app.py` — streamlit 1.58.0. 5 tabs (Prediction/Sentiment/Models/Backtest/Document Q&A), reads cached artifacts only (no retraining), st.cache_data/cache_resource, adds project root to sys.path for `src` imports. Sidebar ticker+model select, not-financial-advice disclaimer. Verified: live predict path works (AAPL→UP 51%), boots headless on :8520, HTTP 200, /health ok, no tracebacks. Run: `streamlit run app/streamlit_app.py`. Next: Step 13 (README.md).
- 2026-06-12 — Steps 13-18 done (all remaining): `README.md` (recruiter-facing, real results tables, honest limitations), `docs/model_card.md`, `docs/final_report.md`, `requirements.txt` (pinned to verified versions incl. torch==2.6.0), `Dockerfile` (python:3.11-slim + Streamlit, CPU torch index, healthcheck), `.github/workflows/ci.yml` (ruff lint E9/F + pytest, light deps only). Verified: CI YAML parses, ran CI steps locally → ruff "All checks passed", pytest 5/5. Fixed F821 in explain.py (moved pandas import to module level). Docker NOT built (docker not installed on this PC) — Dockerfile unverified by build but uses verified pins. PROJECT COMPLETE: 18/18 steps.
