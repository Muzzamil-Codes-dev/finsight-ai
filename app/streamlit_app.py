"""FinSight AI — Streamlit dashboard.

A single interactive UI over the whole project: live movement prediction,
price/indicator charts, news sentiment, the model-comparison and backtest
results, and document Q&A over filings. It only READS pre-computed artifacts
(saved models, results/*.csv, results/*.png, the RAG store) — nothing is
retrained in the browser, so the app stays responsive.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path

# Make `src` importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import absolute_path, load_config
from src.data.collect import load_raw
from src.data.features import LABEL_NAMES, get_feature_columns, load_processed
from src.models.baselines import scale_frame
from src.models.common import time_split

RESULTS = absolute_path("results")
MODELS = absolute_path("models")
LABEL_COLORS = {"UP": "#1a9850", "DOWN": "#d73027", "SIDEWAYS": "#999999"}

st.set_page_config(page_title="FinSight AI", page_icon="📈", layout="wide")
cfg = load_config()


# ---------------------------------------------------------------------------
# Cached loaders (read-only artifacts)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_processed(ticker: str) -> pd.DataFrame:
    return load_processed(ticker)


@st.cache_data(show_spinner=False)
def get_raw(ticker: str) -> pd.DataFrame:
    return load_raw(ticker)


@st.cache_resource(show_spinner=False)
def get_model_bundle(ticker: str, model_name: str):
    model = joblib.load(MODELS / f"{ticker}_{model_name}.joblib")
    bundle = joblib.load(MODELS / f"{ticker}_scaler.joblib")
    return model, bundle["scaler"], bundle["features"]


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------------------
# Sidebar — global controls + disclaimer
# ---------------------------------------------------------------------------

st.sidebar.title("📈 FinSight AI")
st.sidebar.caption("Multi-modal short-term stock movement prediction")
ticker = st.sidebar.selectbox("Ticker", cfg.data.tickers)
model_name = st.sidebar.selectbox(
    "Model", ["lightgbm", "random_forest", "logistic_regression"]
)
st.sidebar.markdown("---")
st.sidebar.warning(
    "**Educational project — not financial advice.** Markets are noisy and "
    "largely unpredictable. Do not trade on these outputs."
)

st.title("FinSight AI Dashboard")
st.caption(
    f"Predicting whether **{ticker}** moves UP / DOWN / SIDEWAYS over the next "
    f"{cfg.labels.horizon_days} trading days (±{cfg.labels.up_threshold:.0%} threshold)."
)

tab_pred, tab_sent, tab_models, tab_backtest, tab_qa = st.tabs(
    ["🔮 Prediction", "🧠 Sentiment", "📊 Models", "💰 Backtest", "📄 Document Q&A"]
)


# ---------------------------------------------------------------------------
# Tab 1 — Prediction
# ---------------------------------------------------------------------------

with tab_pred:
    try:
        df = get_processed(ticker)
        raw = get_raw(ticker)
        model, scaler, feature_cols = get_model_bundle(ticker, model_name)

        latest = df.iloc[[-1]]
        X = scale_frame(latest, scaler, feature_cols)
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        pred_name = LABEL_NAMES[pred]

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"### Latest signal ({latest.index[-1].date()})")
            st.markdown(
                f"<h1 style='color:{LABEL_COLORS[pred_name]}'>{pred_name}</h1>",
                unsafe_allow_html=True,
            )
            for i, p in enumerate(proba):
                st.write(f"{LABEL_NAMES[i]}: {p:.1%}")
                st.progress(float(p))
        with c2:
            recent = raw.tail(180)
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.plot(recent.index, recent["Close"], label="Close", color="#222")
            ax.plot(recent.index, recent["Close"].rolling(20).mean(), label="SMA20", lw=1)
            ax.plot(recent.index, recent["Close"].rolling(50).mean(), label="SMA50", lw=1)
            ax.set_title(f"{ticker} — last 180 trading days")
            ax.legend(fontsize=8)
            st.pyplot(fig)

        st.markdown("#### Recent predictions vs actual (test period)")
        _, _, test = time_split(df, cfg)
        test_pred = model.predict(scale_frame(test, scaler, feature_cols))
        recent_tbl = pd.DataFrame(
            {
                "predicted": [LABEL_NAMES[p] for p in test_pred],
                "actual": [LABEL_NAMES[a] for a in test["label"]],
            },
            index=test.index,
        ).tail(12)
        recent_tbl["correct"] = recent_tbl["predicted"] == recent_tbl["actual"]
        st.dataframe(recent_tbl, use_container_width=True)
    except FileNotFoundError:
        st.error("Models/data missing. Run steps 2-4 (collect, features, baselines) first.")


# ---------------------------------------------------------------------------
# Tab 2 — Sentiment
# ---------------------------------------------------------------------------

with tab_sent:
    sent_path = absolute_path(cfg.data.processed_dir) / f"{ticker}_sentiment.csv"
    if sent_path.exists():
        sdf = pd.read_csv(sent_path, index_col="Date", parse_dates=True).tail(250)
        st.markdown("#### Daily news sentiment (FinBERT)")
        st.line_chart(sdf[["sent_score", "sent_score_5d"]])
        st.caption(
            "Sentiment score = mean P(positive) − P(negative) over the day's headlines. "
            "Historical headlines here are a reproducible sample; swap in a real news API "
            "for production (see src/sentiment/finbert.py)."
        )
        st.bar_chart(sdf["news_count"])
    else:
        st.info(f"No sentiment file for {ticker}. Run `python -m src.sentiment.finbert`.")

    st.markdown("#### Score a headline live")
    text = st.text_input("Enter a financial headline", "Company beats earnings expectations")
    if st.button("Analyze headline"):
        with st.spinner("Loading FinBERT and scoring…"):
            from src.sentiment.finbert import SentimentScorer

            @st.cache_resource(show_spinner=False)
            def _scorer():
                return SentimentScorer(cfg)

            res = _scorer().score_texts([text]).iloc[0]
            st.write(
                f"**positive** {res['positive']:.2f} | **negative** {res['negative']:.2f} "
                f"| **neutral** {res['neutral']:.2f} → score **{res['sentiment_score']:+.2f}**"
            )


# ---------------------------------------------------------------------------
# Tab 3 — Model comparison
# ---------------------------------------------------------------------------

with tab_models:
    comp = read_csv("model_comparison.csv")
    if comp is not None:
        st.markdown("#### Test macro-F1 by ticker and model")
        pivot = comp.pivot(index="ticker", columns="model", values="macro_f1").round(3)
        st.dataframe(pivot, use_container_width=True)
        if (RESULTS / "model_comparison.png").exists():
            st.image(str(RESULTS / "model_comparison.png"))
    else:
        st.info("Run `python -m src.evaluation.evaluate` to generate comparison results.")

    cols = st.columns(2)
    if (RESULTS / "confusion_matrices.png").exists():
        cols[0].markdown("**Confusion matrices**")
        cols[0].image(str(RESULTS / "confusion_matrices.png"))
    shap_png = RESULTS / f"shap_importance_{ticker}.png"
    if shap_png.exists():
        cols[1].markdown(f"**SHAP importance — {ticker}**")
        cols[1].image(str(shap_png))

    abl = read_csv("sentiment_ablation.csv")
    if abl is not None:
        st.markdown("#### Research question: price-only vs price+sentiment")
        st.dataframe(abl[abl["ticker"] == ticker], use_container_width=True)
        st.caption(f"Mean macro-F1 delta across all tickers: {abl['delta'].mean():+.4f}")


# ---------------------------------------------------------------------------
# Tab 4 — Backtest
# ---------------------------------------------------------------------------

with tab_backtest:
    summary = read_csv("backtest_summary.csv")
    if summary is not None:
        st.markdown("#### Strategy vs buy-and-hold (test period)")
        st.dataframe(summary, use_container_width=True)
        wins = int(summary["beats_buyhold"].sum())
        st.caption(
            f"Strategy beat buy-and-hold on {wins}/{len(summary)} tickers. "
            "Transaction costs included; no slippage modelling. Not financial advice."
        )
        if (RESULTS / "backtest_equity.png").exists():
            st.image(str(RESULTS / "backtest_equity.png"))
    else:
        st.info("Run `python -m src.backtest.backtest` to generate backtest results.")


# ---------------------------------------------------------------------------
# Tab 5 — Document Q&A (RAG)
# ---------------------------------------------------------------------------

with tab_qa:
    from src.rag import gemini as gemini_client

    st.markdown("#### Ask questions over ingested filings (10-K / earnings)")
    st.caption("Local retrieval over a vector store. Run `python -m src.rag.ingest` first.")

    qa_mode = st.radio(
        "Answer mode",
        ["Extractive (local, no API)", "Gemini AI answer"],
        horizontal=True,
        help="Extractive returns the raw passages. Gemini synthesises a grounded "
        "answer from those passages using your Gemini key (with a daily cap).",
    )
    use_gemini = qa_mode.startswith("Gemini")

    if use_gemini:
        if os.environ.get("GEMINI_API_KEY"):
            left = gemini_client.remaining_today(cfg)
            st.caption(f"🔋 Gemini calls left today: **{left} / {cfg.gemini.daily_limit}**")
        else:
            st.warning(
                "No `GEMINI_API_KEY` in `.env` — Gemini mode will fall back to "
                "extractive. Add the key to the project's `.env` file."
            )

    question = st.text_input(
        "Your question", "What are the main supply chain risks?", key="rag_q"
    )
    if st.button("Search filings"):
        from src.rag.qa import ask

        mode = "gemini" if use_gemini else "extractive"
        try:
            spinner_msg = "Asking Gemini…" if use_gemini else "Retrieving relevant passages…"
            with st.spinner(spinner_msg):
                result = ask(question, mode=mode)

            if result["mode"] == "gemini":
                st.markdown("#### 🤖 Answer")
                st.markdown(result["answer"])
                left = gemini_client.remaining_today(cfg)
                st.caption(f"🔋 Gemini calls left today: **{left} / {cfg.gemini.daily_limit}**")
                st.markdown("#### 📄 Sources")

            for i, hit in enumerate(result["hits"], 1):
                with st.expander(
                    f"[{i}] {hit['source']} — relevance {1 - hit['distance']:.2f}"
                ):
                    st.write(hit["text"])
        except gemini_client.GeminiError as exc:
            st.error(f"Gemini: {exc}")
        except SystemExit as exc:
            st.error(str(exc))
