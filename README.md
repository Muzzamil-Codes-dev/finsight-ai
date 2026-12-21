# FinSight · Can ML outperform conventional strategies on the Magnificent Seven?

FinSight asks two separate questions about a five-session stock forecast. How well does it classify the move? What would an investor have earned by trading the signal at the next open after costs?

The research terminal uses **React, TypeScript, Tailwind CSS, TradingView Lightweight Charts and FastAPI**. It runs locally. No broker, API key or hosted model is required.

## Main study

Open **Experiments** to compare nine ML approaches with momentum and five-day reversal under the same next-open, five-session trading rules. At 10 bp per traded dollar, the ensemble returned +35.93%, reversal +22.10% and momentum −12.34% across 148 periods. Neither paired interval excluded zero. The evidence is inconclusive.

[Protocol, full results and reproducibility](docs/investigation.md) · [Research pipeline](src/investigation.py) · [Frozen results](web/study.json)

The main study uses pooled open-to-open forecasts and remains fixed when the dashboard refreshes. The separate daily simulator and stock-level classifiers below have different targets and trading frequencies.

## What did the stock-level classifiers learn?

Across the seven stocks, LightGBM had the highest mean macro F1. All three models had worse probability forecasts than simply predicting each stock's training class frequencies. This matters when a strategy uses a probability threshold to decide whether to trade.

| Model | Mean macro F1 ↑ | Mean multiclass Brier ↓ |
| --- | ---: | ---: |
| Random forest | 0.3276 | 0.6657 |
| LightGBM | 0.3284 | 0.8074 |
| Logistic regression | 0.3124 | 0.6715 |
| Training class frequencies | — | 0.6298 |

The snapshot uses completed sessions through 18 December 2026. Scores cover 740 resolved forecasts per stock beginning in January 2024. Each stock has equal weight. The Brier score sums squared probability errors across three classes and averages over sessions. The prior is estimated anew before each yearly fold. These differences are descriptive. No pairwise significance test was applied.

## Start on macOS

Use Node 22.12+ with npm, uv or Python 3.12, and Homebrew libomp for LightGBM. Double-click **Start FinSight.command** in Finder, or run these commands from the repository.

```bash
"./Start FinSight.command"
# To replace the cached snapshot with fresh prices and refit all models
"./Start FinSight.command" --refresh
```

On first launch the script installs dependencies, builds the frontend, downloads adjusted daily bars via yfinance and trains the research snapshot. Keep the Terminal window open. The local URL defaults to http://127.0.0.1:8000 and the script chooses a free port if needed. Stop it with Control-C. Use `--prepare-only` to build without serving, or `--no-browser` to leave the browser closed.

## Explore the evidence

1. Select a stock and a model on **Overview**. Compare daily bars and moving averages in **Markets**. Export the selected window.
2. Inspect **Signals** for class probabilities and recent resolved forecasts. The last five predictions are pending until their horizon closes.
3. Check **Model lab** for annual folds, confusion counts, reliability, regime performance and the training-prior baseline. Compare **Features** across forecast horizons. **Experiments** compares walk-forward results across the same seven stocks.
4. In **Backtest**, adjust turnover costs, short borrow, threshold and period. Switch between single-stock and ranked strategies. Save runs in this browser or download the full daily equity and weight series as CSV.
5. Review **Risk** for drawdowns, downside tails, exposures and a paired block-bootstrap interval. **Sentiment** scores pasted text with VADER. **Documents** retrieves local passages with TF-IDF. The bundled Apple report is fictional. Text scores never enter the price forecasts.

## Research design

AAPL, MSFT, NVDA, TSLA, AMZN, META and GOOGL form a fixed teaching universe. The data pipeline excludes partial US sessions. The default target is a close-to-close return over five trading sessions above +1%, below −1% or in between. Each January from 2024 onwards the app fits per-stock logistic regression, random forest and LightGBM using only training labels already resolved before the first test session. Every scaler fits on that fold's training set. The terminal evaluates all resolved predictions. Raw probabilities are uncalibrated.

For trading, each day's close signal sets a target at the next open. The simulation earns the next open-to-open return, rebalances drifted holdings, charges proportional fees including entry, and marks open positions at the end. The ranked strategy goes long the two highest and short the two lowest up-minus-down scores and compares against an equal-weight basket. Its long benchmark has different market exposure. Neither strategy models impact, short availability, margin calls or cash yield. The benchmark and strategy share dates and fee assumptions.

The fixed seven-stock sample is exposed to selection and survivorship bias. Revised adjusted histories are not a point-in-time securities master. The 95% block-bootstrap interval measures sampling uncertainty in mean excess returns, without correcting for strategy selection. The historical evaluation period has been inspected repeatedly. Treat it as exploratory. This is an educational application, not investment advice.

## Development

```bash
"./Start FinSight.command" --prepare-only
source .venv/bin/activate
python -m uvicorn src.api:app --reload
# In a second terminal, run the frontend with API proxy
cd web
npm run dev
```

With a production server running, use `cd web && npm test` for browser tests with Google Chrome. Set `APP_URL` to override the base URL. Run `npm run build` to type-check and compile. FastAPI exposes local endpoint documentation at `/docs`.

```bash
uv pip install pytest httpx matplotlib ruff
.venv/bin/python -m pytest -q
.venv/bin/ruff check --select E9,F63,F7,F82 src tests
```

Alternatively run `docker compose up --build` for a loopback-only service with named volumes. Refresh the volumes with `docker compose run --rm finsight --refresh --prepare-only`.

## Python research modules

The local app reads `results/workspace.json`, produced by `python -m src.research` from `data/raw/*.csv`. Price files, generated models, local documents and secrets are excluded from Git. To reproduce the separate classic CLI pipeline, install `requirements.txt`, then run `python -m src.data.collect`, `python -m src.data.features`, and `python -m src.models.baselines` in order. Optional PyTorch sequence models, SHAP, FinBERT and embedding-based document retrieval remain under `src/`. Their earlier results use different evaluation assumptions. Do not compare their historical numbers directly with current walk-forward results.

[Implementation notes](AGENTS.md) · [Research roadmap](ROADMAP.md) · [Historical report](docs/final_report.md)

## Strategy research

Open **Strategies** and pick a method. The first 252 snapshot sessions are reserved for estimation. The strategy and long-only benchmark trade on identical open-to-open intervals. The **Positions** tab steps through decisions and allocations. **Robustness** compares four turnover costs and estimates a paired block interval. The interval excludes model selection uncertainty.

- Pairs uses a frozen log-price regression, an Engle–Granger diagnostic and spread z-score thresholds. Even failed diagnostics remain inspectable.
- Long-only minimum variance and risk parity use formation-period covariance and daily target rebalancing.
- Momentum skips the latest 21 sessions. Reversal ranks negative five-session returns. The blend averages model and momentum ranks on the seven ML assets.
- GARCH targets volatility without leverage. A two-state Gaussian HMM uses forward filtering only to switch between a stock and cash.

The strategy and ML universes both use the Magnificent Seven. These are selected survivors. For momentum, reversal and the blend, optional `data/raw/membership.csv` contains a Date column followed by ticker columns with 0/1 eligibility at each effective close. Use trading dates, include the first session, and maintain at least four active names. Values carry forward. This is a membership filter on aligned histories, not a delisted securities database. No historical constituent data is bundled.

## Optional personal library

Registration, watchlists, notes and reports are enabled. Guest mode remains available. Users with older accounts can verify an address after signing in. Only verified addresses can receive resets. Passwords require 12–128 characters including upper and lower case, a number and a symbol.

Without SMTP, messages are written to local files under `results/outbox/`. Open the newest .eml on this Mac to find the eight-digit code. This preview mode cannot prove ownership of an email address and is only suitable for local testing. Codes expire after ten minutes or five invalid attempts. A password reset invalidates existing sessions.

For real email, copy .env.example to .env at the repository root, fill in the provider settings locally and restart FinSight. The server uses implicit TLS on port 465 or STARTTLS on port 587. Never commit .env or expose the outbox. Configure a mail provider before public deployment.

Open **Library → Register** to create a local username and password. Choose your watchlist, enter a research question and save a named workspace. Each save creates a new version. The latest loads when you sign in. Restore older versions through Library.

In Backtest, Risk or Strategies, choose **Save report**. The server recomputes the chosen settings against its current snapshot and stores that result. In Library, view, print or share it. Anyone with the link and network access to this server can read the saved settings and results until you revoke the link or delete the report. Revocation cannot retract downloaded copies. Localhost URLs only work on this computer.

SQLite stores account data in the ignored file `results/private.sqlite3`. Protect the file and backups as private data. Passwords are scrypt-hashed, sessions expire after seven days and guest runs remain browser-local. Use separate browser profiles on a shared computer. This local release does not include public hosting or managed backups. Before public deployment, configure HTTPS, trusted hosts and proxy headers, access controls, monitoring and backup policies.
