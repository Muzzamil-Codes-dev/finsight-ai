# 04 · Verification and research roadmap
Build the UI, check both themes and keyboard navigation, run Python regression tests and record reproducible commands. Explain the gap between classification and profitability.

## Follow-up experiments
Freeze a fresh holdout before model selection. Compare price-only, SPY and tuned variants across walk-forward folds. Estimate paired uncertainty using contiguous date blocks. Only expand to ranking after obtaining a point-in-time universe with delistings. Compare net returns, turnover and risk against a matched benchmark. Add timestamped sentiment last and measure its incremental contribution.

## Local verification
Seven Python tests passed with Python 3.12. Vite built the dashboard. Chrome passed the comparison, keyboard, persistence and overflow checks at 320, 375, 768 and 1440 px for both the preview server and standalone file. See README for commands. No retraining, historical performance reproduction or live Streamlit session was included in these checks.
