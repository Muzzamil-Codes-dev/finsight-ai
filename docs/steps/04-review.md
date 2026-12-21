# 04 · Verification and research roadmap
Build the UI, check both themes and keyboard navigation, run Python regression tests and record reproducible commands. Explain the gap between classification and profitability.

## Follow-up experiments
Freeze a fresh holdout before model selection. Compare price-only, SPY and tuned variants across walk-forward folds. Estimate paired uncertainty using contiguous date blocks. Only expand to ranking after obtaining a point-in-time universe with delistings. Compare net returns, turnover and risk against a matched benchmark. Add timestamped sentiment last and measure its incremental contribution.

## Local verification

The production build passed strict TypeScript checking. All 22 Python tests passed. Chrome tested all ten views at 320, 390, 768, 900, 1100 and 1440 px, theme persistence, keyboard selection, CSV export, saved simulations and local text analysis. The macOS launcher served the final project from a directory containing spaces. Docker Compose configuration was validated but an image build requires a running Docker daemon.

To reproduce the README table after training, run the following from the repository root.

```python
import json
from pathlib import Path
from statistics import mean

stocks = json.loads(Path("results/workspace.json").read_text())
for model in next(iter(stocks.values()))["models"]:
    rows = [stock["models"][model] for stock in stocks.values()]
    print(model, {metric: round(mean(row[metric] for row in rows), 4)
                  for metric in ("f1", "brier", "priorBrier")})
```
