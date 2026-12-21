import { useState } from "react";
import { CircleHelp, ArrowRight } from "lucide-react";
const guide = [
  [
    "Research design",
    "Each year, three models refit using only resolved outcomes. They predict whether the next five-session return will exceed +1%, fall below −1%, or stay between those thresholds. The overview averages scores equally across stocks.",
    "Compare signals",
    "signals",
  ],
  [
    "Price history",
    "Switch to candles for the high and low. Add a moving average to see the prevailing trend.",
    "Inspect signals",
    "signals",
  ],
  [
    "What did the model expect?",
    "Select a row to compare a forecast with what happened five sessions later. Pending means the outcome is still unknown.",
    "Check accuracy",
    "model-lab",
  ],
  [
    "Can you trust the forecast?",
    "Choose a model. Higher macro F1 means better balance across categories. Lower Brier means better probability estimates. Compare confidence with actual accuracy below.",
    "Find influential inputs",
    "features",
  ],
  [
    "What drives predictions?",
    "Sort by horizon to find strong historical associations. Model weight measures reliance, while IC measures how closely a feature ranks with later returns.",
    "Compare experiments",
    "experiments",
  ],
  [
    "What counts as outperformance?",
    "Choose a method and a benchmark. Compare net returns, then check whether the interval excludes zero and the ranking survives higher fees.",
    "See current results",
    "model-lab",
  ],
  [
    "What if you traded the signal?",
    "Replay historical decisions. Raise costs to stress performance. One basis point is 0.01% of traded value. Save a run before changing assumptions.",
    "Inspect downside",
    "risk",
  ],
  [
    "How bad were the losses?",
    "Drawdown tracks distance from a previous peak. Compare the deepest dip with the benchmark, then change the strategy.",
    "Compare returns",
    "backtest",
  ],
  [
    "How does the language sound?",
    "Paste headlines on separate lines. Negative scores suggest pessimistic wording. Language alone is not a forecast.",
    "Search filings",
    "documents",
  ],
  [
    "Where is the evidence?",
    "Ask about supply chain risks to try the fictional report. Paste your own text to search it instead.",
    "Review sentiment",
    "sentiment",
  ],
  [
    "Test an investment idea",
    "Pick a strategy and change one assumption. Open Positions to replay the decisions or Robustness to check sensitivity to trading costs.",
    "Compare ML trades",
    "backtest",
  ],
];
export function Guide({ page }: { page: number }) {
  const [visible, toggle] = useState(false);
  const [title, text, next, route] = guide[page];
  return (
    <div className="guide">
      <div className="bar">
        <button aria-expanded={visible} onClick={() => toggle(!visible)}>
          <CircleHelp size={17} />
          {title}
        </button>
        <a href={"#" + route} className="more">
          {next}
          <ArrowRight size={15} />
        </a>
      </div>
      {visible && <p>{text}</p>}
    </div>
  );
}
