import type { ReactNode } from "react";
type Model = {
  prob: number[][];
  brier: number;
  priorBrier: number;
  calibration: {
    lower: number;
    upper: number;
    count: number;
    confidence: number;
    accuracy: number;
  }[];
  regimes: { name: string; count: number; f1: number }[];
  foldDates: {
    year: number;
    trainStart: string;
    trainEnd: string;
    labelEnd: string;
    testStart: string;
    testEnd: string;
  }[];
  weights: Record<string, number>;
  matrix: number[][];
  folds: number[][];
  f1: number;
};
type Stock = {
  ic: Record<string, (number | null)[]>;
  dates: string[];
  bars: number[][];
  models: Record<string, Model>;
  factors: Record<string, number[]>;
};
type Universe = Record<string, Stock>;
type Stats = {
  curve: number[];
  underwater: number[];
  total: number;
  cagr: number;
  drawdown: number;
  volatility: number;
  sharpe: number;
  var: number;
  es: number;
};
type Run = {
  strategy: Stats;
  benchmark: Stats;
  interval: number[];
  turnover: number;
  cost: number;
  changes: number;
  dates: string[];
  weights: number[][];
  symbols: string[];
};

const companies: Record<string, string> = {
  AAPL: "Apple",
  MSFT: "Microsoft",
  TSLA: "Tesla",
  NVDA: "NVIDIA",
  GOOGL: "Alphabet",
  AMZN: "Amazon",
  META: "Meta",
};
const names: Record<string, string> = {
  lightgbm: "LightGBM",
  random_forest: "Random forest",
  logistic_regression: "Logistic regression",
};
const directions = ["Down", "Sideways", "Up"];
const fmt = (v: number) => v.toFixed(2),
  pct = (v: number) => (100 * v).toFixed(2) + "%",
  signed = (v: number) => (v > 0 ? "+" : "") + pct(v);
const last = <T,>(a: T[]) => a[a.length - 1];
const signal = (p: number[]) => directions[p.indexOf(Math.max(...p))];
function Table({ heads, rows }: { heads: string[]; rows: ReactNode[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="data-table">
        <thead>
          <tr>
            {heads.map((x) => (
              <th scope="col" key={x}>
                {x}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
const concepts: Record<string, string> = {
  "Macro F1":
    "Average of the three class F1 scores. Each class gets the same weight even if it rarely occurs.",
  "Brier score":
    "Mean squared probability error summed over classes. Zero is perfect. Compare with the training-frequency score.",
  Accuracy:
    "Share of resolved forecasts that chose the right class. A dominant class can make this look strong.",
  "Scored sessions":
    "Only days whose entire forecast horizon has elapsed count here.",
  "Net return": "Cumulative change in portfolio value after modelled costs.",
  "Equal weight":
    "Return from splitting capital equally across the eligible assets and rebalancing daily.",
  Benchmark:
    "Return from holding the stock or the equal-weight basket over the same dates.",
  "Max drawdown":
    "Worst percentage decline from a prior portfolio high, including the initial balance.",
  Sharpe:
    "Average daily return divided by daily volatility, scaled by the square root of 252. Cash earns zero.",
  "Annual volatility":
    "Standard deviation of daily returns scaled by the square root of 252.",
  "Daily 5th percentile":
    "One session in twenty was roughly this bad or worse.",
  "Expected shortfall": "Average daily return in the worst 5% of observations.",
};
concepts["Annualised Sharpe"] = concepts.Sharpe;
function StatsRow({ items }: { items: [string, ReactNode][] }) {
  return (
    <div className="stats">
      {items.map(([k, v]) => (
        <div key={k}>
          {concepts[k] ? (
            <details className="definition">
              <summary>{k} ⓘ</summary>
              <p>{concepts[k]}</p>
            </details>
          ) : (
            <small>{k}</small>
          )}
          <strong>{v}</strong>
        </div>
      ))}
    </div>
  );
}
function Matrix({ matrix }: { matrix: number[][] }) {
  return (
    <>
      <h2>Actual vs predicted</h2>
      <Table
        heads={["Actual ↓", ...directions]}
        rows={matrix.map((row, i) => [
          directions[i],
          ...row.map((v, j) => (i === j ? <mark>{v}</mark> : v)),
        ])}
      />
    </>
  );
}

export type Context = {
  stocks: Universe;
  symbol: string;
  model: string;
  dark: boolean;
  pick: (symbol: string) => void;
  choose: (m: string) => void;
};
export function csvDownload(
  file: string,
  headers: string[],
  rows: (string | number)[][],
) {
  const a = document.createElement("a");
  a.download = file + ".csv";
  a.href = URL.createObjectURL(
    new Blob([[headers, ...rows].map((r) => r.join(",")).join("\n")], {
      type: "text/csv",
    }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
export {
  Table,
  StatsRow,
  Matrix,
  companies,
  names,
  directions,
  fmt,
  pct,
  signed,
  last,
  signal,
};
export type { Universe, Stock, Model, Run, Stats };
