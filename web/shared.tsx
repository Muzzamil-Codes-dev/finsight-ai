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
  JPM: "JPMorgan Chase",
  BCS: "Barclays",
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
function StatsRow({ items }: { items: [string, ReactNode][] }) {
  return (
    <div className="stats">
      {items.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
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
