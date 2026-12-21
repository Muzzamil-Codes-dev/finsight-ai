import { Save } from "./Library";
import { useState, useEffect } from "react";
import { Table, StatsRow, fmt, pct, signed, names, type Run } from "./shared";
import { Chart } from "./Chart";
const rationale: Record<string, string> = {
  pairs:
    "Related companies may share a long-run price relationship. A temporary divergence is only useful if the spread tends to close.",
  variance:
    "When expected returns are difficult to estimate, reducing risk using co-movement alone is a useful alternative to forecasting winners.",
  parity:
    "Equal capital weights can concentrate risk in volatile names. Risk parity tests whether balancing risk contributions improves diversification.",
  momentum:
    "Slow reactions to news may allow winners to keep outperforming. Skipping the latest month reduces exposure to short-term reversals.",
  reversal:
    "Temporary selling pressure can push prices below their recent level. The main risk is buying a decline caused by lasting bad news.",
  garch:
    "Large price changes often cluster. Reducing exposure during turbulent periods may limit drawdowns at the cost of missing rebounds.",
  regime:
    "A single risk setting may fail across calm and turbulent periods. Filtering uses only observations available at each decision.",
  blend:
    "The model may contain information beyond past returns. Compare the combined ranking with momentum, remembering the stock universes differ.",
};
const methods: Record<string, string[]> = {
  pairs: [
    "Pairs trading",
    "Does a price gap close? Fit log prices over 252 sessions. Enter when the spread crosses the chosen distance from its mean and exit at zero. The hedge ratio sizes the second leg.",
    "Spread z-score",
  ],
  variance: [
    "Minimum variance",
    "Use the first year’s covariance matrix to minimise estimated portfolio variance. Compare the resulting fixed daily targets with equal weights.",
    "Largest weight",
  ],
  parity: [
    "Risk parity",
    "Give each holding an equal share of estimated portfolio variance. Compare the allocations with minimum variance.",
    "Largest weight",
  ],
  momentum: [
    "Momentum",
    "Rank trailing 12-month returns excluding the latest month. Buy the top two stocks and short the bottom two at 25% each.",
    "Weighted momentum",
  ],
  reversal: [
    "Mean reversion",
    "Buy the two largest five-day losers and short the two biggest winners. Check whether frequent trading consumes the return.",
    "Weighted reversal",
  ],
  garch: [
    "GARCH targeting",
    "Fit a zero-mean GARCH(1,1) on year one. Divide target volatility by the rolling annualised forecast to size exposure, capped at 100%. Hold the rest in cash.",
    "Forecast volatility (%)",
  ],
  regime: [
    "Market regimes",
    "A two-state Gaussian hidden Markov model learns low and high volatility in year one. Switch to cash when the filtered probability of high volatility reaches the cutoff.",
    "High-volatility probability",
  ],
  blend: [
    "ML + momentum",
    "Average percentile ranks of momentum and model up-minus-down scores. Buy the top two and short the bottom two within the seven modelled stocks.",
    "Weighted rank",
  ],
};
type Study = Run & {
  decisions: string[];
  indicator: number[];
  traded: number[];
  net: number[];
  formation: string;
  info: Record<string, number>;
  sensitivity: number[];
  dated: boolean;
};
export function Strategies({
  choose,
  dark,
  model,
}: {
  dark: boolean;
  choose: (name: string) => void;
  model: string;
}) {
  const [list, setList] = useState<string[]>([]),
    [kind, method] = useState("pairs"),
    [first, a] = useState("AAPL"),
    [second, b] = useState("MSFT"),
    [cost, fee] = useState(10),
    [level, set] = useState(2),
    [tab, select] = useState(0),
    [data, load] = useState<Study>(),
    [error, fail] = useState(""),
    [index, inspect] = useState(0);
  useEffect(() => {
    fetch("/api/instruments")
      .then((r) => r.json())
      .then((v) => {
        if (!v.includes("AAPL") || !v.includes("MSFT")) {
          a(v[0]);
          b(v[1]);
        }
        setList(v);
      })
      .catch(() => fail("Restart the local API to load instruments."));
  }, []);
  const params = new URLSearchParams({
    kind,
    first,
    second,
    cost: String(cost),
    level: String(level),
    model,
  }).toString();
  useEffect(() => {
    if (!list.length) return;
    const ctrl = new AbortController();
    load(undefined);
    fail("");
    const timer = setTimeout(async () => {
      try {
        const r = await fetch("/api/strategies?" + params, {
          signal: ctrl.signal,
        });
        const d = await r.json();
        if (!r.ok) throw Error(String(d.detail));
        load(d);
        inspect(
          d.traded.findIndex((x: number) => x > 1e-6) < 0
            ? 0
            : d.traded.findIndex((x: number) => x > 1e-6),
        );
      } catch (e) {
        if (!ctrl.signal.aborted) fail(String(e));
      }
    }, 200);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [params, list]);
  const pair = kind === "pairs",
    vol = kind === "garch",
    reg = kind === "regime";
  const [name, desc, unit] = methods[kind];
  const d = data;
  return (
    <>
      <article>
        <div className="controls">
          {kind === "blend" && (
            <label>
              Model
              <select value={model} onChange={(e) => choose(e.target.value)}>
                {Object.entries(names).map(([key, v]) => (
                  <option value={key} key={key}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label>
            Strategy
            <select
              value={kind}
              onChange={(e) => {
                const k = e.target.value;
                method(k);
                set(k === "garch" ? 15 : k === "regime" ? 0.6 : 2);
                select(0);
              }}
            >
              {Object.entries(methods).map(([k, v]) => (
                <option key={k} value={k}>
                  {v[0]}
                </option>
              ))}
            </select>
          </label>
          {(pair || vol || reg) && (
            <label>
              Asset
              <select
                value={first}
                onChange={(e) => {
                  if (e.target.value === second) b(first);
                  a(e.target.value);
                }}
              >
                {list.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
          )}
          {pair && (
            <label>
              Hedge
              <select value={second} onChange={(e) => b(e.target.value)}>
                {list
                  .filter((s) => s !== first)
                  .map((s) => (
                    <option key={s}>{s}</option>
                  ))}
              </select>
            </label>
          )}
          {(pair || vol || reg) && (
            <label>
              {pair ? "Entry distance" : vol ? "Target %" : "Cutoff"} · {level}
              <input
                type="range"
                min={pair ? 0.5 : vol ? 5 : 0.1}
                max={pair ? 4 : vol ? 50 : 0.95}
                step={pair ? 0.25 : vol ? 1 : 0.05}
                value={level}
                onChange={(e) => set(+e.target.value)}
              />
            </label>
          )}
          <label>
            Costs · {cost} bps
            <input
              type="range"
              min={0}
              max={100}
              value={cost}
              onChange={(e) => fee(+e.target.value)}
            />
          </label>
        </div>
        <p>
          {rationale[kind]} {desc} {kind === "blend" && names[model]}
        </p>
        {d && (
          <p>
            {d.symbols.length} instruments ·{" "}
            {d.dated
              ? "Dated membership"
              : "Fixed sample, subject to selection bias"}{" "}
            · Formation through {d.formation}.{" "}
            {Object.entries(d.info)
              .map(([k, v]) => k + " " + v.toFixed(3))
              .join(" · ")}
          </p>
        )}
        {d && pair && (
          <p className="callout">
            {d.info["Cointegration p"] >= 0.05
              ? "Weak evidence of a stable spread. The test does not reject no cointegration at 5%."
              : "The test rejects no cointegration at 5%. This relationship can still break down."}{" "}
            Trying multiple pairs makes false discoveries more likely.
          </p>
        )}
      </article>
      {!d ? (
        <p role="status">{error || "Computing historical positions…"}</p>
      ) : (
        <>
          <StatsRow
            items={[
              ["Net return", signed(d.strategy.total)],
              ["Equal weight", signed(d.benchmark.total)],
              ["Sharpe", fmt(d.strategy.sharpe)],
              ["Max drawdown", pct(d.strategy.drawdown)],
            ]}
          />
          <article>
            <div className="bar">
              <h2>{name}</h2>
              <Save params={params} />
              <div className="tabs">
                {["Performance", "Positions", "Robustness"].map((v, i) => (
                  <button
                    key={i}
                    aria-pressed={i === tab}
                    onClick={() => select(i)}
                  >
                    {v}
                  </button>
                ))}
              </div>
            </div>
            {tab === 0 ? (
              <>
                <div className="legend">
                  <span>Strategy · $10,000</span>
                  <span>Equal weight</span>
                </div>
                <Chart
                  dark={dark}
                  dates={d.dates}
                  values={d.strategy.curve.map((v) => v * 10000)}
                  compare={d.benchmark.curve.map((v) => v * 10000)}
                />
              </>
            ) : tab === 1 ? (
              <>
                <p>
                  {unit} · {d.decisions[index]} ·{" "}
                  <b>{fmt(d.indicator[index])}</b>
                </p>
                <Chart dark={dark} dates={d.decisions} values={d.indicator} />
                <label>
                  Inspect decision date
                  <input
                    aria-label="Decision date"
                    type="range"
                    min={0}
                    max={d.dates.length - 1}
                    value={index}
                    onChange={(e) => inspect(+e.target.value)}
                  />
                </label>
                <div className="bar">
                  <button disabled={!index} onClick={() => inspect(index - 1)}>
                    Previous
                  </button>
                  <span>
                    Through {d.dates[index]} · {signed(d.net[index])} net
                  </span>
                  <button
                    disabled={index === d.dates.length - 1}
                    onClick={() => inspect(index + 1)}
                  >
                    Next
                  </button>
                </div>
                <Table
                  heads={["Instrument", "Prior target", "New target"]}
                  rows={d.symbols.map((s, j) => [
                    s,
                    pct(d.weights[index - 1]?.[j] ?? 0),
                    pct(d.weights[index][j]),
                  ])}
                />
              </>
            ) : (
              <>
                <p>
                  95% interval for annualised mean excess return{" "}
                  <b>
                    {signed(d.interval[0])} to {signed(d.interval[1])}
                  </b>
                  .{" "}
                  {d.interval[0] <= 0 && d.interval[1] >= 0
                    ? "Zero lies inside this range."
                    : ""}{" "}
                  Based on 500 paired resamples in 20-session blocks. No
                  correction for repeated selection.
                </p>
                <Table
                  heads={["Cost per trade", "Net return"]}
                  rows={d.sensitivity.map((v, i) => [
                    [0, 10, 25, 50][i] + " bps",
                    signed(v),
                  ])}
                />
              </>
            )}
            <p>
              Decide after close, rebalance at the next open and measure through
              the following open. Annual short borrow is 1%. The equal-weight
              benchmark holds the selected assets long and can have different
              market exposure.
            </p>
          </article>
        </>
      )}
    </>
  );
}
