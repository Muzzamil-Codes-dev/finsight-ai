import { useContext } from "react";
import { Session, Save } from "./Library";
import { useState, useEffect } from "react";
import {
  companies,
  type Context,
  type Run,
  Table,
  StatsRow,
  fmt,
  pct,
  signed,
  last,
  csvDownload,
  names,
} from "./shared";
import { Chart } from "./Chart";
import { Download, BookmarkPlus } from "lucide-react";
export function Portfolio({
  symbol,
  model,
  dark,
  page,
  pick,
  choose,
}: Context & { page: number }) {
  const { user } = useContext(Session);
  const [strategy, mode] = useState("long"),
    [cost, fee] = useState(10),
    [borrow, rate] = useState(100),
    [threshold, cut] = useState(40),
    [months, period] = useState(0);
  const [run, save] = useState<Run>(),
    [error, fail] = useState("");
  const params = new URLSearchParams({
    symbol,
    model,
    strategy,
    cost: String(cost),
    borrow: String(borrow),
    threshold: String(threshold / 100),
    months: String(months),
  }).toString();
  useEffect(() => {
    if (page !== 6 && page !== 7) return;
    const controller = new AbortController();
    save(undefined);
    fail("");
    const id = setTimeout(
      () =>
        fetch("/api/backtest?" + params, { signal: controller.signal })
          .then((r) => {
            if (!r.ok) throw Error();
            return r.json();
          })
          .then(save)
          .catch(() => {
            if (!controller.signal.aborted)
              fail("Simulation failed. Check the API and settings.");
          }),
      120,
    );
    return () => {
      clearTimeout(id);
      controller.abort();
    };
  }, [params, page]);
  const controls = (
    <article className="controls">
      <label>
        Strategy
        <select value={strategy} onChange={(e) => mode(e.target.value)}>
          <option value="long">Long / cash</option>
          <option value="short">Long / short</option>
          <option value="rank">Top 2 vs bottom 2</option>
        </select>
      </label>
      <label>
        Period
        <select value={months} onChange={(e) => period(+e.target.value)}>
          {[0, 6, 12, 24].map((v) => (
            <option value={v} key={v}>
              {v ? v + " months" : "Full sample"}
            </option>
          ))}
        </select>
      </label>
      <label>
        Cost · {cost} bps
        <input
          type="range"
          min={0}
          max={100}
          value={cost}
          onChange={(e) => fee(+e.target.value)}
        />
      </label>
      {strategy !== "long" && (
        <label>
          Borrow · {borrow} bps/yr
          <input
            type="range"
            min={0}
            max={1000}
            step={25}
            value={borrow}
            onChange={(e) => rate(+e.target.value)}
          />
        </label>
      )}
      {strategy !== "rank" && (
        <label>
          Min probability · {threshold}%
          <input
            type="range"
            min={34}
            max={95}
            value={threshold}
            onChange={(e) => cut(+e.target.value)}
          />
        </label>
      )}
    </article>
  );
  type Saved = {
    symbol: string;
    model: string;
    strategy: string;
    cost: number;
    borrow: number;
    threshold: number;
    months: number;
    total: number;
    sharpe: number;
    end: string;
  };
  const [saved, store] = useState<Saved[]>(() =>
    JSON.parse(localStorage.runs || "[]").filter((r: Saved) =>
      Object.hasOwn(companies, r.symbol),
    ),
  );
  const retain = (a: Saved[]) => {
    localStorage.runs = JSON.stringify(a);
    store(a);
  };
  const risk = page === 7,
    basket = strategy === "rank";
  const label = (s: string) =>
    s === "rank"
      ? "Ranked basket"
      : s === "short"
        ? "Long / short"
        : "Long / cash";
  const bench = basket ? "Equal-weight basket" : symbol + " buy & hold";
  function load(s: Saved) {
    pick(s.symbol);
    choose(s.model);
    mode(s.strategy);
    fee(s.cost);
    rate(s.borrow);
    cut(s.threshold);
    period(s.months);
  }
  if (!run)
    return (
      <>
        {controls}
        <p role="status">{error || "Calculating returns…"}</p>
      </>
    );
  const a = run.strategy,
    b = run.benchmark;
  const persist = () =>
    retain(
      [
        {
          symbol,
          model,
          strategy,
          cost,
          borrow,
          threshold,
          months,
          total: a.total,
          sharpe: a.sharpe,
          end: last(run.dates),
        },
        ...saved,
      ].slice(0, 20),
    );
  const exportRun = () =>
    csvDownload(
      [
        basket ? "basket" : symbol,
        model,
        strategy,
        cost + "bps",
        last(run.dates),
      ].join("-"),
      [
        "Exit session",
        "Strategy wealth",
        "Benchmark wealth",
        "Drawdown",
        ...run.symbols,
      ],
      run.dates.map((d, i) => [
        d,
        a.curve[i],
        b.curve[i],
        a.underwater[i],
        ...run.weights[i],
      ]),
    );
  const money = (v: number) => 10000 * v,
    percent = (v: number) => v * 100;
  const transform = risk ? percent : money;
  return (
    <>
      {controls}
      <StatsRow
        items={
          risk
            ? [
                ["Annual volatility", pct(a.volatility)],
                ["Max drawdown", pct(a.drawdown)],
                ["Daily 5th percentile", pct(a.var)],
                ["Expected shortfall", pct(a.es)],
              ]
            : [
                ["Net return", signed(a.total)],
                ["Benchmark", signed(b.total)],
                ["Annualised Sharpe", fmt(a.sharpe)],
                ["Max drawdown", pct(a.drawdown)],
              ]
        }
      />
      <article>
        <div className="bar">
          <h2>{risk ? "Drawdown (%)" : "Growth of $10,000"}</h2>
          <div className="flex gap-2">
            <Save params={params} />
            {!user.name && (
              <button onClick={persist}>
                <BookmarkPlus size={16} />
                Save run
              </button>
            )}
            <button onClick={exportRun}>
              <Download size={16} />
              CSV
            </button>
          </div>
        </div>
        <div className="legend">
          <span>{label(strategy)}</span>
          <span>{bench}</span>
        </div>
        <Chart
          dates={run.dates}
          values={(risk ? a.underwater : a.curve).map(transform)}
          compare={(risk ? b.underwater : b.curve).map(transform)}
          dark={dark}
        />
        <p>
          {run.dates[0]} – {last(run.dates)} · {run.dates.length} open-to-open
          returns.{" "}
          {basket
            ? "Ranked by up minus down probability. Long the top two and short the bottom two at 25% each. Tied slots split equally."
            : "The largest class probability must reach the selected minimum. Sideways signals stay in cash."}
        </p>
      </article>
      <div className="split">
        <article>
          <h2>{risk ? "Risk comparison" : "Performance after costs"}</h2>
          <Table
            heads={["Measure", "Strategy", "Benchmark"]}
            rows={[
              ["Total return", pct(a.total), pct(b.total)],
              ["CAGR", pct(a.cagr), pct(b.cagr)],
              ["Sharpe", fmt(a.sharpe), fmt(b.sharpe)],
              ["Volatility", pct(a.volatility), pct(b.volatility)],
              ["Max drawdown", pct(a.drawdown), pct(b.drawdown)],
              ["5% daily return", pct(a.var), pct(b.var)],
              ["Expected shortfall", pct(a.es), pct(b.es)],
            ]}
          />
          <p>
            Expected shortfall averages the worst 5% of daily returns. Sharpe
            assumes zero cash yield and 252 sessions per year.
          </p>
        </article>
        <article>
          <h2>Last simulated allocation</h2>
          <Table
            heads={["Stock", "Weight"]}
            rows={run.symbols.map((s, i) => [s, signed(last(run.weights)[i])])}
          />
          <p>
            Target weights for the interval ending {last(run.dates)}.
            Unallocated capital stays in cash.
          </p>
        </article>
      </div>
      <article>
        <h2>Trading costs and uncertainty</h2>
        <p>
          {run.changes} sessions traded · {fmt(run.turnover)}× cumulative
          turnover · {pct(run.cost)} sum of daily cost rates.
        </p>
        <p>
          The 95% interval for annualised arithmetic excess return is{" "}
          <b>
            {signed(run.interval[0])} to {signed(run.interval[1])}
          </b>
          .{" "}
          {run.interval[0] <= 0 && run.interval[1] >= 0
            ? "The interval includes zero. "
            : ""}
          This uses 500 paired circular block samples of 20 sessions. Repeated
          strategy selection can bias results.
        </p>
        <details>
          <summary>Execution assumptions</summary>
          <p>
            Each close signal sets the next open’s target. Holdings earn the
            following open-to-open return. Costs apply to traded notional
            including entry and rebalancing. Short borrow accrues over 252
            sessions. Positions are marked at the final open without
            liquidation. No market impact, margin calls or separate slippage
            model. The basket is a fixed sample of seven surviving stocks.
          </p>
        </details>
      </article>
      {!user.name && saved.length > 0 && (
        <article>
          <h2>Saved runs</h2>
          <p>
            The last 20 snapshots stay in this browser. Load reruns their
            settings against the current data.
          </p>
          <Table
            heads={[
              "End date",
              "Strategy",
              "Model",
              "Cost",
              "Return",
              "Sharpe",
              "Actions",
            ]}
            rows={saved.map((s, i) => [
              s.end,
              (s.strategy === "rank" ? "" : s.symbol + " · ") +
                label(s.strategy),
              names[s.model],
              s.cost + " bps",
              pct(s.total),
              fmt(s.sharpe),
              <div className="flex gap-2 justify-end">
                <button onClick={() => load(s)}>Load</button>
                <button onClick={() => retain(saved.filter((_, j) => j !== i))}>
                  Remove
                </button>
              </div>,
            ])}
          />
        </article>
      )}
    </>
  );
}
