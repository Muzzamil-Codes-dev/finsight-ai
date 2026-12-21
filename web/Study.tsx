import { useState } from "react";
import data from "./study.json";
import { Chart } from "./Chart";
import { Table, StatsRow, pct, signed, fmt, last, csvDownload } from "./shared";
const rows: Record<string, typeof data.rows.Ensemble> = data.rows;
const methods = Object.keys(rows).filter(
  (k) => !["Momentum", "Reversal"].includes(k),
);
const rationale: Record<string, string> = {
  "Elastic Net":
    "Shrink correlated indicator coefficients to test how much a linear forecast can capture.",
  LightGBM:
    "Boost shallow trees to test nonlinear interactions between returns, volatility and volume.",
  LambdaRank:
    "Learn the ordering of stocks within each date directly, without estimating the return size.",
  LSTM: "Use a recurrent network to retain information across 31 sessions of indicators.",
  TCN: "Compare recurrent memory with a causal convolution spanning the same 31 sessions.",
  Median:
    "Optimise the middle of the return distribution to reduce sensitivity to extreme moves.",
  "Raw classifier":
    "Rank by the difference between the probabilities of moves above +1% and below −1%.",
  Calibrated:
    "Refit the probability mapping on the preceding calendar year to test overconfidence.",
  Ensemble:
    "Give equal rank weight to Elastic Net, LightGBM regression, LambdaRank, LSTM, TCN and the calibrated classifier.",
};
const primary = data.tests.find(
  (t) => t.method === "Ensemble" && t.rule === "Momentum",
)!;
const interval = (a: number[]) => a.map(signed).join(" to ");
export function Finding() {
  return (
    <article>
      <div className="bar">
        <h2>Can ML beat momentum on the Magnificent Seven?</h2>
        <small>
          Study · {data.start} – {last(data.dates)}
        </small>
      </div>
      <p>
        After costs, the ensemble returned <b>{signed(rows.Ensemble.total)}</b>{" "}
        versus <b>{signed(rows.Momentum.total)}</b> for momentum across{" "}
        {data.dates.length} five-session trades. The 95% interval for annualised
        mean excess return was {interval(primary.interval)}.{" "}
        {primary.interval[0] > 0
          ? "The primary comparison favoured the ensemble."
          : primary.interval[1] < 0
            ? "The primary comparison favoured momentum."
            : "The evidence does not establish a winner."}
      </p>
      <div className="flex flex-wrap gap-x-6 mt-2">
        <a className="more" href="#experiments">
          Compare the evidence ↗
        </a>
        <a className="more" href="#strategies">
          Explore the rules ↗
        </a>
        <a className="more" href="#model-lab">
          Inspect classification ↗
        </a>
      </div>
    </article>
  );
}
export function Study({ dark }: { dark: boolean }) {
  const [model, choose] = useState("Ensemble"),
    [rule, select] = useState("Momentum");
  const a = rows[model],
    b = rows[rule],
    t = data.tests.find((v) => v.method === model && v.rule === rule)!;
  const curve = (key: string) => [
    10000,
    ...rows[key].curve.map((v) => v * 10000),
  ];
  const dates = [data.start, ...data.dates];
  return (
    <>
      <article>
        <div className="bar">
          <h2>Matched portfolio test</h2>
          <small>
            Frozen study · {data.start} – {last(data.dates)}
          </small>
        </div>
        <div className="controls mt-4">
          <label>
            ML approach
            <select value={model} onChange={(e) => choose(e.target.value)}>
              {methods.map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label>
            Conventional rule
            <select value={rule} onChange={(e) => select(e.target.value)}>
              <option>Momentum</option>
              <option>Reversal</option>
            </select>
          </label>
        </div>
        <p>
          {rationale[model]}{" "}
          {rule === "Momentum"
            ? "Momentum ranks the past year excluding the latest month."
            : "Reversal favours the past five sessions’ losers."}
        </p>
        <p>
          Every fifth close, both methods rank the same seven stocks. At the
          next open, buy the top two and short the bottom two at 25% each. Hold
          for five sessions. Charge 10 basis points per traded dollar and 1%
          annual short borrow.
        </p>
      </article>
      <StatsRow
        items={[
          [model, signed(a.total)],
          [rule, signed(b.total)],
          ["Sharpe", fmt(a.sharpe)],
          ["Max drawdown", pct(a.drawdown)],
        ]}
      />
      <article>
        <div className="bar">
          <h2>Growth of $10,000</h2>
          <button
            onClick={() =>
              csvDownload(
                "matched-returns",
                ["Date", model, rule],
                dates.map((d, i) => [d, curve(model)[i], curve(rule)[i]]),
              )
            }
          >
            Export comparison
          </button>
        </div>
        <div className="legend">
          <span>{model}</span>
          <span>{rule}</span>
        </div>
        <Chart
          dates={dates}
          values={curve(model)}
          compare={curve(rule)}
          dark={dark}
        />
        <p>
          Annualised mean excess return <b>{signed(t.delta)}</b> · 95% interval{" "}
          {interval(t.interval)} · Holm-adjusted p = {t.adjusted.toFixed(3)}.
        </p>
        <details>
          <summary>How strong is the evidence?</summary>
          <p>
            We resample paired returns in four-trade blocks 5,000 times. The
            interval measures annualised arithmetic mean differences, separate
            from compounded growth. The two-sided p-value adjusts for{" "}
            {data.tests.length} comparisons. The ensemble versus momentum was
            the primary test. These seven survivors and this period were
            previously studied, so a fresh holdout is still needed.
          </p>
        </details>
      </article>
      <article>
        <h2>All approaches at 10 bps</h2>
        <Table
          heads={[
            "Method",
            "Return",
            "Sharpe",
            "Drawdown",
            "Rank IC",
            "Turnover",
          ]}
          rows={Object.keys(rows)
            .sort((i, j) => rows[j].total - rows[i].total)
            .map((k) => {
              const v = rows[k];
              return [
                <button
                  className="ticker"
                  aria-pressed={k === model || k === rule}
                  onClick={() => (methods.includes(k) ? choose(k) : select(k))}
                >
                  {k}
                </button>,
                signed(v.total),
                fmt(v.sharpe),
                pct(v.drawdown),
                v.ic.toFixed(3),
                pct(v.turnover),
              ];
            })}
        />
        <p>
          Rank IC averages the correlation between predicted and realised stock
          ranks. Turnover measures the fraction of capital traded per rebalance.
          Drawdowns use five-session marks and may miss losses within a holding
          period.
        </p>
      </article>
      <article>
        <h2>Does the result survive higher costs?</h2>
        <Table
          heads={["Cost per dollar", model, rule]}
          rows={[0, 10, 25, 50].map((c, i) => [
            c + " bps",
            signed(a.costs[i]),
            signed(b.costs[i]),
          ])}
        />
      </article>
      <article>
        <h2>Probability and uncertainty checks</h2>
        <Table
          heads={[
            "Year",
            "Trades",
            "Prior Brier",
            "Raw Brier",
            "Calibrated Brier",
            "80% coverage",
            "Mean width",
          ]}
          rows={data.diagnostics.map((v) => [
            v.year,
            v.n,
            ...[v.prior, v.raw, v.calibrated].map((x) => x.toFixed(4)),
            pct(v.coverage),
            pct(v.width),
          ])}
        />
        <p>
          Smaller Brier scores mean better probability forecasts. Coverage
          measures how often returns landed between the 10th and 90th quantile
          estimates. The nominal target is 80%.
        </p>
        <p>
          These models pool stocks and forecast open-to-open holding returns.
          The separate stock-level classification results below use
          close-to-close targets. Backtest and Strategies rebalance daily, so
          their returns answer a different question.
        </p>
      </article>
    </>
  );
}
