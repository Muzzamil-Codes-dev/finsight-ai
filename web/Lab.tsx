import { useState } from "react";
import { Table, StatsRow, Matrix, names, pct, type Context } from "./shared";
import archive from "../results/v21_vs_v1.csv?raw";
import archived from "../results/v21_metrics.json";
const history = archive
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((row) => {
    const [symbol, a, b] = row.split(",");
    return { symbol, a: +a, b: +b, delta: +b - +a };
  });
const dec = (n: number) => n.toFixed(4);
const diff = (n: number) => (n > 0 ? "+" : "") + dec(n);
const mean = (k: "a" | "b" | "delta") =>
  history.reduce((acc, row) => acc + row[k], 0) / history.length;
function Archive({ symbol, pick }: Pick<Context, "symbol" | "pick">) {
  const [ranked, sort] = useState(false);
  const improved = history.filter((r) => r.delta > 0);
  const matrix =
    archived[symbol as keyof typeof archived]?.metrics.confusion_matrix;
  return (
    <>
      <article>
        <div className="bar">
          <h2>Did market context help?</h2>
          <small>Archived · LightGBM</small>
        </div>
        <p>
          Only {improved.map((r) => r.symbol).join(" and ")} improved. Version
          2.1 added SPY, technical indicators and hyperparameter tuning
          together. This experiment cannot isolate the effect of SPY.
        </p>
        <p>
          Both runs predate the split corrections. The pooled v2 model used a
          different target and is excluded.
        </p>
      </article>
      <StatsRow
        items={[
          ["Baseline · v1", dec(mean("a"))],
          ["Tuned · v2.1", dec(mean("b"))],
          ["Mean change", diff(mean("delta"))],
          ["Stocks improved", improved.length + " / " + history.length],
        ]}
      />
      <div className="split">
        <article>
          <div className="bar">
            <h2>Macro F1 by stock</h2>
            <button onClick={() => sort(!ranked)}>
              {ranked ? "Original order" : "Sort by change ↓"}
            </button>
          </div>
          <Table
            heads={["Stock", "v1", "v2.1", "Change", "±0.03"]}
            rows={(ranked
              ? [...history].sort((a, b) => b.delta - a.delta)
              : history
            ).map(({ symbol: s, a, b, delta }) => [
              <button
                className="ticker"
                aria-pressed={s === symbol}
                onClick={() => pick(s)}
              >
                {s}
              </button>,
              dec(a),
              dec(b),
              diff(delta),
              <div className="delta">
                <i
                  style={{
                    [delta > 0 ? "left" : "right"]: "50%",
                    width: (Math.abs(delta) * 50) / 0.03 + "%",
                    background: delta > 0 ? "var(--sage)" : "var(--red)",
                  }}
                />
              </div>,
            ])}
          />
        </article>
        <article>
          <small>{symbol} · v2.1</small>
          {matrix ? (
            <Matrix matrix={matrix} />
          ) : (
            <p>No archived run for this stock.</p>
          )}
        </article>
      </div>
    </>
  );
}
const weightMethods: Record<string, string> = {
  lightgbm: "split counts",
  random_forest: "impurity reductions",
  logistic_regression: "mean absolute standardised coefficients",
};
export function Lab({
  stocks,
  symbol,
  model,
  page,
  pick,
  choose,
}: Context & { page: number }) {
  const [sort, order] = useState(-1);
  const stock = stocks[symbol],
    m = stock.models[model];
  const models = Object.entries(stock.models).sort((a, b) => b[1].f1 - a[1].f1);
  const obs = m.matrix.flat().reduce((t, n) => t + n, 0);
  if (page === 5) return <Archive symbol={symbol} pick={pick} />;
  if (page === 4) {
    const ranked = Object.keys(m.weights).sort((a, b) =>
      sort < 0
        ? m.weights[b] - m.weights[a]
        : Math.abs(stock.ic[b][sort] ?? 0) - Math.abs(stock.ic[a][sort] ?? 0),
    );
    return (
      <article>
        <div className="bar">
          <h2>{symbol} feature importance</h2>
          <select
            aria-label="Sort features"
            value={sort}
            onChange={(e) => order(+e.target.value)}
          >
            <option value={-1}>Model weight</option>
            {[1, 5, 10].map((n, i) => (
              <option key={n} value={i}>
                {n}-day absolute IC
              </option>
            ))}
          </select>
        </div>
        <p>
          Weights are normalised {weightMethods[model]} from the latest{" "}
          {names[model]} fit. IC measures the Spearman correlation of each
          feature with later returns across dates for this stock. Overlapping
          returns limit inference.
        </p>
        <Table
          heads={["Feature", "Latest", "Weight", "1d IC", "5d IC", "10d IC"]}
          rows={ranked.map((k) => [
            k,
            dec(stock.factors[k][0]),
            <span className="weight">
              <i
                style={{
                  width: pct(
                    m.weights[k] / Math.max(...Object.values(m.weights)),
                  ),
                }}
              />
              {pct(m.weights[k])}
            </span>,
            ...stock.ic[k].map((v) => (v === null ? "—" : diff(v))),
          ])}
        />
      </article>
    );
  }
  return (
    <>
      <StatsRow
        items={[
          ["Macro F1", dec(m.f1)],
          [
            "Accuracy",
            pct(m.matrix.reduce((t, row, i) => t + row[i], 0) / obs),
          ],
          ["Brier score", dec(m.brier)],
          ["Scored sessions", obs],
        ]}
      />
      <div className="split">
        <article>
          <h2>Walk-forward results · {symbol}</h2>
          <p>
            {model === "logistic_regression"
              ? "Logistic regression is the linear baseline. It tests how far a weighted sum of indicators can go before adding nonlinear interactions."
              : model === "random_forest"
                ? "Random forest averages many decision trees to reduce the instability of a single tree. It can capture interactions such as momentum behaving differently in volatile markets."
                : "LightGBM adds trees sequentially to reduce earlier errors. It can capture complex interactions, but confident mistakes can hurt the Brier score."}
          </p>
          <Table
            heads={["Model", "Macro F1", "Brier score"]}
            rows={models.map(([key, v]) => [
              <button
                className="ticker"
                aria-pressed={key === model}
                onClick={() => choose(key)}
              >
                {names[key]}
              </button>,
              dec(v.f1),
              dec(v.brier),
            ])}
          />
          <p>
            Higher macro F1 rewards balanced classification. A smaller Brier
            score means better probability forecasts. Predicting the training
            class frequencies scores {dec(m.priorBrier)}.
          </p>
        </article>
        <article>
          <Matrix matrix={m.matrix} />
          <p>Rows show actual moves. Columns show predictions.</p>
        </article>
      </div>
      <article>
        <h2>Expanding training windows</h2>
        <Table
          heads={[
            "Year",
            "Training rows",
            "Last label resolved",
            "First test",
            "Last scored",
            "Scored",
            "Macro F1",
          ]}
          rows={m.folds.map(([year, n, k, f], i) => [
            year,
            n,
            m.foldDates[i].labelEnd,
            m.foldDates[i].testStart,
            m.foldDates[i].testEnd,
            k,
            dec(f),
          ])}
        />
        <p>
          The model refits each January using only labels resolved before that
          year’s first session. The last five forecasts remain open. Earlier
          test periods can enter later training windows.
        </p>
      </article>
      <div className="split">
        <article>
          <h2>Probability calibration</h2>
          <Table
            heads={["Bin", "Sessions", "Mean confidence", "Accuracy"]}
            rows={m.calibration.map((c) => [
              Math.round(c.lower * 100) + "–" + Math.round(c.upper * 100) + "%",
              c.count,
              pct(c.confidence),
              pct(c.accuracy),
            ])}
          />
          <p>
            Confidence is the highest of the three class probabilities. A large
            confidence lead over accuracy indicates overconfidence.
          </p>
        </article>
        <article>
          <h2>Volatility regimes</h2>
          <Table
            heads={["Regime", "Sessions", "Macro F1"]}
            rows={m.regimes.map((r) => [r.name, r.count, dec(r.f1)])}
          />
          <p>
            High volatility means the trailing 20-session return standard
            deviation exceeds that fold’s training median.
          </p>
        </article>
      </div>
    </>
  );
}
