import { Study } from "./Study";
import { useState } from "react";
import { Table, StatsRow, Matrix, names, pct, type Context } from "./shared";
const dec = (n: number) => n.toFixed(4);
const diff = (n: number) => (n > 0 ? "+" : "") + dec(n);
const weightMethods: Record<string, string> = {
  lightgbm: "split counts",
  random_forest: "impurity reductions",
  logistic_regression: "mean absolute standardised coefficients",
};
export function Lab({
  dark,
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
  if (page === 5)
    return (
      <>
        <Study dark={dark} />
        <article>
          <h2>Magnificent Seven · Walk-forward comparison</h2>
          <p>
            Each score measures five-session direction using only forecasts
            whose outcomes have arrived. Choose a stock to inspect the selected
            model’s errors.
          </p>
          <Table
            heads={["Stock", ...Object.values(names), "Best macro F1"]}
            rows={Object.entries(stocks).map(([s, v]) => [
              <button
                className="ticker"
                aria-pressed={s === symbol}
                onClick={() => pick(s)}
              >
                {s}
              </button>,
              ...Object.keys(names).map((k) => dec(v.models[k].f1)),
              names[
                Object.keys(names).sort(
                  (a, b) => v.models[b].f1 - v.models[a].f1,
                )[0]
              ],
            ])}
          />
        </article>
        <article>
          <small>
            {symbol} · {names[model]}
          </small>
          <Matrix matrix={m.matrix} />
        </article>
      </>
    );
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
