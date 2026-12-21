import { accountsEnabled } from "./Library";
import { useContext } from "react";
import { Session } from "./Library";
import { useState } from "react";
import {
  ArrowUpRight,
  ChartCandlestick,
  ChartLine,
  Download,
} from "lucide-react";
import { Chart } from "./Chart";
import {
  type Context,
  Table,
  StatsRow,
  companies,
  fmt,
  pct,
  signed,
  last,
  signal,
  names,
  directions,
  csvDownload,
} from "./shared";
function Spark({ values }: { values: number[] }) {
  const low = Math.min(...values),
    span = Math.max(...values) - low;
  return (
    <svg
      width="68"
      height="30"
      viewBox="0 0 68 30"
      aria-hidden="true"
      className={last(values) >= values[0] ? "gain" : "loss"}
    >
      <polyline
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
        fill="none"
        points={values
          .map((v, i) =>
            [
              1 + (66 * i) / (values.length - 1),
              28 - (26 * (v - low)) / (span || 1),
            ].join(","),
          )
          .join(" ")}
      />
    </svg>
  );
}
export function Markets({
  stocks,
  model,
  symbol,
  dark,
  pick,
  page,
}: Context & { page: number }) {
  const [range, zoom] = useState(126),
    [candles, style] = useState<boolean | null>(null),
    [sma, setSma] = useState(0);
  const candle = candles ?? page === 1;
  const stock = stocks[symbol],
    m = stock.models[model],
    bars = stock.bars.slice(-range),
    dates = stock.dates.slice(-range),
    close = bars.map((b) => b[3]),
    price = last(close),
    change = price / close[close.length - 2] - 1;
  const { watch: personal, user } = useContext(Session);
  const symbols = Object.keys(stocks);
  const ranked = symbols
    .map((s) => {
      const p = last(stocks[s].models[model].prob);
      return { s, p, score: p[2] - p[0] };
    })
    .sort((a, b) => b.score - a.score);
  const p = last(m.prob);
  const avg =
    page === 1 && sma
      ? stock.bars
          .map((_, i, a) =>
            i + 1 < sma
              ? NaN
              : a.slice(i + 1 - sma, i + 1).reduce((t, b) => t + b[3], 0) / sma,
          )
          .slice(-range)
      : undefined;
  const market = (
    <article className="market">
      <div className="bar">
        <h2>
          {companies[symbol] ?? symbol} <small>{symbol}</small>
        </h2>
        <div className="tabs">
          {[false, true].map((x, i) => (
            <button
              key={i}
              aria-label={x ? "Candles" : "Line"}
              aria-pressed={x === candle}
              onClick={() => style(x)}
            >
              {x ? <ChartCandlestick size={18} /> : <ChartLine size={18} />}
            </button>
          ))}
        </div>
      </div>
      <div className="price">
        <strong>${fmt(price)}</strong>
        <span className={change >= 0 ? "gain" : "loss"}>{signed(change)}</span>
        <small>1 day</small>
      </div>
      <div className="bar mb-2">
        <div className="tabs">
          {[21, 63, 126, 252, 0].map((n, i) => (
            <button key={n} aria-pressed={range === n} onClick={() => zoom(n)}>
              {["1M", "3M", "6M", "1Y", "All"][i]}
            </button>
          ))}
        </div>
        {page === 1 ? (
          <select
            aria-label="Moving average"
            value={sma}
            onChange={(e) => setSma(+e.target.value)}
          >
            <option value={0}>No overlay</option>
            <option value={20}>SMA 20</option>
            <option value={50}>SMA 50</option>
          </select>
        ) : (
          <a className="more" href="#markets">
            Explore <ArrowUpRight size={15} />
          </a>
        )}
      </div>
      <Chart
        dates={dates}
        values={close}
        bars={candle ? bars : undefined}
        compare={avg}
        dark={dark}
      />
    </article>
  );
  const watch = (
    <article className="watch">
      <div className="bar">
        <h2>Watchlist</h2>
        {accountsEnabled ? (
          <a className="more" href="#library">
            {user.name ? "Edit list" : "Personalise"} ↗
          </a>
        ) : (
          <small>USD</small>
        )}
      </div>
      <div className="watchrow labels">
        <span>Stock</span>
        <span>1 month</span>
        <span>Close</span>
        <span>1 day</span>
      </div>
      {(user.name ? personal : symbols).map((s) => {
        const b = stocks[s].bars,
          v = last(b)[3],
          d = v / b[b.length - 2][3] - 1;
        return (
          <button
            key={s}
            className="watchrow"
            aria-pressed={s === symbol}
            onClick={() => pick(s)}
          >
            <span>
              <b>{s}</b>
              <small>{companies[s]}</small>
            </span>
            <Spark values={b.slice(-21).map((r) => r[3])} />
            <span>{fmt(v)}</span>
            <span className={d >= 0 ? "gain" : "loss"}>{signed(d)}</span>
          </button>
        );
      })}
    </article>
  );
  const forecast = (
    <article>
      <div className="bar">
        <h2>Five-day forecast</h2>
        <a className="more" href="#signals">
          Signals <ArrowUpRight size={15} />
        </a>
      </div>
      <div className="forecast">
        <strong>{signal(p)}</strong>
        <small>
          {symbol} · {names[model]}
        </small>
      </div>
      <div className="meter">
        {p.map((v, i) => (
          <i key={i} style={{ width: v * 100 + "%" }} />
        ))}
      </div>
      <div className="flex justify-between">
        {directions.map((d, i) => (
          <div key={d}>
            <small>{d}</small>
            <b className="block">{pct(p[i])}</b>
          </div>
        ))}
      </div>
    </article>
  );
  const scores = (
    <article>
      <div className="bar">
        <h2>Model comparison</h2>
        <a className="more" href="#model-lab">
          Model lab <ArrowUpRight size={15} />
        </a>
      </div>
      <Table
        heads={["Model", "Macro F1", "Brier score"]}
        rows={Object.entries(stock.models)
          .sort((a, b) => b[1].f1 - a[1].f1)
          .map(([key, v]) => [
            <span className={key === model ? "font-semibold" : ""}>
              {names[key]}
            </span>,
            v.f1.toFixed(4),
            v.brier.toFixed(4),
          ])}
      />
    </article>
  );
  const results = Object.keys(stock.models)
    .map((key) => {
      const rows = Object.values(stocks).map((v) => v.models[key]);
      return {
        name: names[key],
        f1: rows.reduce((n, v) => n + v.f1, 0) / rows.length,
        brier: rows.reduce((n, v) => n + v.brier, 0) / rows.length,
      };
    })
    .sort((a, b) => b.f1 - a.f1);
  const prior =
    Object.values(stocks).reduce((n, v) => n + v.models[model].priorBrier, 0) /
    symbols.length;
  if (page === 0)
    return (
      <>
        <article>
          <h2>Can five-day stock forecasts survive trading costs?</h2>
          <p>
            Across {symbols.length} stocks, {results[0].name} led on macro F1 (
            {results[0].f1.toFixed(4)}).{" "}
            {results.every((v) => v.brier >= prior)
              ? "No model beat the training class frequencies on average Brier score."
              : "At least one model beat the training class frequencies on average Brier score."}{" "}
            The next question is whether trading those signals adds value after
            fees.
          </p>
          <div className="flex flex-wrap gap-x-6 mt-2">
            <a className="more" href="#model-lab">
              1 · Evaluate forecasts ↗
            </a>
            <a className="more" href="#strategies">
              2 · Explore strategies ↗
            </a>
            <a className="more" href="#backtest">
              3 · Test trading costs ↗
            </a>
          </div>
        </article>
        <div className="split">
          {scores}
          {forecast}
        </div>
        <div className="split">
          {market}
          {watch}
        </div>
      </>
    );
  if (page === 1)
    return (
      <>
        {market}
        <StatsRow
          items={[
            ["Period return", signed(price / close[0] - 1)],
            ["High", fmt(Math.max(...bars.map((r) => r[1])))],
            ["Low", fmt(Math.min(...bars.map((r) => r[2])))],
            [
              "Mean volume",
              (bars.reduce((t, r) => t + r[4], 0) / bars.length / 1e6).toFixed(
                1,
              ) + "M",
            ],
          ]}
        />
        <article>
          <div className="bar">
            <h2>Recent sessions</h2>
            <button
              onClick={() =>
                csvDownload(
                  symbol + "-prices",
                  ["Date", "Open", "High", "Low", "Close", "Volume"],
                  bars.map((b, i) => [dates[i], ...b]),
                )
              }
            >
              <Download size={16} />
              Export period
            </button>
          </div>
          <Table
            heads={["Session", "Open", "High", "Low", "Close", "Volume"]}
            rows={bars
              .slice(-10)
              .reverse()
              .map((b, i) => [
                dates[dates.length - i - 1],
                ...b.slice(0, 4).map(fmt),
                b[4].toLocaleString("en-US"),
              ])}
          />
        </article>
      </>
    );
  return (
    <>
      <article>
        <h2>Signal ranking</h2>
        <Table
          heads={["Stock", "Down", "Sideways", "Up", "Up − down", "Forecast"]}
          rows={ranked.map(({ s, p, score }) => [
            <button
              className="ticker"
              aria-pressed={symbol === s}
              onClick={() => pick(s)}
            >
              {s}
            </button>,
            ...p.map(pct),
            signed(score),
            signal(p),
          ])}
        />
        <p>
          Five-session direction using ±1% thresholds. The score subtracts down
          probability from up probability. The model outputs are uncalibrated.
        </p>
      </article>
      <article>
        <h2>{symbol} prediction history</h2>
        <Table
          heads={[
            "Decision",
            "Forecast",
            "Confidence",
            "5-day return",
            "Outcome",
          ]}
          rows={m.prob
            .slice(-15)
            .reverse()
            .map((probs, i) => {
              const idx = stock.dates.length - 1 - i,
                r =
                  i >= 5
                    ? stock.bars[idx + 5][3] / stock.bars[idx][3] - 1
                    : null;
              return [
                stock.dates[idx],
                signal(probs),
                pct(Math.max(...probs)),
                r === null ? "—" : signed(r),
                r === null
                  ? "Pending"
                  : r > 0.01
                    ? "Up"
                    : r < -0.01
                      ? "Down"
                      : "Sideways",
              ];
            })}
        />
      </article>
    </>
  );
}
