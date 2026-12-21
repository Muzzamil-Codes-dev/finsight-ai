import { useEffect, useRef, useState } from "react";
import {
  createChart,
  AreaSeries,
  CandlestickSeries,
  LineSeries,
  ColorType,
} from "lightweight-charts";
export function Chart({
  dates,
  values,
  compare,
  bars,
  dark,
}: {
  dates: string[];
  values: number[];
  compare?: number[];
  bars?: number[][];
  dark: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [hover, set] = useState("");
  useEffect(() => {
    set("");
    const chart = createChart(ref.current!, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: dark ? "#bec7bf" : "#536058",
        fontFamily: "Inter Variable",
      },
      grid: {
        vertLines: { visible: false },
        horzLines: { color: dark ? "#354038" : "#ecebe4" },
      },
      rightPriceScale: { borderVisible: false },
      timeScale: {
        borderVisible: false,
        fixLeftEdge: true,
        fixRightEdge: true,
      },
      handleScroll: { vertTouchDrag: false },
    });
    const color = dark ? "#b4d39e" : "#49673e";
    const opts = { priceLineVisible: false, lastValueVisible: false };
    if (bars) {
      const c = chart.addSeries(CandlestickSeries, {
        ...opts,
        upColor: color,
        downColor: "#E8412C",
        borderVisible: false,
        wickUpColor: color,
        wickDownColor: "#E8412C",
      });
      c.setData(
        bars.map(([open, high, low, close], i) => ({
          time: dates[i],
          open,
          high,
          low,
          close,
        })),
      );
    } else {
      const line = chart.addSeries(AreaSeries, {
        ...opts,
        lineWidth: 2,
        lineColor: color,
        topColor: "#9CAF8866",
        bottomColor: "#9CAF8805",
      });
      line.setData(values.map((value, i) => ({ time: dates[i], value })));
    }
    if (compare)
      chart
        .addSeries(LineSeries, { ...opts, color: "#e8412c", lineWidth: 2 })
        .setData(
          compare.flatMap((value, i) =>
            Number.isFinite(value) ? [{ time: dates[i], value }] : [],
          ),
        );
    chart.timeScale().fitContent();
    chart.subscribeCrosshairMove((e) => {
      const i = Number(e.logical);
      set(
        e.time && dates[i]
          ? dates[i] +
              "   " +
              (bars
                ? ["O", "H", "L", "C"]
                    .map((k, j) => k + " " + bars[i][j].toFixed(2))
                    .join("  ")
                : values[i].toFixed(2) +
                  (compare && Number.isFinite(compare[i])
                    ? "  /  " + compare[i].toFixed(2)
                    : ""))
          : "",
      );
    });
    return () => chart.remove();
  }, [dates, values, compare, bars, dark]);
  return (
    <>
      <div className="h-7 text-xs muted">
        {hover || "Move across the chart to inspect a session"}
      </div>
      <div ref={ref} className="h-72 min-w-0 chart-host" />
    </>
  );
}
