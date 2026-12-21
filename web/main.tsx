import { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  ChartCandlestick,
  Activity,
  FlaskConical,
  SlidersHorizontal,
  History,
  ChartNoAxesCombined,
  ShieldCheck,
  MessagesSquare,
  BookOpen,
  Moon,
  Sun,
  Menu,
  ArrowUpRight,
} from "lucide-react";
import { Strategies } from "./Strategies";
import { Guide } from "./Guide";
import { Layers } from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
const views = [
  "Overview",
  "Markets",
  "Signals",
  "Model lab",
  "Features",
  "Experiments",
  "Backtest",
  "Risk",
  "Sentiment",
  "Documents",
  "Strategies",
];
const icons = [
  LayoutDashboard,
  ChartCandlestick,
  Activity,
  FlaskConical,
  SlidersHorizontal,
  History,
  ChartNoAxesCombined,
  ShieldCheck,
  MessagesSquare,
  BookOpen,
  Layers,
];
import { type Universe, names, last } from "./shared";
import { Markets } from "./Markets";
import { Lab } from "./Lab";
import { Portfolio } from "./Portfolio";
import { TextLab } from "./TextLab";
import { X, CalendarDays } from "lucide-react";

const fragment = (s: string) => "#" + s.toLowerCase().replace(" ", "-");
const current = () =>
  Math.max(
    0,
    views.findIndex((s) => fragment(s) === location.hash),
  );
const groups: Record<number, string> = {
  0: "Workspace",
  3: "Research",
  10: "Portfolio",
  8: "Text analysis",
};
function App({ stocks }: { stocks: Universe }) {
  const symbols = Object.keys(stocks);
  const [symbol, pick] = useState(
    symbols.includes(localStorage.stock) ? localStorage.stock : symbols[0],
  );
  const [model, choose] = useState(
    Object.hasOwn(names, localStorage.model) ? localStorage.model : "lightgbm",
  );
  const [page, go] = useState(current),
    [open, toggle] = useState(false);
  const [dark, theme] = useState(
    (localStorage.theme ??
      (matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light")) === "dark",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = localStorage.theme = dark
      ? "dark"
      : "light";
  }, [dark]);
  useEffect(() => {
    localStorage.stock = symbol;
    localStorage.model = model;
  }, [symbol, model]);
  useEffect(() => {
    const change = () => {
      go(current());
      toggle(false);
      window.scrollTo(0, 0);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") toggle(false);
    };
    window.addEventListener("hashchange", change);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("hashchange", change);
      window.removeEventListener("keydown", esc);
    };
  }, []);
  const ctx = { symbol, pick, model, choose, stocks, dark, page };
  return (
    <div className="shell">
      <a
        className="skip"
        href="#content"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("content")?.focus();
        }}
      >
        Skip to research
      </a>
      {open && (
        <button
          className="scrim"
          aria-label="Close menu"
          onClick={() => toggle(false)}
        />
      )}
      <aside className={open ? "active" : ""} id="nav">
        <div className="brand">
          <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
            <path fill="currentColor" d="M1 3H33L27 11H1ZM1 14H23L17 22H1Z" />
            <path fill="#e8412c" d="M1 25H13L7 33H1Z" />
          </svg>
          FinSight
          <button
            className="mobile ml-auto"
            aria-label="Dismiss"
            onClick={() => toggle(false)}
          >
            <X />
          </button>
        </div>
        <nav aria-label="Primary">
          {[0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9].map((i) => {
            const s = views[i];
            const Icon = icons[i];
            return (
              <div key={s}>
                {groups[i] && <div className="group-title">{groups[i]}</div>}
                <a
                  href={fragment(s)}
                  aria-current={page === i ? "page" : undefined}
                  onClick={() => toggle(false)}
                >
                  <Icon size={18} strokeWidth={1.7} />
                  {s}
                </a>
              </div>
            );
          })}
        </nav>
        <button
          className="theme"
          aria-label={dark ? "Light mode" : "Dark mode"}
          onClick={() => theme(!dark)}
        >
          {dark ? <Sun size={18} /> : <Moon size={18} />}
          {dark ? "Light mode" : "Dark mode"}
          <span className="switch">
            <i />
          </span>
        </button>
      </aside>
      <main id="content" tabIndex={-1}>
        <header>
          <div className="flex gap-3 items-center">
            <button
              aria-label="Open menu"
              aria-expanded={open}
              aria-controls="nav"
              className="mobile"
              onClick={() => toggle(true)}
            >
              <Menu />
            </button>
            <h1>{views[page]}</h1>
          </div>
          {page < 8 && (
            <div className="selectors">
              <select
                value={symbol}
                aria-label="Stock"
                onChange={(e) => pick(e.target.value)}
              >
                {symbols.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <select
                value={model}
                aria-label="Model"
                onChange={(e) => choose(e.target.value)}
              >
                {Object.entries(names).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>
            </div>
          )}
        </header>
        {(page < 8 || page === 10) && (
          <div className="date">
            <CalendarDays size={15} />
            Through{" "}
            {new Date(
              last(stocks[symbol].dates) + "T00:00:00",
            ).toLocaleDateString("en-GB", {
              day: "numeric",
              month: "short",
              year: "numeric",
            })}
            <span>·</span> Daily close
          </div>
        )}
        <div className="stack">
          <Guide key={"guide-"+page} page={page} />
          {page < 3 ? (
            <Markets {...ctx} />
          ) : page < 6 ? (
            <Lab {...ctx} />
          ) : page < 8 ? (
            <Portfolio {...ctx} />
          ) : page === 10 ? (
            <Strategies model={model} choose={choose} dark={dark} />
          ) : (
            <TextLab key={page} docs={page === 9} />
          )}
        </div>
        <footer>
          FinSight &nbsp; / &nbsp;{" "}
          {page < 8 || page === 10
            ? "Adjusted prices via Yahoo Finance · Historical research only"
            : "Local text analysis"}
          {(page < 8 || page === 10) && (
            <a
              href="https://www.tradingview.com/"
              target="_blank"
              rel="noreferrer"
            >
              Lightweight Charts™ © 2026 TradingView, Inc.
            </a>
          )}
          <a href="/docs" target="_blank" rel="noreferrer">
            API reference <ArrowUpRight size={14} />
          </a>
        </footer>
      </main>
    </div>
  );
}
const root = createRoot(document.getElementById("root")!);
root.render(
  <div role="status" className="p-8">
    Loading research data…
  </div>,
);
fetch("/api/workspace")
  .then(async (r) => {
    if (!r.ok) throw Error();
    return r.json();
  })
  .then((stocks) => root.render(<App stocks={stocks} />))
  .catch(() =>
    root.render(
      <main className="p-8">
        <h1>Research data unavailable</h1>
        <p>
          Run Start FinSight.command from the repository to build the snapshot
          and start the local API.
        </p>
        <button className="primary" onClick={() => location.reload()}>
          Try again
        </button>
      </main>,
    ),
  );
