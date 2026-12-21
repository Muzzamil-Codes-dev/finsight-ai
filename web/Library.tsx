import { createContext, useContext, useState, useEffect } from "react";
import { Chart } from "./Chart";
import {
  StatsRow,
  type Run,
  type Context,
  pct,
  fmt,
  last,
  names,
} from "./shared";
type Item = {
  id: number;
  kind: string;
  title: string;
  workspace: string | null;
  created: number;
  link: string | null;
};
type Library = { name: string | null; items: Item[] };
type Space = {
  watch: string[];
  symbol: string;
  model: string;
  title: string;
  notes: string;
};
export const Session = createContext<{
  user: Library;
  refresh: () => Promise<void>;
  watch: string[];
}>({ user: { name: null, items: [] }, refresh: async () => {}, watch: [] });
export async function request(
  path = "",
  body?: object,
  method = body ? "POST" : "GET",
) {
  const r = await fetch("/api/account" + path, {
    method,
    headers: { "Content-Type": "application/json", "X-FinSight": "1" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json();
  if (!r.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Check your input and try again.",
    );
  return data;
}
export function useLibrary(stocks: Context["stocks"]) {
  const [user, set] = useState<Library>({ name: null, items: [] });
  const [space, edit] = useState<Space>({
    title: "My watchlist",
    notes: "",
    watch: Object.keys(stocks),
    symbol: "",
    model: "",
  });
  const refresh = async () => set(await request());
  return { user, refresh, space, edit, set };
}
export const accountsEnabled = import.meta.env.VITE_ACCOUNTS === "true";
export function Save({ params }: { params: string }) {
  const { user, refresh } = useContext(Session);
  const [state, status] = useState("");
  useEffect(() => status(""), [params]);
  if (!accountsEnabled) return null;
  if (!user.name)
    return (
      <a className="more" href="#library">
        Sign in to share ↗
      </a>
    );
  return (
    <div>
      <button
        disabled={state === "Saving…"}
        onClick={async () => {
          status("Saving…");
          try {
            await request(
              "/report",
              Object.fromEntries(new URLSearchParams(params)),
            );
            await refresh();
            status("Saved");
          } catch (e) {
            status(String(e));
          }
        }}
      >
        Save report
      </button>{" "}
      {state === "Saved" ? (
        <a className="more" href="#library">
          Saved · View in Library ↗
        </a>
      ) : (
        <small role="status">{state}</small>
      )}
    </div>
  );
}
export function Report({ path }: { path: string }) {
  const [data, show] = useState<{
      title: string;
      settings: Record<string, string>;
      run: Run;
    }>(),
    [error, fail] = useState("");
  useEffect(() => {
    request(path)
      .then(show)
      .catch((e) => fail(String(e)));
  }, [path]);
  if (!data) return <p role="status">{error || "Opening report…"}</p>;
  const { run: r, settings: s } = data;
  return (
    <article>
      <div className="bar">
        <h2>{data.title}</h2>
        <button onClick={() => window.print()}>Print / PDF</button>
      </div>
      <p>
        {r.dates[0]} – {last(r.dates)} · Historical snapshot · Read only
      </p>
      <StatsRow
        items={[
          ["Net return", pct(r.strategy.total)],
          ["Benchmark", pct(r.benchmark.total)],
          ["Sharpe", fmt(r.strategy.sharpe)],
          ["Max drawdown", pct(r.strategy.drawdown)],
        ]}
      />
      <div className="legend">
        <span>Strategy · $10,000</span>
        <span>
          {s.kind || s.strategy === "rank" ? "Equal weight" : "Buy and hold"}
        </span>
      </div>
      <Chart
        dates={r.dates}
        values={r.strategy.curve.map((v) => v * 10000)}
        compare={r.benchmark.curve.map((v) => v * 10000)}
        dark={document.documentElement.dataset.theme === "dark"}
      />
      <p>
        {Object.entries(s)
          .map(([k, v]) => k + " = " + v)
          .join(" · ")}
      </p>
      <p>
        Signals at close, execution at the next open. Cost and annual borrow in
        basis points. Returns are simulated. The 95% block interval for
        annualised excess return spans {r.interval.map(pct).join(" to ")}.
      </p>
    </article>
  );
}
export function Account({
  ctx,
  lib,
}: {
  ctx: Context;
  lib: ReturnType<typeof useLibrary>;
}) {
  const { user, refresh, space, edit } = lib;
  const [register, signup] = useState(false),
    [msg, say] = useState(""),
    [view, open] = useState(0),
    [busy, wait] = useState(false);
  async function act(fn: () => Promise<void>) {
    wait(true);
    say("");
    try {
      await fn();
    } catch (e) {
      say(String(e));
    } finally {
      wait(false);
    }
  }
  const message = <p role="status">{busy ? "Working…" : msg}</p>;
  if (!user.name)
    return (
      <article>
        <h2>{register ? "Create an account" : "Sign in to your library"}</h2>
        <p>
          Keep watchlists, research notes and reports on this server. Guest runs
          stay in this browser.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            const data = Object.fromEntries(new FormData(e.currentTarget));
            act(async () => {
              await request("/auth/" + (register ? "register" : "login"), data);
              location.reload();
            });
          }}
        >
          <label>
            Username
            <input
              name="name"
              autoComplete="username"
              required
              pattern="[A-Za-z0-9_\-]{3,32}"
              placeholder="3–32 letters, digits, underscores or hyphens"
            />
          </label>
          <label>
            Password
            <input
              type="password"
              name="password"
              autoComplete={register ? "new-password" : "current-password"}
              required
              minLength={12}
              maxLength={128}
              placeholder="At least 12 characters"
            />
          </label>
          <div className="flex flex-wrap gap-2">
            <button className="primary" disabled={busy}>
              {register ? "Create account" : "Sign in"}
            </button>
            <button
              type="button"
              onClick={() => {
                signup(!register);
                say("");
              }}
            >
              {register ? "Back to sign in" : "Register"}
            </button>
          </div>
        </form>
        {message}
      </article>
    );
  return (
    <>
      <article>
        <div className="bar">
          <h2>{user.name} · Private workspace</h2>
          <button
            onClick={() =>
              act(async () => {
                await request("/logout", {});
                location.reload();
              })
            }
          >
            Sign out
          </button>
        </div>
        <p>
          Choose stocks for Overview. Each save adds a version with your current
          stock, model and private notes. Your newest workspace loads on
          sign-in.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            act(async () => {
              await request("/workspace", {
                ...space,
                symbol: ctx.symbol,
                model: ctx.model,
              });
              await refresh();
              say("Workspace saved.");
            });
          }}
        >
          <input
            aria-label="Workspace name"
            required
            maxLength={80}
            value={space.title}
            onChange={(e) => edit({ ...space, title: e.target.value })}
          />
          <div className="flex flex-wrap gap-2">
            {Object.keys(ctx.stocks).map((s) => (
              <button
                type="button"
                key={s}
                aria-pressed={space.watch.includes(s)}
                onClick={() =>
                  edit({
                    ...space,
                    watch: space.watch.includes(s)
                      ? space.watch.filter((v) => v !== s)
                      : [...space.watch, s],
                  })
                }
              >
                {s}
              </button>
            ))}
          </div>
          <textarea
            aria-label="Notes"
            placeholder="Research question, assumptions or observations"
            maxLength={4000}
            value={space.notes}
            onChange={(e) => edit({ ...space, notes: e.target.value })}
          />
          <button className="primary" disabled={busy || !space.watch.length}>
            Save workspace · {ctx.symbol} / {names[ctx.model]}
          </button>
        </form>
        {message}
      </article>
      <article>
        <h2>Workspaces and experiment history</h2>
        <p>
          Save reports from Strategies or Backtest. Anyone with a shared link
          and access to this server can read that snapshot. Localhost links work
          only on this computer.
        </p>
        {user.items.map((i) => {
          const url = location.origin + "/#report/" + i.link;
          return (
            <section className="border-t py-4 mt-4" key={i.id}>
              <div className="bar">
                <div>
                  <b>{i.title}</b>
                  <small className="block">
                    {new Date(i.created * 1000).toLocaleString()} ·{" "}
                    {i.link ? "Shared" : "Private"}
                  </small>
                </div>
                <div className="flex flex-wrap gap-2">
                  {i.workspace ? (
                    <button
                      onClick={() => {
                        const v = JSON.parse(i.workspace!);
                        edit(v);
                        ctx.pick(v.symbol);
                        ctx.choose(v.model);
                        location.hash = "overview";
                      }}
                    >
                      Restore
                    </button>
                  ) : (
                    <>
                      <button onClick={() => open(view === i.id ? 0 : i.id)}>
                        {view === i.id ? "Close" : "View report"}
                      </button>
                      <button
                        disabled={busy}
                        onClick={() =>
                          act(async () => {
                            await request(
                              "/report/" +
                                i.id +
                                "/" +
                                (i.link ? "revoke" : "share"),
                              {},
                            );
                            await refresh();
                          })
                        }
                      >
                        {i.link ? "Revoke link" : "Create link"}
                      </button>
                    </>
                  )}
                  <button
                    onClick={() => {
                      if (
                        confirm("Delete this saved item and revoke any link?")
                      )
                        act(async () => {
                          await request("/items/" + i.id, undefined, "DELETE");
                          await refresh();
                        });
                    }}
                  >
                    Delete
                  </button>
                </div>
              </div>
              {i.link && (
                <div className="flex gap-2 mt-2">
                  <input
                    aria-label="Share link"
                    value={url}
                    readOnly
                    onFocus={(e) => e.target.select()}
                  />
                  <button
                    onClick={() =>
                      act(async () => {
                        await navigator.clipboard.writeText(url);
                        say("Link copied.");
                      })
                    }
                  >
                    Copy link
                  </button>
                </div>
              )}
              {view === i.id && <Report path={"/report/" + i.id} />}
            </section>
          );
        })}
      </article>
    </>
  );
}
