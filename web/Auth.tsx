import { useEffect, useState } from "react";
import { request } from "./Library";
type Mode = "login" | "register" | "reset" | "attach";
export function Auth({ attach = false }: { attach?: boolean }) {
  const [mode, change] = useState<Mode>(attach ? "attach" : "login"),
    [name, setName] = useState(""),
    [email, setEmail] = useState(""),
    [password, setPassword] = useState(""),
    [confirm, match] = useState(""),
    [shown, toggle] = useState(false),
    [available, check] = useState(""),
    [captcha, image] = useState<{
      image: string;
      token: string;
      local: boolean;
    }>(),
    [answer, solve] = useState(""),
    [ticket, issue] = useState(""),
    [code, verify] = useState(""),
    [msg, say] = useState(""),
    [busy, wait] = useState(false);
  const login = mode === "login",
    register = mode === "register";
  const refresh = () => {
    solve("");
    image(undefined);
    request("/captcha")
      .then(image)
      .catch(() => say("Cannot load challenge. Try refreshing."));
  };
  useEffect(() => {
    refresh();
  }, [mode]);
  useEffect(() => {
    check("");
    if (!register || !name) return;
    if (!/^[a-z0-9_-]{3,32}$/i.test(name)) {
      check("Use 3–32 letters, numbers, hyphens or underscores.");
      return;
    }
    let active = true;
    const t = setTimeout(
      () =>
        request("/available?name=" + encodeURIComponent(name))
          .then((v) => {
            if (active)
              check(v.available ? "Username available" : "Username taken");
          })
          .catch(() => {}),
      300,
    );
    return () => {
      active = false;
      clearTimeout(t);
    };
  }, [name, mode]);
  const rules: [string, boolean][] = [
    [
      "12–128 characters",
      Array.from(password).length >= 12 && Array.from(password).length <= 128,
    ],
    ["Uppercase", /\p{Lu}/u.test(password)],
    ["Lowercase", /\p{Ll}/u.test(password)],
    ["Number", /\p{Nd}/u.test(password)],
    ["Special character", /[^\p{L}\p{N}\s]/u.test(password)],
  ];
  const valid =
    attach || login || (rules.every(([, ok]) => ok) && password === confirm);
  function reset(m: Mode) {
    change(m);
    issue("");
    verify("");
    say("");
    setPassword("");
    match("");
    toggle(false);
  }
  async function submit() {
    wait(true);
    say("");
    try {
      const proof = { token: captcha?.token, answer };
      if (!login && !ticket) {
        const result = await request("/code", {
          email,
          purpose: attach ? "register" : mode,
          ...proof,
        });
        issue(result.ticket);
        say("If eligible, a code was issued. It expires in 10 minutes.");
        return;
      }
      const data = login
        ? { name, password, ...proof }
        : {
            email,
            ticket,
            code,
            ...(register ? { name } : {}),
            ...(!attach ? { password } : {}),
          };
      await request(attach ? "/attach" : "/auth/" + mode, data);
      if (mode === "reset") {
        reset("login");
        say("Password updated. Sign in with your new password.");
      } else location.reload();
    } catch (e) {
      say((e as Error).message);
      if (!ticket) refresh();
    } finally {
      wait(false);
    }
  }
  return (
    <article>
      <h2>
        {
          {
            register: "Create an account",
            login: "Sign in to your library",
            reset: "Reset password",
            attach: "Verify your email for password recovery",
          }[mode]
        }
      </h2>
      <p>
        {login
          ? "Access your watchlist, notes and saved reports."
          : "Verify your email with a one-time code."}
      </p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        {(login || register) && (
          <label>
            Username
            <input
              name="name"
              autoComplete="username"
              required
              value={name}
              maxLength={32}
              onChange={(e) => setName(e.target.value)}
            />
            <small aria-live="polite">{available}</small>
          </label>
        )}
        {!login && (
          <label>
            Email
            <input
              type="email"
              autoComplete="email"
              required
              readOnly={!!ticket}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
        )}
        {(login || register || (ticket && !attach)) && (
          <>
            <label>
              Password
              <input
                type={shown ? "text" : "password"}
                name="password"
                autoComplete={login ? "current-password" : "new-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                maxLength={128}
              />
            </label>
            {!login && (
              <>
                <div className="flex flex-wrap gap-3" aria-live="polite">
                  {rules.map(([r, ok]) => (
                    <small className={ok ? "gain" : ""} key={r}>
                      {ok ? "✓" : "○"} {r}
                    </small>
                  ))}
                </div>
                <label>
                  Confirm password
                  <input
                    type={shown ? "text" : "password"}
                    required
                    autoComplete="new-password"
                    value={confirm}
                    onChange={(e) => match(e.target.value)}
                  />
                  {confirm && (
                    <small>
                      {password === confirm
                        ? "Passwords match"
                        : "Passwords do not match"}
                    </small>
                  )}
                </label>
              </>
            )}
            <button type="button" onClick={() => toggle(!shown)}>
              {shown ? "Hide" : "Show"} password
            </button>
          </>
        )}
        {ticket ? (
          <label>
            Email code
            <input
              autoComplete="one-time-code"
              inputMode="numeric"
              pattern="[0-9]{8}"
              required
              value={code}
              onChange={(e) => verify(e.target.value)}
            />
          </label>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2">
              {captcha && (
                <img
                  alt="CAPTCHA challenge"
                  src={"data:image/png;base64," + captcha.image}
                />
              )}
              <button type="button" onClick={refresh}>
                New image
              </button>
            </div>
            <label>
              Image code · case insensitive
              <input
                autoComplete="off"
                required
                value={answer}
                onChange={(e) => solve(e.target.value)}
              />
            </label>
          </>
        )}
        {!login && captcha?.local && (
          <small>
            Local email preview only. Open the newest .eml file in the project’s
            results/outbox folder. No email will be sent.
          </small>
        )}
        <div className="flex flex-wrap gap-2">
          <button
            className="primary"
            disabled={
              busy ||
              !valid ||
              (register && available !== "Username available") ||
              (!ticket && !captcha)
            }
          >
            {busy
              ? "Working…"
              : login
                ? "Sign in"
                : !ticket
                  ? "Send code"
                  : attach
                    ? "Verify email"
                    : register
                      ? "Create account"
                      : "Reset password"}
          </button>
          {ticket && (
            <button
              type="button"
              onClick={() => {
                issue("");
                verify("");
                say("");
                refresh();
              }}
            >
              Request another code
            </button>
          )}
          {!attach &&
            (login ? (
              <>
                <button type="button" onClick={() => reset("register")}>
                  Register
                </button>
                <button type="button" onClick={() => reset("reset")}>
                  Forgot password?
                </button>
              </>
            ) : (
              <button type="button" onClick={() => reset("login")}>
                Back to sign in
              </button>
            ))}
        </div>
      </form>
      <p role="status">{msg}</p>
    </article>
  );
}
