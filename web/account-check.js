import { chromium } from "playwright";
import assert from "node:assert/strict";
const base = process.env.TEST_APP_URL;
if (!base)
  throw Error("Use an isolated TEST_APP_URL. This test registers an account.");
const b = await chromium.launch({ channel: "chrome" });
try {
  const p = await b.newPage();
  p.setDefaultTimeout(7000);
  p.on("pageerror", console.error);
  const click = async (name) =>
    p.getByRole("button", { name, exact: true }).click();
  const nav = async (name) =>
    p.getByRole("link", { name, exact: true }).first().click();
  await p.goto(base + "/#library");
  await click("Register");
  await p.locator("[name=name]").fill("demo" + Date.now());
  const password = "Test-password-123!";
  await p.locator("[name=password]").fill(password);
  await p.getByLabel("Confirm password").fill(password);
  await p.getByLabel("Email", { exact: true }).fill("browser@example.org");
  await p.getByLabel(/Image code/).fill("ABCDE");
  await click("Send code");
  await p.getByLabel("Email code").fill("12345678");
  await click("Create account");
  await click("MSFT");
  await p.getByLabel("Notes").fill("private note");
  await p.getByText(/Save workspace ·/).click();
  await p.getByText("Workspace saved.").waitFor();
  await nav("Overview");
  await p.reload();
  await p.locator(".watchrow").first().waitFor();
  assert.equal(await p.locator("button.watchrow").count(), 6);
  await nav("Backtest");
  await click("Save report");
  await p.getByText(/Saved · View in Library/).waitFor();
  await nav("Library");
  await click("Create link");
  const link = await p.getByLabel("Share link").inputValue();
  const guest = await b.newPage();
  guest.setDefaultTimeout(7000);
  await guest.goto(link);
  await guest.getByText(/Historical snapshot/).waitFor();
  assert.ok(!(await guest.innerText("body")).includes("private note"));
  await click("Revoke link");
  await p.getByText("Create link").waitFor();
  await guest.reload();
  await guest.getByText(/revoked/).waitFor();
  await click("Sign out");
  await p.getByText("Sign in to your library").waitFor();
  console.log("Account browser flow passed");
} finally {
  await b.close();
}
