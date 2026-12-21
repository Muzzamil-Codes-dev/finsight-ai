import assert from "node:assert/strict";
import { chromium } from "playwright";
const base = process.env.APP_URL || "http://127.0.0.1:8000";
const browser = await chromium.launch({
  channel: process.env.BROWSER_CHANNEL || "chrome",
});
try {
  const p = await browser.newPage({
    colorScheme: "light",
    viewport: { width: 1440, height: 960 },
  });
  p.setDefaultTimeout(6000);
  const errors = [];
  p.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.on("response", (r) => {
    if (!r.ok() && r.status() !== 304 && r.status() !== 0)
      console.log("HTTP", r.status(), r.url());
  });
  const shot = async (name) => {
    if (process.env.PREVIEW_DIR)
      await p.screenshot({
        path: process.env.PREVIEW_DIR + "/" + name + ".png",
        fullPage: true,
      });
  };
  await p.goto(base);
  const btn = (name) => p.getByRole("button", { name, exact: true });
  const navigate = async (name) => {
    if (await btn("Open menu").isVisible()) await btn("Open menu").click();
    await p
      .getByRole("navigation")
      .getByRole("link", { name, exact: true })
      .click();
    await p.getByRole("heading", { name, exact: true, level: 1 }).waitFor();
    if (["Backtest", "Risk"].includes(name))
      await p.getByText("Save run").waitFor();
    await p.evaluate(() => document.fonts.ready);
  };
  await p.locator("canvas").first().waitFor();
  await p.waitForTimeout(300);
  await shot("overview");
  assert.equal(await p.locator("button.watchrow").count(), 7);
  await p.locator("button.watchrow").filter({ hasText: "MSFT" }).press("Enter");
  assert.equal(
    await p.getByLabel("Stock", { exact: true }).inputValue(),
    "MSFT",
  );
  await btn("Dark mode").click();
  await p.reload();
  await btn("Light mode").waitFor();
  assert.equal(await p.getAttribute("html", "data-theme"), "dark");
  await navigate("Markets");
  await p.getByLabel("Moving average").selectOption("20");
  await btn("All").click();
  const file = p.waitForEvent("download");
  await btn("Export period").click();
  assert.match((await file).suggestedFilename(), /MSFT/);
  await navigate("Signals");
  await p.getByText("Pending").first().waitFor();
  await navigate("Model lab");
  await p.getByLabel("Model", { exact: true }).selectOption("random_forest");
  await shot("model");
  await navigate("Features");
  await p.getByLabel("Sort features").selectOption("2");
  await navigate("Experiments");
  await p.getByLabel("ML approach").selectOption("LambdaRank");
  await p.getByLabel("Conventional rule").selectOption("Reversal");
  await p.getByText(/Holm-adjusted/).waitFor();
  await shot("study");
  assert.equal(await p.locator("tbody").first().locator("tr").count(), 11);
  await navigate("Backtest");
  await p.getByLabel("Strategy").selectOption("rank");
  await p.getByText("Equal-weight basket", { exact: true }).waitFor();
  await btn("Save run").click();
  await btn("Load").waitFor();
  await shot("backtest");
  await navigate("Risk");
  await btn("Remove").click();
  await navigate("Sentiment");
  await p.getByLabel("Source text").fill("Excellent profits\nTerrible losses");
  await btn("Analyse sentiment").click();
  await p.locator("section").first().waitFor();
  await navigate("Documents");
  await p.getByLabel("Question").fill("supply chain risks");
  await btn("Search documents").click();
  await p
    .getByText(/SAMPLE_10K_AAPL.txt/)
    .first()
    .waitFor();
  await btn("Light mode").click();
  await navigate("Strategies");
  await btn("Test an investment idea").click();
  await btn("Positions").waitFor({ timeout: 30000 });
  await shot("strategies");
  await btn("Positions").click();
  await p.getByLabel("Decision date").press("ArrowRight");
  await btn("Robustness").click();
  await p.getByText(/95% interval/).waitFor();
  for (const k of [
    "variance",
    "parity",
    "momentum",
    "reversal",
    "garch",
    "regime",
    "blend",
  ]) {
    const response = p.waitForResponse(
      (r) => r.url().includes("/api/strategies?kind=" + k),
      { timeout: 15000 },
    );
    await p.getByLabel("Strategy").selectOption(k);
    assert.equal((await response).status(), 200);
    await btn("Positions").waitFor();
  }
  const views = await p.locator("nav a").allInnerTexts();
  for (const width of [1440, 1100, 900, 768, 390, 320]) {
    await p.setViewportSize({ width, height: 860 });
    for (const name of views) {
      await navigate(name);
      if (width === 390 && name === "Overview") await shot("mobile");
      assert.ok(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        name + " " + width,
      );
    }
  }
  assert.deepEqual(errors, []);
  console.log(
    "Passed all views, 6 viewport widths, both themes, keyboard selection, export, saved simulations and local text tools.",
  );
} finally {
  await browser.close();
}
