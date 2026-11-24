import { chromium } from "playwright-core";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";

const [url, outputArg, mode = "local"] = process.argv.slice(2);
if (!url || !outputArg || !["local", "static"].includes(mode)) {
  throw new Error("Usage: node scripts/visual-qa.mjs URL OUTPUT_DIR local|static");
}

const output = resolve(outputArg);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
});
const context = await browser.newContext({
  viewport: { width: 1600, height: 1000 },
  deviceScaleFactor: 1,
});
const page = await context.newPage();
const apiRequests = [];
const externalRequests = [];
const pageErrors = [];
const consoleErrors = [];
const readyTimings = [];
const selectionTimings = [];
const contrastRatios = [];

page.on("request", (request) => {
  const target = new URL(request.url());
  const origin = new URL(url).origin;
  if (target.pathname.includes("/api/")) apiRequests.push(request.url());
  if (
    target.origin !== origin &&
    !request.url().startsWith("data:") &&
    !request.url().startsWith("blob:")
  )
    externalRequests.push(request.url());
});
page.on("pageerror", (error) => pageErrors.push(error.message));
page.on("console", (message) => {
  if (message.type() === "error") consoleErrors.push(message.text());
});

async function contrastRatio(selector) {
  return page
    .locator(selector)
    .first()
    .evaluate((node) => {
      const rgb = (value) => {
        const parts = value
          .match(/[\d.]+/g)
          ?.slice(0, 3)
          .map(Number);
        if (!parts || parts.length !== 3) throw new Error(`Could not parse color: ${value}`);
        return parts.map((channel) => {
          const normalized = channel / 255;
          return normalized <= 0.04045 ? normalized / 12.92 : ((normalized + 0.055) / 1.055) ** 2.4;
        });
      };
      const style = getComputedStyle(node);
      let backgroundNode = node;
      let background = style.backgroundColor;
      while (
        (background === "rgba(0, 0, 0, 0)" || background === "transparent") &&
        backgroundNode.parentElement
      ) {
        backgroundNode = backgroundNode.parentElement;
        background = getComputedStyle(backgroundNode).backgroundColor;
      }
      const [r1, g1, b1] = rgb(style.color);
      const [r2, g2, b2] = rgb(background);
      const foreground = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1;
      const backdrop = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2;
      return (Math.max(foreground, backdrop) + 0.05) / (Math.min(foreground, backdrop) + 0.05);
    });
}

async function requireContrast(selector, minimum, label) {
  const ratio = await contrastRatio(selector);
  if (ratio < minimum)
    throw new Error(`${label} contrast ${ratio.toFixed(2)} is below ${minimum}.`);
  contrastRatios.push({ label, ratio: Number(ratio.toFixed(2)) });
  return ratio;
}

async function loadTheme(theme) {
  const started = Date.now();
  await page.goto(url, { waitUntil: "networkidle" });
  await page
    .getByRole("heading", { name: /Begin with real project material|Explore prepared narratives/ })
    .waitFor();
  const example = page.getByRole("button", { name: /Load example project/ });
  if ((await example.count()) && (await example.isVisible())) {
    await example.click();
    await page.getByRole("heading", { name: "Explore prepared narratives" }).waitFor();
  }
  await page.evaluate((value) => localStorage.setItem("nlpsych-ui-theme", value), theme);
  await page.reload({ waitUntil: "networkidle" });
  await page.getByRole("heading", { name: "Explore prepared narratives" }).waitFor();
  await page.locator(".scatterlayer .point").first().waitFor({ state: "visible" });
  readyTimings.push({ theme, milliseconds: Date.now() - started });
  const applied = await page.locator("html").getAttribute("data-theme");
  if (applied !== theme) throw new Error(`Expected ${theme} theme, received ${applied}`);
  await requireContrast(".title-row h1", 4.5, `${theme} heading`);
  await requireContrast(".filters input", 4.5, `${theme} input`);
  await requireContrast(".theme-toggle", 4.5, `${theme} theme control`);
}

for (const theme of ["light", "dark"]) {
  await page.setViewportSize({ width: 1600, height: 1000 });
  await loadTheme(theme);

  const selectionStarted = Date.now();
  await page.getByRole("button", { name: "Select observation P087" }).click();
  await page
    .getByRole("complementary", { name: "Context inspector" })
    .getByRole("heading", { name: "P087" })
    .waitFor();
  selectionTimings.push({ theme, milliseconds: Date.now() - selectionStarted });
  // Python orders traces by group; P211 is the first point in the third trace.
  await page.locator(".scatterlayer .point").nth(12).click({ force: true });
  await page
    .getByRole("complementary", { name: "Context inspector" })
    .getByRole("heading", { name: "P211" })
    .waitFor();

  const figureBeforeThemeChange = await page.locator(".plotly-map").evaluate((node) => {
    const plot = node;
    return JSON.stringify({ data: plot.data, layout: plot.layout });
  });
  const toggle = page.getByRole("button", {
    name: `Switch to ${theme === "light" ? "dark" : "light"} theme`,
  });
  await page.locator(".skip-link").focus();
  await page.keyboard.press("Tab");
  if (!(await toggle.evaluate((node) => node === document.activeElement)))
    throw new Error("Theme toggle was not keyboard reachable.");
  const outline = await toggle.evaluate((node) => getComputedStyle(node).outlineStyle);
  if (outline === "none") throw new Error("Theme toggle has no visible keyboard focus outline.");
  await toggle.click();
  const figureAfterThemeChange = await page.locator(".plotly-map").evaluate((node) => {
    const plot = node;
    return JSON.stringify({ data: plot.data, layout: plot.layout });
  });
  if (figureBeforeThemeChange !== figureAfterThemeChange)
    throw new Error("UI theme changed rendered scientific Plotly data or layout.");
  await page.getByRole("button", { name: `Switch to ${theme} theme` }).click();
  await page.locator("#explorer-title").click();

  await page.screenshot({ path: `${output}/${mode}-${theme}-desktop-split.png`, fullPage: true });
  await page.getByRole("button", { name: "Toggle inspector" }).click();
  await page.getByRole("button", { name: "Restore context inspector" }).waitFor();
  await page.screenshot({
    path: `${output}/${mode}-${theme}-inspector-collapsed.png`,
    fullPage: true,
  });
  await page.getByRole("button", { name: "Restore context inspector" }).click();
  await page.getByRole("button", { name: "Open figure editor →" }).click();
  await page.getByRole("heading", { name: "Edit semantic-map presentation" }).waitFor();
  await page
    .getByLabel("Figure title")
    .fill(`${theme[0].toUpperCase()}${theme.slice(1)} theme QA presentation`);
  await page
    .getByRole("button", {
      name: mode === "local" ? "Regenerate with Python" : "Preview presentation",
    })
    .click();
  await page.locator("p.status").waitFor();
  await page.locator(".scatterlayer .point").first().waitFor({ state: "visible" });
  await requireContrast(".button.primary", 4.5, `${theme} primary button`);
  await page.screenshot({ path: `${output}/${mode}-${theme}-figure-editor.png`, fullPage: true });

  await page
    .getByRole("navigation", { name: "Project objects" })
    .getByRole("button")
    .first()
    .click();
  await page.getByRole("heading", { name: "Explore prepared narratives" }).waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Toggle project browser" }).click();
  await page
    .getByRole("navigation", { name: "Project objects" })
    .getByRole("button")
    .first()
    .click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: `${output}/${mode}-${theme}-narrow.png` });

  await page.reload({ waitUntil: "networkidle" });
  if ((await page.locator("html").getAttribute("data-theme")) !== theme)
    throw new Error(`${theme} preference did not persist after reload.`);
}

if (mode === "static" && apiRequests.length)
  throw new Error(`Static build made API calls: ${apiRequests.join(", ")}`);
if (externalRequests.length)
  throw new Error(`Unexpected external requests: ${externalRequests.join(", ")}`);
if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join("; ")}`);
if (consoleErrors.length) throw new Error(`Browser console errors: ${consoleErrors.join("; ")}`);

const runtime = await page.evaluate(() => {
  const navigation = performance.getEntriesByType("navigation")[0];
  const paints = Object.fromEntries(
    performance.getEntriesByType("paint").map((entry) => [entry.name, Math.round(entry.startTime)]),
  );
  return { navigation_duration_ms: navigation ? Math.round(navigation.duration) : null, paints };
});
console.log(
  JSON.stringify({
    mode,
    api_requests: apiRequests.length,
    external_requests: 0,
    screenshots: 8,
    page_errors: 0,
    console_errors: 0,
    ready_timings: readyTimings,
    selection_timings: selectionTimings,
    contrast_ratios: contrastRatios,
    final_navigation: runtime,
  }),
);
await browser.close();
