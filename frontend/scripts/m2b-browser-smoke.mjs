import { chromium } from "playwright-core";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const [url, outputArg, mode = "local"] = process.argv.slice(2);
if (!url || !outputArg || !["local", "static"].includes(mode))
  throw new Error("Usage: node scripts/m2b-browser-smoke.mjs URL OUTPUT_DIR local|static");
const output = resolve(outputArg);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
});
const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page = await context.newPage();
const requests = [];
const errors = [];
page.on("request", (request) => requests.push({ method: request.method(), url: request.url() }));
page.on("pageerror", (error) => errors.push(error.message));
const expect = (value, message) => {
  if (!value) throw new Error(message);
};
const shot = (name, fullPage = true) =>
  page.screenshot({ path: `${output}/${mode}-${name}.png`, fullPage });
const nav = () => page.getByRole("navigation", { name: "Project objects" });
const addPanel = async (query, name) => {
  await page.getByRole("button", { name: "Add panel" }).click();
  const chooser = page.locator(".stack-chooser");
  await chooser.getByLabel("Find an object or activity").fill(query);
  await chooser.getByRole("button", { name }).click();
};

await page.goto(url, { waitUntil: "networkidle" });
const acquire = page.getByRole("button", { name: /Load example project/ });
const explorer = page.getByRole("heading", { name: "Explore prepared narratives" });
await Promise.race([acquire.waitFor({ timeout: 120000 }), explorer.waitFor({ timeout: 120000 })]);
if (await acquire.isVisible()) await acquire.click();
await explorer.waitFor({ timeout: 120000 });
expect(
  (await page.getByRole("button", { name: "Focus", exact: true }).getAttribute("aria-pressed")) ===
    "true",
  "Focus is not the default mode.",
);
await shot("focus-default");

const parentButton = nav().getByRole("button", {
  name: /^Synthetic three-outcome prediction Prediction Experiment/,
});
expect((await parentButton.count()) === 1, "Experiment parent is not represented exactly once.");
expect(
  (await nav()
    .getByRole("button", { name: /Synthetic three-outcome prediction · GAD_Total/ })
    .count()) === 0,
  "Nested outcome leaked into the top-level browser.",
);
await parentButton.click();
await page.locator('[data-viewer-type="prediction_experiment"]').waitFor();
expect(
  (await page.locator(".viewer-figure").count()) === 0,
  "Experiment parent duplicates a child figure.",
);
await page.getByRole("button", { name: /Open outcome · .*GAD_Total/ }).click();
await page.locator('[data-viewer-type="prediction"]').waitFor();
await page.locator(".viewer-plot .scatterlayer .point").first().waitFor({ state: "visible" });
expect(
  (await page.getByText(/Non-grouped cross-validation demonstrates software behavior/).count()) >=
    1,
  "Synthetic repeated-individual caveat is missing.",
);
await shot("nested-outcome");

await nav()
  .getByRole("button", { name: /^Prepared narrative representation/ })
  .click();
await page.locator('[data-viewer-type="representation"]').waitFor();
await page.getByRole("button", { name: /View saved map · Prepared PCA projection/ }).click();
await page.locator('[data-viewer-type="projection"]').waitFor();
expect(
  (await page.getByRole("button", { name: /View source representation/ }).count()) >= 1,
  "Projection does not link back to its exact representation.",
);

await nav()
  .getByRole("button", { name: /^synthetic_narratives.csv/ })
  .click();
await explorer.waitFor();
const postsBeforeLayout = requests.filter((request) => request.method === "POST").length;
await page.getByRole("button", { name: "Stack" }).click();
await page.getByRole("heading", { name: "Stack", exact: true }).waitFor();
await addPanel("PCA projection", /Prepared PCA projection/);
await addPanel("internal consistency", /Synthetic anxiety internal consistency/);
if (mode === "local") await addPanel("Measures", /Measures.*Score scales/);
const panelCount = await page.locator(".stack-panel").count();
expect(panelCount >= (mode === "local" ? 4 : 3), "Required mixed Stack panels were not added.");
const projectionHeader = page
  .locator(".stack-panel")
  .filter({ hasText: "Prepared PCA projection" })
  .locator(".stack-panel-header");
await projectionHeader.locator(".stack-panel-title").click();
expect(
  (await projectionHeader.locator(".stack-panel-title").getAttribute("aria-expanded")) === "false",
  "Panel did not collapse.",
);
await projectionHeader.getByRole("button", { name: /Move Prepared PCA projection up/ }).click();
await projectionHeader.locator(".stack-panel-title").click();
await page
  .locator(".stack-panel")
  .filter({ hasText: "Prepared PCA projection" })
  .locator(".viewer-plot .scatterlayer .point")
  .first()
  .waitFor({ state: "visible" });
expect(
  requests.filter((request) => request.method === "POST").length === postsBeforeLayout,
  "Stack layout operations triggered computation.",
);
await page.getByRole("button", { name: "Switch to dark theme" }).click();
await shot("stack-mixed");

await page.setViewportSize({ width: 390, height: 844 });
await shot("stack-narrow", false);
await page.getByRole("button", { name: "Focus", exact: true }).focus();
await page.keyboard.press("Enter");
expect(
  (await page.getByRole("button", { name: "Focus", exact: true }).getAttribute("aria-pressed")) ===
    "true",
  "Keyboard did not return to Focus.",
);

const origin = new URL(url).origin;
const external = requests.filter((request) => {
  const target = new URL(request.url);
  return (
    target.origin !== origin && !request.url.startsWith("data:") && !request.url.startsWith("blob:")
  );
});
const apiRequests = requests.filter((request) => new URL(request.url).pathname.startsWith("/api/"));
if (mode === "static") expect(apiRequests.length === 0, "Static mode made API requests.");
expect(
  external.length === 0,
  `Unexpected external requests: ${external.map((item) => item.url).join(", ")}`,
);
expect(errors.length === 0, `Page errors: ${errors.join("; ")}`);
const evidence = {
  mode,
  panels_tested: panelCount,
  total_requests: requests.length,
  api_requests: apiRequests.length,
  post_requests: requests.filter((request) => request.method === "POST").length,
  layout_post_requests:
    requests.filter((request) => request.method === "POST").length - postsBeforeLayout,
  external_requests: external.length,
  page_errors: errors.length,
};
await writeFile(
  `${output}/${mode}-m2b-browser-evidence.json`,
  `${JSON.stringify(evidence, null, 2)}\n`,
);
console.log(JSON.stringify(evidence));
await browser.close();
