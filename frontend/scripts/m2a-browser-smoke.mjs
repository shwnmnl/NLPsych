import { chromium } from "playwright-core";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const [url, outputArg, mode = "local"] = process.argv.slice(2);
if (!url || !outputArg || !["local", "static"].includes(mode))
  throw new Error("Usage: node scripts/m2a-browser-smoke.mjs URL OUTPUT_DIR local|static");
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
const expect = (condition, message) => {
  if (!condition) throw new Error(message);
};
const shot = (name, fullPage = true) =>
  page.screenshot({ path: `${output}/${mode}-${name}.png`, fullPage });
const browserNav = () => page.getByRole("navigation", { name: "Project objects" });
const open = async (name) => {
  await browserNav().getByRole("button", { name }).click();
  await page.locator("#object-title").waitFor();
};

await page.goto(url, { waitUntil: "networkidle" });
const acquire = page.getByRole("button", { name: /Load example project/ });
const explorerHeading = page.getByRole("heading", { name: "Explore prepared narratives" });
await Promise.race([
  acquire.waitFor({ timeout: 120000 }),
  explorerHeading.waitFor({ timeout: 120000 }),
]);
if (await acquire.isVisible()) await acquire.click();
await explorerHeading.waitFor({ timeout: 120000 });
const postsBefore = requests.filter((item) => item.method === "POST").length;

await open(/^Prepared narrative representation/);
expect(
  (await page.locator('[data-viewer-type="representation"]').count()) === 1,
  "Representation did not use its specialized viewer.",
);
expect(
  (await page.getByText("deterministic-synthetic-feature-fixture", { exact: true }).count()) >= 1,
  "Prepared representation identity missing.",
);
await shot("representation-light");

await open(/^Prepared PCA projection/);
expect(
  (await page.locator('[data-viewer-type="projection"]').count()) === 1,
  "Projection did not use its specialized viewer.",
);
await page.locator(".viewer-plot .scatterlayer .point").first().waitFor({ state: "visible" });
expect(
  (await page.getByText(/does not refit the projection/).count()) === 1,
  "Projection no-refit statement missing.",
);
await shot("projection-light");

await open(/^Synthetic anxiety internal consistency/);
expect(
  (await page.locator('[data-viewer-type="reliability"]').count()) === 1,
  "Reliability did not use its specialized viewer.",
);
expect(
  (await page.getByText("Not computed", { exact: true }).count()) === 1,
  "Absent omega was not labeled as not computed.",
);
await page.getByRole("button", { name: "Switch to dark theme" }).click();
await shot("reliability-dark");

await open(/^Synthetic anxiety factor assessment/);
expect(
  (await page.locator('[data-viewer-type="factor_assessment"]').count()) === 1,
  "Factor assessment subtype lost.",
);
await open(/^Synthetic anxiety one-factor EFA/);
expect((await page.locator('[data-viewer-type="efa"]').count()) === 1, "EFA subtype lost.");

await open(/^Synthetic three-outcome prediction Prediction Experiment/);
expect(
  (await page.locator('[data-viewer-type="prediction_experiment"]').count()) === 1,
  "Experiment parent did not use parent viewer.",
);
expect(
  (await page.getByRole("heading", { name: "outcomes" }).count()) === 1,
  "Parent outcomes table missing.",
);
await shot("model-parent-dark");

await open(/^Synthetic three-outcome prediction · GAD_Total Prediction/);
expect(
  (await page.locator('[data-viewer-type="prediction"]').count()) === 1,
  "Outcome child did not use child viewer.",
);
expect(
  (await page
    .getByText("No separate untouched final test set is claimed.", { exact: true })
    .count()) === 1,
  "CV scope caveat missing.",
);
await page
  .getByRole("button", { name: "Open Synthetic three-outcome prediction", exact: true })
  .click();
await page.locator('[data-viewer-type="prediction_experiment"]').waitFor();

await page.getByRole("button", { name: "Switch to light theme" }).click();
await page.setViewportSize({ width: 390, height: 844 });
await shot("model-parent-narrow", false);
expect(
  requests.filter((item) => item.method === "POST").length === postsBefore,
  "Read-only navigation or theme changes issued a POST.",
);

const origin = new URL(url).origin;
const external = requests.filter((request) => {
  const target = new URL(request.url);
  return (
    target.origin !== origin && !request.url.startsWith("data:") && !request.url.startsWith("blob:")
  );
});
const apiRequests = requests.filter((item) => new URL(item.url).pathname.startsWith("/api/"));
if (mode === "static") expect(apiRequests.length === 0, "Static object viewers made API requests.");
expect(
  external.length === 0,
  `Unexpected external requests: ${external.map((item) => item.url).join(", ")}`,
);
expect(errors.length === 0, `Page errors: ${errors.join("; ")}`);
const evidence = {
  mode,
  total_requests: requests.length,
  api_requests: apiRequests.length,
  post_requests: requests.filter((item) => item.method === "POST").length,
  external_requests: external.length,
  page_errors: errors.length,
};
await writeFile(
  `${output}/${mode}-m2a-browser-evidence.json`,
  `${JSON.stringify(evidence, null, 2)}\n`,
);
console.log(JSON.stringify(evidence));
await browser.close();
