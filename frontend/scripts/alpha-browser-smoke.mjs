import { chromium } from "playwright-core";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";

const [url, outputArg] = process.argv.slice(2);
if (!url || !outputArg)
  throw new Error("Usage: node scripts/alpha-browser-smoke.mjs URL OUTPUT_DIR");
const output = resolve(outputArg);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
});
const context = await browser.newContext({
  viewport: { width: 1600, height: 1000 },
  acceptDownloads: true,
});
const page = await context.newPage();
const pageErrors = [];
const externalRequests = [];
page.on("pageerror", (error) => pageErrors.push(error.message));
page.on("request", (request) => {
  const target = new URL(request.url());
  if (
    target.origin !== new URL(url).origin &&
    !request.url().startsWith("blob:") &&
    !request.url().startsWith("data:")
  )
    externalRequests.push(request.url());
});

await page.goto(url, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: "Begin with real project material" }).waitFor();
await page.screenshot({ path: `${output}/M01-project-acquisition.png`, fullPage: true });
await page.getByRole("button", { name: /Load example project/ }).click();
await page
  .getByRole("heading", { name: "Explore prepared narratives" })
  .waitFor({ timeout: 120_000 });
await page.locator(".scatterlayer .point").first().waitFor({ state: "visible" });
await page.screenshot({ path: `${output}/M01-object-workspace.png`, fullPage: true });

await page.getByRole("button", { name: /^Prepared narrative representation/ }).click();
await page.getByRole("heading", { name: "Prepared narrative representation" }).waitFor();
await page.getByText(/deterministic-synthetic-feature-fixture/).waitFor();
await page.screenshot({ path: `${output}/M01-saved-object-detail.png`, fullPage: true });

await page.getByRole("button", { name: /^Projection map/ }).click();
await page.getByRole("heading", { name: "Edit semantic-map presentation" }).waitFor();
await page.getByLabel("Figure title").fill("Restored session draft");
await page.getByRole("button", { name: /^synthetic_narratives.csv/ }).click();
await page.getByText("A session-local figure draft is available.").waitFor();
await page.getByRole("button", { name: "Resume figure draft" }).click();
if ((await page.getByLabel("Figure title").inputValue()) !== "Restored session draft")
  throw new Error("Figure draft did not restore.");

const downloadPromise = page.waitForEvent("download");
await page.getByRole("button", { name: "Export project" }).click();
const download = await downloadPromise;
if (!download.suggestedFilename().endsWith(".nlpsych"))
  throw new Error("Project export did not use .nlpsych.");
await page.screenshot({ path: `${output}/M01-resumed-draft-and-export.png`, fullPage: true });

if (externalRequests.length)
  throw new Error(`Unexpected external requests: ${externalRequests.join(", ")}`);
if (pageErrors.length) throw new Error(`Browser page errors: ${pageErrors.join("; ")}`);
console.log(
  JSON.stringify({
    screenshots: 4,
    external_requests: 0,
    page_errors: 0,
    exported: download.suggestedFilename(),
  }),
);
await browser.close();
