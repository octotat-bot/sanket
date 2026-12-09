// Exercise the shipped site without requesting camera access.
import { chromium, devices, firefox, webkit } from "@playwright/test";

const [name, origin, executablePath] = process.argv.slice(2);
const type = {
  chrome: chromium,
  edge: chromium,
  firefox,
  webkit,
  pixel: chromium,
}[name];
if (!type || !origin) {
  throw new Error(
    "Usage: node scripts/browser-check.mjs chrome|edge|firefox|webkit|pixel <origin> [browser-path]",
  );
}
const options = executablePath ? { executablePath } : {};
if (name === "chrome" || name === "pixel") options.channel = "chrome";
if (name === "edge" && !executablePath) options.channel = "msedge";
const browser = await type.launch(options);
const report = {
  browser: name,
  version: browser.version(),
  origin,
  checks: {},
};

try {
  const page = await browser.newPage(
    name === "pixel" ? devices["Pixel 7"] : {},
  );
  await page.goto(origin + "/dictionary");
  const search = page.getByRole("searchbox");
  const animation = page.getByRole("button", {
    name: /^(Play|Pause) animation$/,
  });
  await animation.click(); // Also waits for hydration and reference download.
  await search.fill("bird");
  await page.getByRole("heading", { name: "Bird", exact: true }).waitFor();
  report.checks.fits_viewport = await page.evaluate(
    () => document.documentElement.scrollWidth <= innerWidth,
  );
  if (!report.checks.fits_viewport)
    throw new Error("Dictionary overflows the viewport");
  await page.getByRole("link", { name: "Practise this word" }).click();
  await page.waitForFunction(
    () => document.querySelector("select")?.value === "bird",
  );
  report.checks.dictionary_to_practice = true;

  await page.goto(origin + "/benchmark");
  await page.getByLabel("Device model").fill("Release verification");
  await page.getByLabel("Runtime").selectOption("wasm");
  await page.getByRole("button", { name: "Run benchmark" }).click();
  await page
    .getByRole("region", { name: "Benchmark result" })
    .waitFor({ timeout: 90000 });
  report.checks.wasm_classifier = true;

  await page.goto(origin);
  await page
    .getByRole("button", { name: "Start camera" })
    .waitFor({ timeout: 90000 });
  report.checks.live_warmup = true;
  report.checks.cross_origin_isolated = await page.evaluate(
    () => self.crossOriginIsolated,
  );
  if (!report.checks.cross_origin_isolated)
    throw new Error("Cross-origin isolation unavailable");
} catch (error) {
  report.error = String(error).slice(0, 380);
  process.exitCode = 1;
} finally {
  console.log(JSON.stringify(report));
  await browser.close();
}
