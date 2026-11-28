import { expect, test } from "@playwright/test";

test("benchmark times the shipped WASM model and labels the result with the device", async ({ page }) => {
  await page.goto("/benchmark");
  const run = page.getByRole("button", { name: "Run benchmark" });
  await expect(run).toBeDisabled();
  await page.getByLabel("Device model").fill("Playwright test device");
  await page.getByLabel("Runtime").selectOption("wasm");
  await run.click();
  const result = page.getByRole("region", { name: "Benchmark result" });
  await expect(result).toContainText("Playwright test device", { timeout: 60_000 });
  await expect(result).toContainText("WebAssembly · include50.int8.onnx");
  await expect(page.getByRole("status")).toContainText("Measured 100 windows");
  const [median, p95] = (await result.locator("dd").allTextContents()).map(parseFloat);
  expect(median).toBeGreaterThan(0);
  expect(p95).toBeGreaterThanOrEqual(median);
  await expect(run).toBeEnabled();
});
