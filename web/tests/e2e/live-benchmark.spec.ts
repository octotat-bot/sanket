// A named-device run uses foreground Chrome and a repeatable, recorded camera source.
// The normal CI run uses headless Chromium and never publishes its timings.
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";

const device = process.env.SANKET_BENCH_DEVICE;
const y4m = resolve(__dirname, "../../../ml/.cache/live/bird_test.y4m");
test.use({
  ...(device ? { channel: "chrome", headless: false } : {}),
  launchOptions: {
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${y4m}`],
  },
});

test("measure the Live pipeline with a held-out Bird clip as the camera", async ({ page, browser }) => {
  test.setTimeout(180_000);
  await page.goto("/benchmark/live");
  await page.bringToFront();
  await page.getByLabel("Device model").fill(device || "Chromium test device");
  const measure = page.getByRole("button", { name: "Measure live frame rate" });
  await expect(measure).toBeDisabled();
  await page.getByRole("button", { name: "Start camera" }).click({ timeout: 90_000 });
  // Start sampling after a real prediction. Both the tracker and the classifier are warm.
  const history = page.getByLabel("Recently recognised words");
  await expect(history).toContainText("Bird", { timeout: 60_000 });
  await measure.click();
  await expect(measure).toBeDisabled();
  const result = page.getByRole("region", { name: "Live throughput result" });
  await expect(result).toBeVisible({ timeout: 45_000 });
  const saved = page.waitForEvent("download");
  await result.getByRole("link", { name: "Save measurement" }).click();
  const path = await (await saved).path();
  const run = JSON.parse(await readFile(path!, "utf8"));
  expect(run.device).toBe(device || "Chromium test device");
  expect(run.frames).toBeGreaterThan(0);
  expect(run.predictions).toBeGreaterThan(0);
  expect(run.elapsed_ms).toBeGreaterThanOrEqual(29_999);
  await page.getByRole("button", { name: "Stop camera" }).click();
  if (device && process.env.SANKET_BENCH_OUTPUT) {
    await writeFile(process.env.SANKET_BENCH_OUTPUT, JSON.stringify({
      ...run, measured_at: new Date().toISOString(), browser: `Chrome ${browser.version()}`,
      source: "INCLUDE-50 Bird test clip via Chromium fake camera", headless: false,
    }, null, 2) + "\n");
  }
});
