// Run against a production server with the generated Bird camera fixture. No webcam access.
import { chromium } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [url, destination] = process.argv.slice(2);
if (!url || !destination)
  throw new Error(
    "Usage: node scripts/soak.mjs <production URL> <report.json>",
  );
const file = resolve("../ml/.cache/live/bird_test.y4m");
const server = await chromium.launchServer({
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    "--use-file-for-fake-video-capture=" + file,
  ],
});
const browser = await chromium.connect(server.wsEndpoint());

function rssMiB() {
  const rows = execFileSync("ps", ["-axo", "pid=,ppid=,rss="], {
    encoding: "utf8",
  })
    .trim()
    .split("\n")
    .map((line) => line.trim().split(/\s+/).map(Number));
  const descendants = new Set([server.process().pid]);
  for (let before = 0; before !== descendants.size;) {
    before = descendants.size;
    for (const [pid, parent] of rows)
      if (descendants.has(parent)) descendants.add(pid);
  }
  return Math.round(
    rows.reduce(
      (kb, [pid, , rss]) => kb + (descendants.has(pid) ? rss : 0),
      0,
    ) / 1024,
  );
}
const median = (values) =>
  [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
try {
  const context = await browser.newContext({ permissions: ["camera"] });
  const page = await context.newPage();
  await page.goto(url);
  await page
    .getByRole("button", { name: "Start camera" })
    .click({ timeout: 90000 });
  await page.getByRole("button", { name: "Show performance" }).click();
  await page
    .getByLabel("Recently recognised words")
    .getByText("Bird", { exact: true })
    .first()
    .waitFor({ timeout: 60000 });
  const started = Date.now();
  const samples = [];
  for (let minute = 0; minute <= 30; minute++) {
    await delay(Math.max(0, started + minute * 60000 - Date.now()));
    const segments = await page.getByTestId("segments").innerText();
    const latest = [...segments.matchAll(/#(\d+) [^\n]*?→/g)].map((m) =>
      Number(m[1]),
    );
    const sample = {
      elapsed_ms: Date.now() - started,
      rss_mib: rssMiB(),
      last_classified_segment: Math.max(0, ...latest),
    };
    samples.push(sample);
    if (
      minute &&
      sample.last_classified_segment <=
        samples[minute - 1].last_classified_segment
    )
      throw new Error("Prediction progress stopped at minute " + minute);
  }
  const increase =
    median(samples.slice(-5).map((s) => s.rss_mib)) -
    median(samples.slice(1, 6).map((s) => s.rss_mib));
  const report = {
    device: execFileSync("uname", ["-m"], { encoding: "utf8" }).trim(),
    browser: browser.version(),
    source: "headless Chromium, held-out Bird via virtual camera",
    duration_minutes: 30,
    samples,
    rss_increase_mib: increase,
    rss_bound_mib: 128,
    passed: increase <= 128,
  };
  await writeFile(destination, JSON.stringify(report, null, 2) + "\n");
  if (!report.passed)
    throw new Error(
      "Browser process tree exceeded the 128 MiB RSS growth bound",
    );
} finally {
  await browser.close();
  await server.close();
}
