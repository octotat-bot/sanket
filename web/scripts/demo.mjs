// Record the public interface with an INCLUDE test replay. Hide source pixels before opening
// the virtual camera; only the landmark overlay is included in exported portfolio media.
import { chromium } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const origin = process.argv[2];
if (!origin)
  throw new Error(
    "Pass the app origin. Run this script from web/ after make parity-fixture.",
  );
const out = resolve("../docs/media");
mkdirSync(out, { recursive: true });
const dir = mkdtempSync(join(tmpdir(), "sanket-demo-"));
const browser = await chromium.launch({
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    "--use-file-for-fake-video-capture=" +
      resolve("../ml/.cache/live/bird_test.y4m"),
  ],
});
try {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 800 },
    permissions: ["camera"],
    recordVideo: { dir, size: { width: 1280, height: 800 } },
  });
  const page = await context.newPage();
  const video = page.video();
  const start = Date.now();
  async function caption(text) {
    await page.evaluate((text) => {
      let el = document.getElementById("demo-caption");
      if (!el) {
        el = document.createElement("aside");
        el.id = "demo-caption";
        el.style.cssText =
          "position:fixed;z-index:9999;bottom:0;inset-inline:0;padding:14px 4%;font:600 19px/1.35 system-ui;color:#fff;background:#12101ef5;border-top:2px solid #45bfb4;pointer-events:none";
        document.body.appendChild(el);
      }
      el.textContent = text;
    }, text);
  }
  await page.addInitScript(() => {
    document.addEventListener("DOMContentLoaded", () => {
      const style = document.createElement("style");
      style.textContent =
        "video{opacity:0!important}canvas[aria-hidden]{background:#1c192b!important}";
      document.head.appendChild(style);
    });
  });
  async function at(seconds) {
    await delay(Math.max(0, start + seconds * 1000 - Date.now()));
  }
  await page.goto(origin + "/");
  await caption(
    "Sanket recognises isolated ISL words in the browser. This demo replays one held-out Bird sign.",
  );
  await page
    .getByRole("button", { name: "Start camera" })
    .click({ timeout: 90000 });
  await page
    .getByRole("region", { name: "Live recognition" })
    .scrollIntoViewIfNeeded();
  await page.evaluate(() => window.scrollTo(0, 200));
  await caption(
    "Live replay · The video pixels are hidden. The coloured landmarks come from the running tracker.",
  );
  await page
    .getByLabel("Recently recognised words")
    .getByText("Bird", { exact: true })
    .first()
    .waitFor({ timeout: 60000 });
  const bird = (Date.now() - start) / 1000;
  await delay(6000);
  await page.getByRole("button", { name: "Show performance" }).click();
  await caption(
    "Hand motion marks sign boundaries. Once a sign ends, the worker ranks the words and checks confidence.",
  );
  await at(26);
  await page.goto(origin + "/dictionary");
  await caption(
    "The dictionary contains all 50 supported words. Each reference is drawn from a training clip’s landmarks.",
  );
  await page.getByRole("searchbox").fill("hello");
  await at(41);
  await page.getByRole("checkbox", { name: "Mirror reference" }).uncheck();
  await caption(
    "The hand colours follow the signer. You can flip or pause the reference to study the movement.",
  );
  await at(52);
  await page.getByRole("searchbox").fill("bird");
  await page.getByRole("link", { name: "Practise this word" }).click();
  await caption(
    "Practice · Choose a target, watch its reference, then try it with the same live classifier.",
  );
  await at(62);
  await page.getByRole("button", { name: "Try with camera" }).click();
  await page
    .getByRole("button", { name: "Start camera" })
    .click({ timeout: 90000 });
  await page
    .getByText("Word matched", { exact: true })
    .waitFor({ timeout: 60000 });
  await page.evaluate(() => window.scrollTo(0, 190));
  await caption(
    "The replay matched Bird. The streak is saved on this device. The confidence score belongs to the model.",
  );
  await at(80);
  await page.goto(origin + "/model-card");
  await caption(
    "Model card · The official test measures classification of pre-cut INCLUDE-50 clips. Webcam accuracy is separate.",
  );
  await at(93);
  await page
    .getByRole("heading", { name: "Where it makes mistakes" })
    .scrollIntoViewIfNeeded();
  await at(101);
  await page.goto(origin + "/benchmark");
  await page.getByLabel("Device model").fill("MacBook Pro · Apple M3 Pro");
  await page.getByLabel("Runtime").selectOption("wasm");
  await page.getByRole("button", { name: "Run benchmark" }).click();
  await page
    .getByRole("region", { name: "Benchmark result" })
    .waitFor({ timeout: 60000 });
  await page
    .getByRole("region", { name: "Benchmark result" })
    .scrollIntoViewIfNeeded();
  await caption(
    "Benchmark measures warmed-up classifier latency on this browser. The separate live benchmark includes tracking.",
  );
  await at(121);
  await context.close();
  const file = await video.path();
  execFileSync("ffmpeg", [
    "-y",
    "-loglevel",
    "error",
    "-i",
    file,
    "-t",
    "120",
    "-vf",
    "fps=20",
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "25",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    join(out, "walkthrough.mp4"),
  ]);
  execFileSync("ffmpeg", [
    "-y",
    "-loglevel",
    "error",
    "-ss",
    String(Math.max(0, bird - 1)),
    "-i",
    file,
    "-t",
    "5",
    "-vf",
    "fps=8,scale=720:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse",
    join(out, "live-replay.gif"),
  ]);
} finally {
  await browser.close();
  rmSync(dir, { recursive: true, force: true });
}
