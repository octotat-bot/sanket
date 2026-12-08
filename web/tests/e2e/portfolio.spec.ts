import { expect, test } from "@playwright/test";
import { resolve } from "node:path";

test.use({ launchOptions: { args: [
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
  "--use-file-for-fake-video-capture=" + resolve(__dirname, "../../../ml/.cache/live/bird_test.y4m"),
] } });

test("search a training skeleton, practise Bird and keep the streak after reload", async ({ page }) => {
  await page.goto("/dictionary");
  await page.getByLabel("Search words").fill("bir");
  await expect(page.getByRole("heading", { name: "Bird" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Pause animation" })).toBeEnabled();
  await page.getByRole("button", { name: "Pause animation" }).click();
  await expect(page.getByRole("button", { name: "Play animation" })).toBeVisible();
  await page.getByRole("link", { name: "Practise this word" }).click();
  await expect(page.getByLabel("Target word")).toHaveValue("bird");
  await page.getByRole("button", { name: "Try with camera" }).click();
  await page.getByRole("button", { name: "Start camera" }).click({ timeout: 90000 });
  await expect(page.getByText("Word matched", { exact: true })).toBeVisible({ timeout: 60000 });
  await page.getByRole("button", {name:"End practice"}).click();
  await page.reload();
  await expect(page.getByText(/Current streak [1-9]/)).toBeVisible();
});

test("mobile layout, reduced motion and empty search", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/dictionary");
  await expect(page.getByRole("button", { name: "Play animation" })).toBeEnabled();
  await page.getByRole("combobox", { name: "Category" }).selectOption("Animals");
  await expect(page.getByText("3 words", {exact:true})).toBeVisible();
  await page.getByLabel("Search words").fill("unlisted");
  await expect(page.getByText(/No matching signs/)).toBeVisible();
  for (const route of ["/practice", "/model-card", "/benchmark"]) {
    await page.goto(route);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
});
