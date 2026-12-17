import { expect, test } from "@playwright/test";
import en from "../src/i18n/en.json" with { type: "json" };
import hi from "../src/i18n/hi.json" with { type: "json" };
import { ok, ratedFalse } from "../src/test/fixtures";

test.beforeEach(async ({ page }) => {
  await page.route("**/health", (route) => route.fulfill({ json: ok }));
  await page.route("**/v1/verify", (route) => route.fulfill({ json: ratedFalse }));
  await page.route("**/v1/verify/pdf", (route) => route.fulfill({
    status: 422, json: { error: { code: "pdf_no_text", message: "x", request_id: "req-2", details: null } },
  }));
});

test("checks a claim, then switches to Hindi", async ({ page }, info) => {
  await page.goto("/");
  await page.getByLabel(en.form.textLabel).fill("Hot water kills the virus");
  await page.getByRole("button", { name: en.form.submit }).click();
  await expect(page.getByText(en.verdict.rated_false)).toBeVisible();
  await info.attach("result-en", { body: await page.screenshot({ fullPage: true }), contentType: "image/png" });
  await page.screenshot({ path: `test-results/shots/${info.project.name}-en.png`, fullPage: true });

  await page.getByRole("button", { name: "हिन्दी" }).click();
  await expect(page.getByText(hi.verdict.rated_false)).toBeVisible();
  await page.screenshot({ path: `test-results/shots/${info.project.name}-hi.png`, fullPage: true });

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});

test("uploads a PDF and shows the contract error", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: en.form.mode.pdf }).click();
  await page.getByLabel(en.form.pdfLabel).setInputFiles({
    name: "scan.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4"),
  });
  await page.getByRole("button", { name: en.form.submit }).click();
  await expect(page.getByRole("alert")).toContainText(en.error.pdf_no_text);
});

test("serves the limits page on a direct visit", async ({ page }) => {
  await page.goto("/about");
  await expect(page.getByRole("heading", { name: en.about.title })).toBeVisible();
});
