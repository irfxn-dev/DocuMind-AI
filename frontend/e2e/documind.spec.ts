import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_PDF = path.join(__dirname, "fixtures", "orion-report.pdf");
const FIXTURE_TXT = path.join(__dirname, "fixtures", "not-a-pdf.txt");

interface PageIssues {
  consoleErrors: string[];
  pageErrors: string[];
  failedRequests: string[];
  badResponses: string[];
}

function collectPageIssues(page: Page): PageIssues {
  const issues: PageIssues = {
    consoleErrors: [],
    pageErrors: [],
    failedRequests: [],
    badResponses: [],
  };
  page.on("console", (message) => {
    if (message.type() === "error") {
      issues.consoleErrors.push(message.text());
    }
  });
  page.on("pageerror", (error) => {
    issues.pageErrors.push(error.message);
  });
  page.on("requestfailed", (request) => {
    // Aborted requests are intentional in the offline-health test.
    issues.failedRequests.push(
      `${request.method()} ${request.url()} ${request.failure()?.errorText ?? ""}`
    );
  });
  page.on("response", (response) => {
    if (response.status() >= 400) {
      issues.badResponses.push(
        `${response.status()} ${response.request().method()} ${response.url()}`
      );
    }
  });
  return issues;
}

async function uploadPdf(page: Page, filePath = FIXTURE_PDF, name = "orion-report.pdf") {
  const responsePromise = page.waitForResponse(
    (response) =>
      response.url().endsWith("/upload-pdf") &&
      response.request().method() === "POST"
  );
  await page.getByLabel("Upload your PDF").setInputFiles({
    name,
    mimeType: "application/pdf",
    buffer: await readFile(filePath),
  });
  const response = await responsePromise;
  await expect(page.getByRole("status").filter({ hasText: /PDF uploaded successfully|chunks created/ })).toBeVisible();
  return response;
}

async function ask(page: Page, question: string) {
  const input = page.getByLabel("Ask a question about the document");
  await input.fill(question);
  await page.getByRole("button", { name: "Send question" }).click();
}

test.describe("DocuMind AI controlled-provider E2E", () => {
  test("app load, accessible shell, and healthy backend status", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");

    await expect(page).toHaveTitle("DocuMind AI");
    await expect(page.getByRole("heading", { level: 1, name: "DocuMind AI" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Your documents" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Chat with your document" })).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "Backend online" })).toBeVisible();
    await expect(page.getByLabel("Upload your PDF")).toHaveAttribute("type", "file");
    await expect(page.getByLabel("Ask a question about the document")).toBeDisabled();
    await expect(page.getByRole("button", { name: "Send question" })).toBeDisabled();

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
  });

  test("invalid file type is rejected client-side with an alert", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await page.getByLabel("Upload your PDF").setInputFiles(FIXTURE_TXT);

    await expect(page.getByRole("alert")).toContainText("Please select a valid PDF file.");
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.pageErrors).toEqual([]);
  });

  test("PDF upload, Q&A, citations, markdown tables, and math render", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await uploadPdf(page);

    await expect(page.getByText("orion-report.pdf")).toBeVisible();
    await expect(page.getByText("3 chunks created.")).toBeVisible();
    await expect(page.getByText("Your document is ready.")).toBeVisible();

    await ask(page, "Show the launch metrics");
    await expect(
      page.getByRole("article", { name: "DocuMind AI answer" })
    ).toContainText("14 March 2025");
    const answer = page.getByRole("article", { name: "DocuMind AI answer" });
    await expect(answer.getByRole("table")).toBeVisible();
    await expect(answer.getByRole("columnheader", { name: "Metric" })).toBeVisible();
    await expect(answer.getByRole("cell", { name: "4200 dollars" })).toBeVisible();
    await expect(answer.locator(".katex")).toBeVisible();
    await expect(answer).toContainText("Source pages: 1, 2");

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
  });

  test("grounded abstention is rendered distinctly with its reason", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await uploadPdf(page);

    await ask(page, "Ask an unanswerable question");
    const answer = page.getByRole("article", { name: "DocuMind AI answer" });
    await expect(answer).toContainText("The provided context is insufficient to answer this.");
    await expect(answer.getByText("Insufficient evidence")).toBeVisible();
    await expect(answer).toContainText(
      "Answer withheld during grounding checks: Generated answer failed semantic claim verification."
    );
    await expect(answer).not.toContainText("Source pages:");

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
  });

  test("document isolation: a new upload scopes chat and requests to the new document", async ({ page }) => {
    const issues = collectPageIssues(page);
    const askRequests: string[] = [];
    page.on("request", (request) => {
      if (request.url().includes("/ask")) {
        askRequests.push(new URL(request.url()).searchParams.get("document_id") ?? "");
      }
    });

    await page.goto("/");
    await uploadPdf(page);
    await ask(page, "What is the launch date?");
    await expect(
      page.getByRole("article", { name: "DocuMind AI answer" })
    ).toContainText("Project Orion is scheduled to launch on 14 March 2025");

    const secondUpload = page.waitForResponse(
      (response) =>
        response.url().endsWith("/upload-pdf") &&
        response.request().method() === "POST"
    );
    await page.getByLabel("Upload your PDF").setInputFiles({
      name: "beta-report.pdf",
      mimeType: "application/pdf",
      buffer: await readFile(FIXTURE_PDF),
    });
    expect((await secondUpload).status()).toBe(200);
    await expect(page.getByText("beta-report.pdf")).toBeVisible();

    // The previous conversation is intentionally discarded on document change.
    await expect(page.getByText("Project Orion is scheduled to launch on 14 March 2025")).toHaveCount(0);
    await expect(page.getByText("Your document is ready.")).toBeVisible();

    await ask(page, "What does this document say?");
    await expect(
      page.getByRole("article", { name: "DocuMind AI answer" })
    ).toContainText("The Beta project uses calibration on 2 February 2024 (Page 2).");
    expect(askRequests).toEqual(["doc-orion", "doc-beta"]);

    // Active document survives reload without leaking the previous document's chat.
    await page.reload();
    await expect(page.getByText("beta-report.pdf")).toBeVisible();
    await expect(page.getByText("Your document is ready.")).toBeVisible();
    await expect(page.getByRole("article")).toHaveCount(0);

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
  });

  test("upload failure surfaces the backend detail and keeps the previous document", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await uploadPdf(page);
    await expect(page.getByText("orion-report.pdf")).toBeVisible();

    const failedUpload = page.waitForResponse(
      (response) =>
        response.url().endsWith("/upload-pdf") &&
        response.request().method() === "POST"
    );
    await page.getByLabel("Upload your PDF").setInputFiles({
      name: "broken.pdf",
      mimeType: "application/pdf",
      buffer: Buffer.from("%PDF-1.4 broken"),
    });
    expect((await failedUpload).status()).toBe(400);

    await expect(page.getByRole("alert")).toContainText(
      "Could not extract text from this PDF. The file may be corrupted, encrypted, or unreadable."
    );
    await expect(page.getByText("orion-report.pdf")).toBeVisible();

    // Axios logs the intentional failed upload in the console; allow only that.
    expect(issues.pageErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
    expect(issues.badResponses.some((line) => line.startsWith("400 POST"))).toBeTruthy();
  });

  test("provider error is shown as an accessible alert with backend detail", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await uploadPdf(page);

    await ask(page, "Please trigger a server-error");
    await expect(page.getByRole("alert")).toContainText(
      "Local Ollama server is unavailable. Start Ollama and retry."
    );
    await expect(page.getByRole("button", { name: "Send question" })).toBeDisabled();

    expect(issues.pageErrors).toEqual([]);
    expect(issues.failedRequests).toEqual([]);
    expect(issues.badResponses.some((line) => line.startsWith("503 GET"))).toBeTruthy();
  });

  test("loading state is announced while an answer is pending", async ({ page }) => {
    const issues = collectPageIssues(page);
    await page.goto("/");
    await uploadPdf(page);

    const answerResponse = page.waitForResponse(
      (response) => response.url().includes("/ask") && response.status() === 200
    );
    await ask(page, "Slow question");
    await expect(page.getByRole("status").filter({ hasText: "Thinking..." })).toBeVisible();
    await answerResponse;
    await expect(page.getByText("Project Orion is scheduled to launch on 14 March 2025 (Page 1).")).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "Thinking..." })).toHaveCount(0);

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
  });

  test("offline backend health is reflected in the header status", async ({ page }) => {
    await page.route("**/health", (route) => route.abort());
    await page.goto("/");
    await expect(page.getByRole("status").filter({ hasText: "Backend offline" })).toBeVisible();
    await expect(page.locator(".status-dot.offline")).toBeVisible();
  });

  test("responsive layout stays overflow-free at desktop, tablet, and mobile sizes", async ({ page }) => {
    await page.goto("/");
    await uploadPdf(page);
    await ask(page, "Show the launch metrics");
    await expect(page.getByRole("article", { name: "DocuMind AI answer" })).toBeVisible();

    const viewports = [
      { name: "desktop", width: 1440, height: 900 },
      { name: "tablet", width: 768, height: 1024 },
      { name: "mobile", width: 375, height: 812 },
    ];

    for (const viewport of viewports) {
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await expect(page.locator("body")).toBeVisible();
      const overflow = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        clientWidth: document.documentElement.clientWidth,
      }));
      expect(overflow.scrollWidth, `${viewport.name} horizontal overflow`).toBeLessThanOrEqual(
        overflow.clientWidth + 1
      );
      await expect(page.getByRole("heading", { name: "Chat with your document" })).toBeVisible();
      await expect(page.getByLabel("Upload your PDF")).toBeVisible();
      await page.screenshot({
        path: `test-results/artifacts/${viewport.name}.png`,
        fullPage: true,
      });
    }
  });
});
