import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import i18n from "./i18n";
import en from "./i18n/en.json";
import hi from "./i18n/hi.json";
import { noMatch, ok, ratedFalse } from "./test/fixtures";

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers });

function setup(reply: () => Response, health = ok) {
  const fetchMock = vi.fn(async (url: string, _init?: RequestInit) =>
    url === "/health" ? json(health) : reply());
  vi.stubGlobal("fetch", fetchMock);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter><App /></MemoryRouter>
    </QueryClientProvider>,
  );
  return { fetchMock, user: userEvent.setup() };
}

async function checkText(user: ReturnType<typeof userEvent.setup>, text = "Hot water kills the virus") {
  await user.type(screen.getByLabelText(en.form.textLabel), text);
  await user.click(screen.getByRole("button", { name: en.form.submit }));
}

beforeEach(async () => { await i18n.changeLanguage("en"); });

describe("checking a claim", () => {
  it("sends the text and shows the verdict with its evidence", async () => {
    const { fetchMock, user } = setup(() => json(ratedFalse));
    await checkText(user);

    expect(await screen.findByText(en.verdict.rated_false)).toBeInTheDocument();
    const call = fetchMock.mock.calls.find(([url]) => url === "/v1/verify")!;
    expect(JSON.parse(call[1]!.body as string)).toEqual({ text: "Hot water kills the virus" });
    expect(screen.getByRole("link", { name: en.result.read })).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("renders fact-check text as text, never as markup", async () => {
    const { user } = setup(() => json(ratedFalse));
    await checkText(user);

    expect(await screen.findByText(ratedFalse.evidence[0].fact_check.claim)).toBeInTheDocument();
    expect(document.querySelector("img")).toBeNull();
  });

  it("does not link a URL that is not http(s)", async () => {
    const [evidence] = ratedFalse.evidence;
    const unsafe = { ...ratedFalse, evidence: [{ ...evidence, fact_check: { ...evidence.fact_check, url: "javascript:alert(1)" } }] };
    const { user } = setup(() => json(unsafe));
    await checkText(user);

    await screen.findByText(en.verdict.rated_false);
    expect(screen.queryByRole("link", { name: en.result.read })).toBeNull();
  });

  it("says that no match does not mean true", async () => {
    const { user } = setup(() => json(noMatch));
    await checkText(user);

    expect(await screen.findByText(en.reason.no_candidates)).toBeInTheDocument();
    expect(screen.getByText(en.reasonBody.no_candidates)).toBeInTheDocument();
  });

  it("drops the old result when the text changes", async () => {
    const { user } = setup(() => json(ratedFalse));
    await checkText(user);
    await screen.findByText(en.verdict.rated_false);

    await user.type(screen.getByLabelText(en.form.textLabel), " is a myth");
    expect(screen.queryByText(en.verdict.rated_false)).toBeNull();
  });

  it("does not call the API for empty input", async () => {
    const { fetchMock, user } = setup(() => json(noMatch));
    await user.click(screen.getByRole("button", { name: en.form.submit }));

    expect(screen.getByRole("alert")).toHaveTextContent(en.form.empty);
    expect(fetchMock.mock.calls.every(([url]) => url === "/health")).toBe(true);
  });

  it("shows the wait time when rate limited", async () => {
    const body = { error: { code: "rate_limited", message: "x", request_id: "req-9", details: null } };
    const { user } = setup(() => json(body, 429, { "Retry-After": "42" }));
    await checkText(user);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(en.error.rate_limited);
    expect(alert).toHaveTextContent("42 seconds");
  });

  it("warns when the service cannot give verdicts", async () => {
    setup(() => json(noMatch), { ...ok, status: "degraded" });
    expect(await screen.findByRole("status")).toHaveTextContent(en.health.degraded);
  });
});

describe("language", () => {
  it("switches the whole page to Hindi", async () => {
    const { user } = setup(() => json(noMatch));
    await user.click(screen.getByRole("button", { name: "हिन्दी" }));

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(hi.app.title);
    expect(document.documentElement.lang).toBe("hi");
  });
});

describe("latest news", () => {
  it("lists checked articles without calling a sentence match a verdict on the article", async () => {
    const item = { url: "https://example.org/a", source: "Example", title: "A headline",
      published_on: null, checked_at: "2026-12-18T10:00:00+00:00", result: ratedFalse };
    vi.stubGlobal("fetch", vi.fn(async (url: string) =>
      json(url === "/health" ? ok : { items: [item] })));
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={["/latest"]}><App /></MemoryRouter>
      </QueryClientProvider>,
    );

    expect(await screen.findByRole("link", { name: "A headline" })).toBeInTheDocument();
    expect(screen.getByText(en.latest.verdict.rated_false)).toBeInTheDocument();
  });
});
