import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it } from "vitest";
import type { Live } from "@/lib/api/types";
import { getDb } from "@/mocks/db";
import { liveSnapshot } from "@/mocks/live";
import { server } from "@/mocks/server";
import { expectNoA11yViolations, findHeading, renderApp } from "@/test/utils";

const URL = "*/api/v1/live";
const answer = (change: (live: Live) => void) =>
  server.use(
    http.get(URL, () => {
      const live = liveSnapshot(getDb());
      change(live);
      return HttpResponse.json(live);
    }),
  );
let asked: (string | null)[];

beforeEach(() => {
  asked = [];
  server.events.removeAllListeners();
  server.events.on("request:start", ({ request }) => {
    const url = new globalThis.URL(request.url);
    if (url.pathname.endsWith("/live")) asked.push(url.searchParams.get("model"));
  });
});

describe("Live page", () => {
  it("shows traffic, the feed, jobs and events", async () => {
    renderApp("/live", { as: "viewer" });
    await findHeading("Live");
    const feed = await screen.findByRole("list", { name: "Newest predictions" });
    expect(within(feed).getAllByRole("listitem")).toHaveLength(12);
    expect(screen.getByText(/in the last 5 minutes$/)).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Train progress" })).toBeInTheDocument();
    expect(screen.getByText("Recent events")).toBeInTheDocument();
    expect(screen.getByText(/^Live · updated/)).toBeInTheDocument();
    await expectNoA11yViolations();
  });

  it("asks again every two seconds, and not while it is paused", async () => {
    const { user } = renderApp("/live");
    await screen.findByRole("list", { name: "Newest predictions" });
    await waitFor(() => expect(asked.length).toBeGreaterThan(1), { timeout: 4000 });
    await user.click(screen.getByRole("button", { name: "Pause" }));
    expect(screen.getByText(/^Paused · updated/)).toBeInTheDocument();
    const before = asked.length;
    await new Promise((resolve) => setTimeout(resolve, 2500));
    expect(asked.length).toBe(before);
    await user.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(asked.length).toBeGreaterThan(before), { timeout: 4000 });
  }, 15_000);

  it("keeps the chosen model in the address", async () => {
    const { user, router } = renderApp("/live");
    await screen.findByRole("list", { name: "Newest predictions" });
    await user.click(screen.getByRole("combobox", { name: "Model" }));
    await user.click(await screen.findByRole("option", { name: "Iris Species Classifier" }));
    expect(router.state.location.search).toBe("?model=iris-classifier");
    await waitFor(() => expect(asked.at(-1)).toBe("iris-classifier"));
  });

  it("says so when it is quiet", async () => {
    answer((live) => {
      live.traffic = {
        ...live.traffic,
        per_second: 0,
        count: 0,
        p50_latency_ms: null,
        p95_latency_ms: null,
      };
      live.labels = { ...live.labels, count: 0, correct: 0, share: null };
      live.predictions = [];
      live.events = [];
      live.jobs = [];
    });
    renderApp("/live");
    expect(await screen.findByText("It is quiet")).toBeInTheDocument();
    expect(screen.getByText("No predictions yet")).toBeInTheDocument();
    expect(screen.getByText("No answer was checked in the last 24 h")).toBeInTheDocument();
    expect(screen.getByText("Nothing is running at the moment.")).toBeInTheDocument();
  });

  it("keeps the last numbers when the connection drops", async () => {
    const { queryClient } = renderApp("/live");
    await screen.findByRole("list", { name: "Newest predictions" });
    server.use(http.get(URL, () => HttpResponse.error()));
    void queryClient.invalidateQueries({ queryKey: ["live"] });
    expect(await screen.findByText(/^Reconnecting · updated/)).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Newest predictions" })).toBeInTheDocument();
  });

  it("offers a way back from an unknown model and stops asking", async () => {
    renderApp("/live?model=nope");
    expect(await screen.findByRole("link", { name: "Show all models" })).toHaveAttribute(
      "href",
      "/live",
    );
    expect(asked).toEqual(["nope"]);
  });
});

describe("System map", () => {
  const loop = () => screen.findByRole("list", { name: "The loop, step by step" });

  it("shows the loop in order, with links, and the platform below", async () => {
    renderApp("/map", { as: "viewer" });
    await findHeading("System map");
    const list = await loop();
    expect(
      within(list)
        .getAllByRole("heading", { level: 2 })
        .map((h) => h.textContent),
    ).toEqual(["Data", "Training", "Approval gate", "Serving", "Monitoring", "Retraining"]);
    expect(within(list).getByRole("link", { name: "Training" })).toHaveAttribute(
      "href",
      expect.stringMatching(/^\/jobs\/\d+$/),
    );
    expect(within(list).getByText(/Next: Training, moving now/)).toBeInTheDocument();
    expect(screen.getByText("Training Wine Cultivar Classifier")).toBeInTheDocument();
    const platform = screen.getByRole("region", { name: "Everything above runs on" });
    await waitFor(() => expect(within(platform).getAllByText("Up")).toHaveLength(4));
    await expectNoA11yViolations();
  });

  it("stands still while paused", async () => {
    const { user, container } = renderApp("/map");
    await loop();
    expect(container.querySelectorAll('[data-flowing="true"]').length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "Pause" }));
    expect(container.querySelectorAll('[data-flowing="true"]')).toHaveLength(0);
  });

  it("shows one model", async () => {
    renderApp("/map?model=iris-classifier");
    const list = await loop();
    expect(await within(list).findByText("reference rows")).toBeInTheDocument();
    expect(within(list).getByRole("link", { name: "Monitoring" })).toHaveAttribute(
      "href",
      "/models/iris-classifier/monitoring",
    );
  });

  it("explains an archived model", async () => {
    const db = getDb();
    db.setArchived(db.model("iris-classifier")!, true, "admin@driftwise.dev");
    renderApp("/map?model=iris-classifier");
    expect(await screen.findByText("This model is archived")).toBeInTheDocument();
  });

  it("works while the Live page is off, and each goes away with its switch", async () => {
    const off = (key: string) => (getDb().features.find((f) => f.key === key)!.enabled = false);
    off("live");
    const first = renderApp("/map");
    await loop();
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "System map" })).toBeInTheDocument();
    expect(within(nav).queryByRole("link", { name: "Live" })).not.toBeInTheDocument();
    first.unmount();
    off("system_map");
    renderApp("/map");
    expect(await findHeading("System map is switched off")).toBeInTheDocument();
  });
});
