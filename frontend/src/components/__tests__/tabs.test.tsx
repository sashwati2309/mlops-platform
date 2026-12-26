import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";

/** jsdom has no layout: give elements a fixed scroll geometry. */
function fakeLayout({ scrollWidth, clientWidth }: { scrollWidth: number; clientWidth: number }) {
  vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(scrollWidth);
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(clientWidth);
}

function renderTabs(value = "a", variant?: "underline" | "pill") {
  return render(
    <Tabs value={value}>
      <TabsList variant={variant} aria-label="Sections">
        {["a", "b", "c"].map((t) => (
          <TabsTrigger key={t} value={t}>
            Tab {t}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>,
  );
}

describe("TabsList", () => {
  afterEach(() => vi.restoreAllMocks());

  it("fades the edge that hides more tabs and follows the scroll position", () => {
    fakeLayout({ scrollWidth: 500, clientWidth: 300 });
    renderTabs();
    const bar = screen.getByRole("tablist", { name: "Sections" });
    expect(bar).toHaveAttribute("data-overflow-end", "true");
    expect(bar).not.toHaveAttribute("data-overflow-start");
    expect(bar.style.maskImage).toContain("transparent");

    act(() => {
      bar.scrollLeft = 200;
      fireEvent.scroll(bar);
    });
    expect(bar).toHaveAttribute("data-overflow-start", "true");
    expect(bar).not.toHaveAttribute("data-overflow-end");
  });

  it("has no fade when every tab fits", () => {
    fakeLayout({ scrollWidth: 300, clientWidth: 300 });
    renderTabs();
    const bar = screen.getByRole("tablist");
    expect(bar).not.toHaveAttribute("data-overflow-start");
    expect(bar).not.toHaveAttribute("data-overflow-end");
    expect(bar.style.maskImage).toBe("");
  });

  it("scrolls the active tab into view", () => {
    fakeLayout({ scrollWidth: 500, clientWidth: 300 });
    vi.spyOn(HTMLElement.prototype, "offsetLeft", "get").mockImplementation(function (
      this: HTMLElement,
    ) {
      return this.textContent === "Tab c" ? 420 : 0;
    });
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(60);
    renderTabs("c");
    // right edge 480 - visible width 300 + fade 28
    expect(screen.getByRole("tablist").scrollLeft).toBe(208);
  });

  it("renders the pill variant as a plain segmented control", () => {
    renderTabs("a", "pill");
    const bar = screen.getByRole("tablist");
    expect(bar).toHaveAttribute("data-variant", "pill");
    expect(bar).not.toHaveAttribute("data-overflow-end");
  });
});
