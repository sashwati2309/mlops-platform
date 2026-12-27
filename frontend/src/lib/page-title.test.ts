import indexHtml from "../../index.html?raw";
import { pageTitle } from "./page-title";

describe("page title", () => {
  it("puts the most specific part first", () => {
    expect(pageTitle(["Models", "iris-classifier", "Versions"])).toBe(
      "Versions · iris-classifier · Models · Driftwise",
    );
    expect(pageTitle([])).toBe("Driftwise — Self-healing MLOps");
  });
});

it("has no inline script, which the content security policy would block", () => {
  const scripts = [...new DOMParser().parseFromString(indexHtml, "text/html").scripts];
  expect(scripts.length).toBeGreaterThan(1);
  for (const s of scripts) expect(s.getAttribute("src")).toBeTruthy();
});
