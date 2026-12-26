import { render } from "@testing-library/react";
import { expect, it } from "vitest";
import { LogoMark } from "@/components/common/logo";

it("gives every logo its own gradient, so hiding one doesn't blank the others", () => {
  const { container } = render(
    <>
      <LogoMark />
      <LogoMark />
    </>,
  );
  const ids = [...container.querySelectorAll("linearGradient")].map((g) => g.id);
  expect(new Set(ids).size).toBe(2);
  const fills = [...container.querySelectorAll("rect[fill^='url']")].map((r) =>
    r.getAttribute("fill"),
  );
  expect(fills).toEqual(ids.map((id) => `url(#${id})`));
});
