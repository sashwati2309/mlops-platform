import { act, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithProviders } from "@/test/utils";
import { ApiError } from "./api/client";
import { toastError } from "./notify";

describe("toastError", () => {
  it("shows the mapped title and friendly message, or a caller's title", async () => {
    renderWithProviders(<div />);
    act(() => toastError(new ApiError(422, "too_many_rows", "At most 1,000,000 rows")));
    expect(await screen.findByText("Too many rows")).toBeInTheDocument();
    expect(screen.getByText(/Split it into smaller files/)).toBeInTheDocument();
    act(() =>
      toastError(new ApiError(500, "untrusted_model", "x"), { title: "Prediction failed" }),
    );
    expect(await screen.findByText("Prediction failed")).toBeInTheDocument();
    expect(screen.getByText(/integrity checks/)).toBeInTheDocument();
  });

  it("shows one toast per error even when the global handler and the caller both report it", async () => {
    renderWithProviders(<div />);
    const err = new ApiError(503, "registry_unavailable", "x");
    act(() => toastError(err));
    act(() => toastError(err, { title: "Couldn't launch the job" }));
    expect(await screen.findByText("Couldn't launch the job")).toBeInTheDocument();
    expect(screen.queryByText("Model registry unavailable")).not.toBeInTheDocument();
    expect(screen.getAllByText(/MLflow, the model registry/)).toHaveLength(1);
  });

  it("stays quiet on 401 — the sign-in page explains it", () => {
    renderWithProviders(<div />);
    act(() => toastError(new ApiError(401, "token_expired", "x")));
    expect(screen.queryByText("Session expired")).not.toBeInTheDocument();
  });
});
