import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import PublicSite from "./PublicSite";

afterEach(() => {
  cleanup();
  window.location.hash = "";
});

describe("public documentation", () => {
  it("renders the shared current guide on the Documentation route", () => {
    window.location.hash = "#documentation";
    render(<PublicSite />);
    expect(screen.getByRole("heading", { name: "Documentation" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Represent language" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Predict outcomes" })).toBeInTheDocument();
    expect(screen.getByText(/carefully retained v1\/v2 foundations/i)).toBeInTheDocument();
  });
});
