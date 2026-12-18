import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/api/client";
import * as mock from "@/api/mock/engine";
import { TelemetryView } from "@/routes/telemetry";

vi.mock("@tanstack/react-router", async () => {
  const actual =
    await vi.importActual<typeof import("@tanstack/react-router")>("@tanstack/react-router");
  return {
    ...actual,
    Link: ({
      to,
      search,
      children,
      ...rest
    }: {
      to: string;
      search?: Record<string, string>;
      children: ReactNode;
    }) => {
      const qs = search ? `?${new URLSearchParams(search).toString()}` : "";
      return (
        <a href={`${to}${qs}`} {...rest}>
          {children}
        </a>
      );
    },
  };
});

function renderWithQuery(ui: ReactNode) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("TelemetryView (M32 Phase 1)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders overview, switches across all report tabs, highlights tool candidates, and links to traces", async () => {
    const spy = vi
      .spyOn(api, "getTelemetryReport")
      .mockImplementation(
        (name, filters) =>
          mock.getTelemetryReport(name, filters) as Promise<api.TelemetryReportResponse>,
      );
    renderWithQuery(<TelemetryView />);

    // Overview loads by default and includes clickable trace link
    expect(await screen.findByText("Activity by day")).toBeInTheDocument();
    const traceLink = await screen.findByRole("link", { name: /\.jsonl/i });
    expect(traceLink.getAttribute("href")).toMatch(/^\/traces\?trace=/);

    // Switch to Shell tab -> shows Tool candidate badge
    fireEvent.click(screen.getByRole("tab", { name: "Shell" }));
    expect(await screen.findByText("git status")).toBeInTheDocument();
    expect(screen.getByText("Tool candidate")).toBeInTheDocument();

    // Switch to Tools tab
    fireEvent.click(screen.getByRole("tab", { name: "Tools" }));
    expect(await screen.findByText("run_bash")).toBeInTheDocument();

    // Switch to Approvals tab
    fireEvent.click(screen.getByRole("tab", { name: "Approvals" }));
    expect(await screen.findByText("exec")).toBeInTheDocument();

    // Switch to Failures tab
    fireEvent.click(screen.getByRole("tab", { name: "Failures" }));
    expect(await screen.findByText("doom_loop")).toBeInTheDocument();

    // Switch to Cost tab -> local model shows "–" for cost
    fireEvent.click(screen.getByRole("tab", { name: "Cost" }));
    expect(await screen.findByText(/ollama:qwen3\.5:9b/)).toBeInTheDocument();
    expect(screen.getByText("–")).toBeInTheDocument();

    // Switch to Issues tab (M13) -> shows checks by severity and trace link
    fireEvent.click(screen.getByRole("tab", { name: "Issues" }));
    expect(await screen.findByText("Issues by Check")).toBeInTheDocument();
    expect(screen.getAllByText("verify_failed_at_end").length).toBeGreaterThan(0);
    expect(screen.getAllByText("changed_without_verify").length).toBeGreaterThan(0);

    // Toggle include evals -> passes include_evals: true
    fireEvent.click(screen.getByLabelText("Include eval traces"));
    await waitFor(() => {
      expect(spy).toHaveBeenLastCalledWith(
        "issues",
        expect.objectContaining({ include_evals: true }),
      );
    });
  });
});
