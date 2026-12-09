import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";

import { THEME_STORAGE_KEY, ThemeToggle } from "@/components/shell/ThemeToggle";

describe("Theme switching", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.classList.add("dark");
    document.documentElement.style.colorScheme = "dark";
  });

  it("applies and persists an explicit light theme", () => {
    render(<ThemeToggle />);

    const light = screen.getByRole("button", { name: "Light mode" });
    fireEvent.click(light);

    expect(document.documentElement).not.toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("light");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    expect(light).toHaveAttribute("aria-pressed", "true");
  });

  it("applies and persists an explicit dark theme", () => {
    document.documentElement.classList.remove("dark");
    render(<ThemeToggle />);

    const dark = screen.getByRole("button", { name: "Dark mode" });
    fireEvent.click(dark);

    expect(document.documentElement).toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("dark");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(dark).toHaveAttribute("aria-pressed", "true");
  });
});
