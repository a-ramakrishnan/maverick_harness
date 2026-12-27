import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";

import { THEME_INIT_SCRIPT, THEME_STORAGE_KEY, ThemeToggle } from "@/components/shell/ThemeToggle";

describe("Theme switching", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.classList.remove("dark");
    document.documentElement.style.colorScheme = "light";
  });

  it("defaults to light mode when no preference is saved", () => {
    window.eval(THEME_INIT_SCRIPT);
    render(<ThemeToggle />);

    const light = screen.getByRole("button", { name: "Light mode" });
    const dark = screen.getByRole("button", { name: "Dark mode" });

    expect(document.documentElement).not.toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("light");
    expect(light).toHaveAttribute("aria-pressed", "true");
    expect(dark).toHaveAttribute("aria-pressed", "false");
  });

  it("restores dark mode when explicitly saved in storage", () => {
    localStorage.setItem(THEME_STORAGE_KEY, "dark");
    window.eval(THEME_INIT_SCRIPT);
    render(<ThemeToggle />);

    const dark = screen.getByRole("button", { name: "Dark mode" });
    expect(document.documentElement).toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("dark");
    expect(dark).toHaveAttribute("aria-pressed", "true");
  });

  it("applies and persists an explicit light theme", () => {
    document.documentElement.classList.add("dark");
    document.documentElement.style.colorScheme = "dark";
    render(<ThemeToggle />);

    const light = screen.getByRole("button", { name: "Light mode" });
    fireEvent.click(light);

    expect(document.documentElement).not.toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("light");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    expect(light).toHaveAttribute("aria-pressed", "true");
  });

  it("applies and persists an explicit dark theme", () => {
    render(<ThemeToggle />);

    const dark = screen.getByRole("button", { name: "Dark mode" });
    fireEvent.click(dark);

    expect(document.documentElement).toHaveClass("dark");
    expect(document.documentElement.style.colorScheme).toBe("dark");
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
    expect(dark).toHaveAttribute("aria-pressed", "true");
  });
});
