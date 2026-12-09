import { Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";

import { cn } from "@/lib/utils";

type Theme = "light" | "dark";

export const THEME_STORAGE_KEY = "maverick-theme";

/** Runs before hydration so a saved or device theme never flashes the wrong colors. */
export const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem("${THEME_STORAGE_KEY}");var d=t==="dark"||(t!=="light"&&window.matchMedia("(prefers-color-scheme: dark)").matches);document.documentElement.classList.toggle("dark",d);document.documentElement.style.colorScheme=d?"dark":"light";}catch(e){}})()`;

function applyTheme(theme: Theme) {
  document.documentElement.classList.toggle("dark", theme === "dark");
  document.documentElement.style.colorScheme = theme;
}

export function ThemeToggle({ collapsed = false }: { collapsed?: boolean }) {
  // SSR always starts dark; the effect reconciles with the class set by the head script.
  const [theme, setTheme] = useState<Theme>("dark");

  useEffect(() => {
    setTheme(document.documentElement.classList.contains("dark") ? "dark" : "light");
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const followDevice = (event: MediaQueryListEvent) => {
      try {
        if (localStorage.getItem(THEME_STORAGE_KEY)) return;
      } catch {
        // Storage can be unavailable; following the device still works.
      }
      const next: Theme = event.matches ? "dark" : "light";
      applyTheme(next);
      setTheme(next);
    };
    media.addEventListener("change", followDevice);
    return () => media.removeEventListener("change", followDevice);
  }, []);

  const choose = (next: Theme) => {
    applyTheme(next);
    setTheme(next);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // The visual switch still works when persistence is blocked.
    }
  };

  return (
    <div
      role="group"
      aria-label="Color theme"
      className={cn(
        "flex rounded-lg border border-border/70 bg-background/60 p-1",
        collapsed ? "flex-col gap-1 border-transparent bg-transparent p-0" : "gap-1",
      )}
    >
      {(["light", "dark"] as const).map((value) => {
        const Icon = value === "light" ? Sun : Moon;
        const selected = theme === value;
        return (
          <button
            key={value}
            type="button"
            aria-label={`${value === "light" ? "Light" : "Dark"} mode`}
            aria-pressed={selected}
            title={`${value === "light" ? "Light" : "Dark"} mode`}
            onClick={() => choose(value)}
            className={cn(
              "flex h-7 flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-md text-[11px] font-medium capitalize transition-all focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
              collapsed && "size-8 flex-none",
              selected
                ? "bg-card text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Icon className="size-3.5" />
            {!collapsed && value}
          </button>
        );
      })}
    </div>
  );
}
