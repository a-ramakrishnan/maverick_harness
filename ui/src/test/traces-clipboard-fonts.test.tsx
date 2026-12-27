import * as fs from "node:fs";
import * as path from "node:path";
import { describe, expect, it } from "vitest";

describe("Local font bundling & traces copy fallback (M46 PR 2 review fixes)", () => {
  it("removes all Google Fonts links from ui/index.html and __root.tsx", () => {
    const indexHtml = fs.readFileSync(path.resolve(__dirname, "../../index.html"), "utf-8");
    const rootTsx = fs.readFileSync(path.resolve(__dirname, "../routes/__root.tsx"), "utf-8");
    expect(indexHtml).not.toContain("fonts.googleapis.com");
    expect(indexHtml).not.toContain("fonts.gstatic.com");
    expect(rootTsx).not.toContain("fonts.googleapis.com");
    expect(rootTsx).not.toContain("fonts.gstatic.com");
  });

  it("ships OFL font licenses alongside bundled Manrope and IBM Plex Mono", () => {
    const fontsDir = path.resolve(__dirname, "../../public/fonts");
    expect(fs.existsSync(path.join(fontsDir, "LICENSE-Manrope-OFL.txt"))).toBe(true);
    expect(fs.existsSync(path.join(fontsDir, "LICENSE-IBMPlexMono-OFL.txt"))).toBe(true);
  });

  it("handles clipboard copy rejection cleanly in traces.tsx with a visible message", () => {
    const tracesSrc = fs.readFileSync(path.resolve(__dirname, "../routes/traces.tsx"), "utf-8");
    expect(tracesSrc).toContain("navigator.clipboard.writeText(previewJson)");
    expect(tracesSrc).toContain("Could not copy to clipboard");
  });
});
