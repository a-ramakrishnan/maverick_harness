import * as fs from "node:fs";
import * as path from "node:path";
import * as esbuild from "esbuild";

const pkg = JSON.parse(fs.readFileSync(path.resolve("package.json"), "utf-8"));
const appVersion = String(pkg.version || "").trim();
if (!appVersion) {
  throw new Error("desktop/package.json is missing a valid version.");
}

const watch = process.argv.includes("--watch");

const ctx = await esbuild.context({
  entryPoints: ["src/main.ts"],
  bundle: true,
  outfile: "dist/main.js",
  external: ["electron"],
  format: "cjs",
  platform: "node",
  target: "node20",
  sourcemap: true,
  logLevel: "info",
  define: {
    __MEL_APP_VERSION__: JSON.stringify(appVersion),
  },
});

if (watch) {
  await ctx.watch();
} else {
  await ctx.rebuild();
  await ctx.dispose();
}
