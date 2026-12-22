import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import tsConfigPaths from "vite-tsconfig-paths";

export default defineConfig({
  envDir: false,
  publicDir: false,
  plugins: [tsConfigPaths(), tailwindcss(), react()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
  define: {
    "import.meta.env.VITE_USE_MOCK": JSON.stringify("false"),
    "import.meta.env.VITE_STATIC_SPA": JSON.stringify("true"),
    "import.meta.env.VITE_API_URL": JSON.stringify(""),
    "import.meta.env.VITE_MAVERICK_TOKEN": JSON.stringify(""),
    "process.env.NODE_ENV": JSON.stringify("production"),
  },
  build: {
    outDir: path.resolve(import.meta.dirname, "../editors/vscode/media"),
    emptyOutDir: false,
    cssCodeSplit: false,
    sourcemap: false,
    lib: {
      entry: path.resolve(import.meta.dirname, "./src/vscode/main.tsx"),
      name: "MelVscodeWebview",
      formats: ["iife"],
      fileName: () => "webview.js",
    },
    rollupOptions: {
      output: {
        assetFileNames: (assetInfo) => {
          if (assetInfo.names?.some((n) => n.endsWith(".css"))) {
            return "webview.css";
          }
          return "assets/[name][extname]";
        },
      },
    },
  },
});
