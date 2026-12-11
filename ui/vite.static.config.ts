import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import tsConfigPaths from "vite-tsconfig-paths";

export default defineConfig({
  envDir: false,
  plugins: [tsConfigPaths(), tailwindcss(), react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  define: {
    "import.meta.env.VITE_USE_MOCK": JSON.stringify("false"),
    "import.meta.env.VITE_STATIC_SPA": JSON.stringify("true"),
    "import.meta.env.VITE_API_URL": JSON.stringify(""),
    "import.meta.env.VITE_MAVERICK_TOKEN": JSON.stringify(""),
  },
  build: {
    outDir: path.resolve(__dirname, "../src/maverick_harness/server/static"),
    emptyOutDir: true,
  },
});
