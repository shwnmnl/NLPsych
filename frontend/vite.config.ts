import { defineConfig, loadEnv, searchForWorkspaceRoot } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const publicSite = mode === "public";
  const publicDemo = mode === "public-demo";
  const staticMode = mode === "static" || publicDemo;
  return {
    plugins: [react()],
    publicDir: publicSite || publicDemo ? "public" : false,
    base: publicSite || staticMode ? env.NLPSYCH_BASE_PATH || "./" : "/",
    build: {
      outDir: publicSite
        ? "dist-public"
        : publicDemo
          ? "dist-public/demo"
          : staticMode
            ? "dist-static"
            : resolve(import.meta.dirname, "../src/nlpsych_web/web_assets"),
      emptyOutDir: !publicDemo,
      sourcemap: false,
    },
    define: {
      "import.meta.env.VITE_NLPSYCH_DATA_SOURCE": JSON.stringify(staticMode ? "static" : "api"),
      "import.meta.env.VITE_NLPSYCH_SITE_MODE": JSON.stringify(publicSite ? "public" : "workspace"),
    },
    server: {
      host: "127.0.0.1",
      port: 5173,
      proxy: { "/api": "http://127.0.0.1:8766" },
      // The guide bundles ../docs/*.md; let the dev server read that folder (and nothing else outside).
      fs: {
        allow: [searchForWorkspaceRoot(process.cwd()), resolve(import.meta.dirname, "../docs")],
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: "./src/test/setup.ts",
      // Full-workspace render tests take a few seconds; the 5 s default is flaky under load.
      testTimeout: 15000,
      css: true,
    },
  };
});
