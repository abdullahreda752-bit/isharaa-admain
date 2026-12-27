import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const root = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(root, "client/src") } },
  root: path.resolve(root, "client"),
  publicDir: path.resolve(root, "client/public"),
  build: { outDir: path.resolve(root, "dist/public"), emptyOutDir: true },
  server: {
    host: "0.0.0.0",
    port: Number(process.env.PORT ?? 3000),
    strictPort: true,
    allowedHosts: [".manuspre.computer", ".manus.computer", "localhost", "127.0.0.1"],
  },
  appType: "spa",
});
