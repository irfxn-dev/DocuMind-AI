import { spawnSync } from "node:child_process";

const result = spawnSync("npm", ["run", "build"], {
  stdio: "inherit",
  shell: true,
  env: {
    ...process.env,
    VITE_API_BASE_URL: process.env.E2E_API_BASE_URL || "http://127.0.0.1:8010",
  },
});

process.exit(result.status ?? 1);
