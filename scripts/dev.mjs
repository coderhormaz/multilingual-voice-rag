import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const isWindows = process.platform === "win32";
const apiOnly = process.argv.includes("--api-only");
const localPython = join(root, ".venv", isWindows ? "Scripts/python.exe" : "bin/python");
const python = existsSync(localPython) ? localPython : isWindows ? "python" : "python3";
const npmCliCandidates = [
  process.env.npm_execpath,
  join(dirname(process.execPath), "node_modules", "npm", "bin", "npm-cli.js"),
].filter(Boolean);
const npmCli = npmCliCandidates.find((candidate) => existsSync(candidate));
const children = [];
let shuttingDown = false;

function start(command, args, label) {
  const child = spawn(command, args, {
    cwd: root,
    env: process.env,
    stdio: "inherit",
  });
  children.push(child);
  child.on("error", (error) => {
    console.error(`[signal] ${label} could not start: ${error.message}`);
    shutdown(1);
  });
  child.on("exit", (code, signal) => {
    if (shuttingDown) return;
    console.error(`[signal] ${label} stopped (${signal ?? `exit ${code ?? 1}`}).`);
    shutdown(code ?? 1);
  });
  return child;
}

function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const child of children) {
    if (!child.killed) child.kill(isWindows ? undefined : "SIGTERM");
  }
  process.exitCode = code;
}

if (!existsSync(join(root, ".env"))) {
  console.warn("[signal] .env is missing. The production pipeline will stay unavailable until its required configuration is supplied.");
}

start(
  python,
  [
    "-m",
    "uvicorn",
    "app.main:app",
    "--app-dir",
    "backend",
    "--reload",
    "--reload-dir",
    "backend",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
  ],
  "FastAPI",
);

if (!apiOnly) {
  if (npmCli) start(process.execPath, [npmCli, "--prefix", "frontend", "run", "dev"], "Next.js");
  else start("npm", ["--prefix", "frontend", "run", "dev"], "Next.js");
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));
