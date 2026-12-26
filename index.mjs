// Magpie page service host module.
// Magpie's Bun plugin host loads this module and calls every exported function
// as an OpenCode v1 plugin entry; PageService starts the loopback HTTP service
// declared by magpie.page.service and returns an empty hooks object. Import has
// no side effects. The probe engine itself stays in search_probe.py — this
// module only supervises `python search_probe.py --ui --no-browser --port N`.

import { spawn, spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DEFAULT_PORT = 17891;
const PROJECT_DIR = path.dirname(fileURLToPath(import.meta.url));
const READY_TIMEOUT_MS = 15_000;

let started = null;      // Promise<child> for the process we spawned ourselves
let startedPort = null;
let child = null;

// Cross-platform Python lookup. Windows installers often provide only
// python.exe (no python3 command); the py launcher needs `-3` before the
// script. PYTHON overrides everything; otherwise probe candidates in order.
function probePython(command, pre = [], env = process.env) {
  try {
    const res = spawnSync(command, [...pre, '--version'], {
      stdio: 'ignore',
      timeout: 4000,
      windowsHide: true,
      env,
    });
    return !res.error && res.status === 0;
  } catch {
    return false;
  }
}

export function resolvePython(env = process.env, platform = process.platform, probe = probePython) {
  const explicit = String((env && env.PYTHON) || '').trim();
  if (explicit) return { cmd: explicit, pre: [] };
  const candidates = platform === 'win32'
    ? [
        { cmd: 'python', pre: [] },
        { cmd: 'python3', pre: [] },
        { cmd: 'py', pre: ['-3'] },
      ]
    : [
        { cmd: 'python3', pre: [] },
        { cmd: 'python', pre: [] },
      ];
  for (const candidate of candidates) {
    if (probe(candidate.cmd, candidate.pre, env)) return candidate;
  }
  return platform === 'win32' ? { cmd: 'python', pre: [] } : { cmd: 'python3', pre: [] };
}

function resolvePort(value) {
  const candidates = [value, process.env.SEARCH_PROBE_PORT, process.env.PROBE_PORT, DEFAULT_PORT];
  for (const raw of candidates) {
    const n = Number(raw);
    if (Number.isInteger(n) && n > 0 && n < 65536) return n;
  }
  return DEFAULT_PORT;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Only reuse a listener that is really this app (Server: search-probe/1.0),
// never an unrelated service that happens to hold the port.
async function probeService(port) {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/`, {
      signal: AbortSignal.timeout(1200),
      headers: { 'X-Probe-Token': '' },
    });
    return res.ok && /search-probe/i.test(res.headers.get('server') || '');
  } catch {
    return false;
  }
}

async function waitReady(port, owned, deadlineMs = READY_TIMEOUT_MS) {
  const deadline = Date.now() + deadlineMs;
  while (Date.now() < deadline) {
    if (owned && child && child.exitCode !== null) {
      throw new Error(`search_probe.py exited with code ${child.exitCode} before the port was ready`);
    }
    if (await probeService(port)) return;
    await sleep(200);
  }
  throw new Error(`search_probe.py did not listen on 127.0.0.1:${port} within ${deadlineMs}ms`);
}

function stopChild() {
  if (child && child.exitCode === null) {
    try {
      // On Windows child.kill() terminates the process (no POSIX signals).
      if (process.platform === 'win32') child.kill();
      else child.kill('SIGTERM');
    } catch { /* already gone */ }
  }
  child = null;
  started = null;
  startedPort = null;
}

// Clean up when the plugin host exits. Registered once, at import, without
// starting anything — importing the module has no side effects beyond this.
process.once('exit', stopChild);
for (const sig of ['SIGTERM', 'SIGINT']) {
  process.once(sig, () => { stopChild(); process.exit(0); });
}

async function startService(port) {
  if (await probeService(port)) return 'reused';
  const python = resolvePython();
  const script = path.join(PROJECT_DIR, 'search_probe.py');
  const proc = spawn(python.cmd, [...python.pre, script, '--ui', '--no-browser', '--port', String(port)], {
    cwd: PROJECT_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  child = proc;
  proc.stdout.on('data', (b) => process.stdout.write(`[search-probe] ${b}`));
  proc.stderr.on('data', (b) => process.stderr.write(`[search-probe] ${b}`));
  proc.once('exit', (code, signal) => {
    if (child === proc) child = null;
    if (code !== 0 && signal !== 'SIGTERM') {
      console.error(`[search-probe] service exited (code=${code}, signal=${signal})`);
    }
  });
  await waitReady(port, true);
  return 'started';
}

export const PageService = async (_input, options = {}) => {
  const port = resolvePort(options?.port);
  if (started && startedPort === port) {
    await started;
    return {};
  }
  if (started) stopChild();
  startedPort = port;
  const promise = startService(port);
  started = promise;
  try {
    const how = await promise;
    console.error(`[search-probe] page service ${how} on http://127.0.0.1:${port}`);
  } catch (err) {
    stopChild();
    console.error(`[search-probe] page service failed: ${err?.message || err}`);
    throw err;
  }
  return {};
};

// Manual smoke start: `node index.mjs` (or with the Bun plugin host's node).
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  PageService({}, { port: process.env.SEARCH_PROBE_PORT }).catch((err) => {
    console.error(`[search-probe] ${err?.message || err}`);
    process.exit(1);
  });
}
