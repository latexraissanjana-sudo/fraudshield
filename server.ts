import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { type Request, type Response } from 'express';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const PYTHON_PORT = Number(process.env.PYTHON_API_PORT || 5001);
const PYTHON_BASE_URL = `http://127.0.0.1:${PYTHON_PORT}`;
const PYTHON_SCRIPT = path.resolve(__dirname, 'backend', 'api_server.py');

let pythonProcess: ChildProcess | null = null;
let pythonReady = false;
let pythonBootError: string | null = null;

function resolvePythonCommand(): { cmd: string; prefixArgs: string[] } | null {
  const candidates: Array<{ cmd: string; prefixArgs: string[] }> = [];
  if (process.env.PYTHON_BIN) {
    candidates.push({ cmd: process.env.PYTHON_BIN, prefixArgs: [] });
  }
  candidates.push({ cmd: 'python3', prefixArgs: [] });
  candidates.push({ cmd: 'python', prefixArgs: [] });
  if (process.platform === 'win32') {
    candidates.push({ cmd: 'py', prefixArgs: ['-3'] });
  }

  for (const candidate of candidates) {
    const check = spawnSync(candidate.cmd, [...candidate.prefixArgs, '--version'], {
      stdio: 'ignore',
      timeout: 3000,
    });
    if (check.status === 0) {
      return candidate;
    }
  }
  return null;
}

async function waitForPython(timeoutMs = 35000): Promise<void> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(`${PYTHON_BASE_URL}/health`, {
        signal: AbortSignal.timeout(1500),
      });
      if (res.ok) {
        pythonReady = true;
        pythonBootError = null;
        return;
      }
    } catch {
      // Python backend is still initializing synthetic data & training models
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  pythonBootError = 'Python ML backend did not become ready in time.';
}

function startPythonBackend(): void {
  if (!fs.existsSync(PYTHON_SCRIPT)) {
    pythonBootError = `Python backend script not found at ${PYTHON_SCRIPT}`;
    console.error(`[server] ${pythonBootError}`);
    return;
  }

  const py = resolvePythonCommand();
  if (!py) {
    pythonBootError =
      'Python 3 was not found in PATH. Install Python 3.10+ (or set PYTHON_BIN) and retry.';
    console.error(`[server] ${pythonBootError}`);
    return;
  }

  console.log(`[server] Starting Python ML & Shapley backend via "${py.cmd}"...`);
  pythonProcess = spawn(py.cmd, [...py.prefixArgs, PYTHON_SCRIPT], {
    cwd: path.resolve(__dirname, 'backend'),
    env: {
      ...process.env,
      PYTHON_API_PORT: String(PYTHON_PORT),
      PYTHONUNBUFFERED: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  pythonProcess.stdout?.on('data', (chunk) => {
    process.stdout.write(chunk);
  });
  pythonProcess.stderr?.on('data', (chunk) => {
    process.stderr.write(chunk);
  });
  pythonProcess.on('exit', (code, signal) => {
    pythonReady = false;
    if (signal !== 'SIGTERM' && signal !== 'SIGINT') {
      pythonBootError = `Python process exited unexpectedly (code=${code}, signal=${signal}).`;
      console.error(`[server] ${pythonBootError}`);
    }
  });
  pythonProcess.on('error', (err) => {
    pythonReady = false;
    pythonBootError = `Failed to spawn python3: ${err.message}`;
    console.error(`[server] ${pythonBootError}`);
  });
}

function cleanupPython(): void {
  if (pythonProcess && !pythonProcess.killed) {
    pythonProcess.kill('SIGTERM');
    pythonProcess = null;
  }
}

process.on('SIGINT', () => {
  cleanupPython();
  process.exit(0);
});
process.on('SIGTERM', () => {
  cleanupPython();
  process.exit(0);
});
process.on('exit', cleanupPython);

// Allowlisted proxy paths to Python REST API (prevents arbitrary path forwarding)
const ALLOWED_GET_PATHS = new Set([
  '/health',
  '/overview',
  '/threshold',
  '/transactions',
  '/sample-cases',
  '/decisions',
]);

const ALLOWED_POST_PATHS = new Set([
  '/score',
  '/run-tests',
  '/decisions',
]);

async function proxyToPython(req: Request, res: Response, targetPath: string): Promise<void> {
  if (!pythonReady) {
    await waitForPython(15000);
    if (!pythonReady) {
      res.status(503).json({
        error: pythonBootError || 'Python backend is still training models. Please retry in a few seconds.',
      });
      return;
    }
  }

  const queryIndex = req.originalUrl.indexOf('?');
  const queryString = queryIndex >= 0 ? req.originalUrl.slice(queryIndex) : '';
  const url = `${PYTHON_BASE_URL}${targetPath}${queryString}`;

  try {
    const fetchOpts: RequestInit = {
      method: req.method,
      headers: {
        'Content-Type': 'application/json',
      },
      signal: AbortSignal.timeout(15000),
    };

    if (req.method === 'POST') {
      fetchOpts.body = JSON.stringify(req.body ?? {});
    }

    const pyRes = await fetch(url, fetchOpts);
    const text = await pyRes.text();
    res.status(pyRes.status);
    res.setHeader('Content-Type', pyRes.headers.get('content-type') || 'application/json; charset=utf-8');
    res.setHeader('X-Proxied-By', 'Express');
    res.setHeader('X-Backend-Runtime', pyRes.headers.get('x-backend-runtime') || 'Python 3.11');
    res.send(text);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unknown proxy error';
    res.status(502).json({ error: `Could not reach Python backend: ${message}` });
  }
}

async function createServer(): Promise<void> {
  startPythonBackend();
  const readyPromise = waitForPython(35000);

  const app = express();
  app.use(express.json({ limit: '64kb' }));

  // Express-level runtime summary combining Node proxy + Python ML worker status
  app.get('/api/runtime-info', async (_req: Request, res: Response) => {
    let pythonHealth: Record<string, unknown> | null = null;
    if (pythonReady) {
      try {
        const r = await fetch(`${PYTHON_BASE_URL}/health`, { signal: AbortSignal.timeout(1500) });
        if (r.ok) {
          pythonHealth = (await r.json()) as Record<string, unknown>;
        }
      } catch {
        pythonHealth = null;
      }
    }
    res.json({
      webGateway: {
        runtime: `Node.js ${process.version}`,
        framework: 'Express 4',
        port: PORT,
      },
      mlBackend: {
        ready: pythonReady,
        port: PYTHON_PORT,
        error: pythonBootError,
        health: pythonHealth,
      },
      reportPdfUrl: '/assets/aistudio/XAI_Fraud_Detection_Report_v3_87fd98ab.pdf',
    });
  });

  // Download/view helper for the local Python scikit-learn reference script
  app.get('/api/sklearn-reference', (_req: Request, res: Response) => {
    const refPath = path.resolve(__dirname, 'backend', 'report_sklearn_reference.py');
    const reqPath = path.resolve(__dirname, 'backend', 'requirements.txt');
    const code = fs.existsSync(refPath) ? fs.readFileSync(refPath, 'utf-8') : '';
    const requirements = fs.existsSync(reqPath) ? fs.readFileSync(reqPath, 'utf-8') : '';
    res.json({ code, requirements });
  });

  // Strict allowlisted proxy routes -> Python API (127.0.0.1:5001)
  app.get('/api/*', (req: Request, res: Response) => {
    const subpath = req.path.replace(/^\/api/, '');
    if (!ALLOWED_GET_PATHS.has(subpath)) {
      res.status(404).json({ error: `Unknown API route: ${req.path}` });
      return;
    }
    void proxyToPython(req, res, subpath);
  });

  app.post('/api/*', (req: Request, res: Response) => {
    const subpath = req.path.replace(/^\/api/, '');
    if (!ALLOWED_POST_PATHS.has(subpath)) {
      res.status(404).json({ error: `Unknown API route: ${req.path}` });
      return;
    }
    void proxyToPython(req, res, subpath);
  });

  // Mount Vite middleware in dev, or serve static dist/ in production
  const distDir = path.resolve(__dirname, 'dist');
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distDir);

  if (isProd) {
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.resolve(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  // Wait briefly for Python to finish booting before reporting server ready
  await readyPromise.catch(() => {});

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[server] Web gateway listening on http://localhost:${PORT} (Python ML API on 127.0.0.1:${PYTHON_PORT})`);
  });
}

createServer().catch((err) => {
  console.error('[server] Fatal startup error:', err);
  cleanupPython();
  process.exit(1);
});
