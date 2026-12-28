import type {
  AnalystDecision,
  ModelId,
  OverviewResponse,
  RuntimeInfoResponse,
  SampleCasePreset,
  ScoreResponse,
  TestSuiteResponse,
  ThresholdResponse,
  TransactionFeatures,
  TransactionsResponse,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg =
      typeof data?.error === 'string'
        ? data.error
        : `Request failed with status ${res.status}`;
    const err = new Error(msg) as Error & { status?: number; exceptionType?: string };
    err.status = res.status;
    if (typeof data?.exceptionType === 'string') {
      err.exceptionType = data.exceptionType;
    }
    throw err;
  }
  return data as T;
}

export const api = {
  getOverview: () => requestJson<OverviewResponse>('/api/overview'),
  getRuntimeInfo: () => requestJson<RuntimeInfoResponse>('/api/runtime-info'),
  getSklearnReference: () =>
    requestJson<{ code: string; requirements: string }>('/api/sklearn-reference'),
  getSampleCases: () =>
    requestJson<{ presets: SampleCasePreset[] }>('/api/sample-cases'),
  scoreTransaction: (features: Partial<TransactionFeatures>, modelId: ModelId) =>
    requestJson<ScoreResponse>('/api/score', {
      method: 'POST',
      body: JSON.stringify({ features, modelId }),
    }),
  getThresholdAnalysis: (modelId: ModelId, threshold?: number) => {
    const qs = new URLSearchParams({ model: modelId });
    if (typeof threshold === 'number') {
      qs.set('t', threshold.toFixed(3));
    }
    return requestJson<ThresholdResponse>(`/api/threshold?${qs.toString()}`);
  },
  getTransactions: (modelId: ModelId, filter: string, query: string) => {
    const qs = new URLSearchParams({
      model: modelId,
      filter,
      q: query,
      limit: '70',
    });
    return requestJson<TransactionsResponse>(`/api/transactions?${qs.toString()}`);
  },
  getDecisions: () =>
    requestJson<{ items: AnalystDecision[] }>('/api/decisions'),
  recordDecision: (payload: {
    txId: string;
    verdict: AnalystDecision['verdict'];
    note: string;
    score: number;
    modelId: ModelId;
  }) =>
    requestJson<AnalystDecision>('/api/decisions', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runTests: () =>
    requestJson<TestSuiteResponse>('/api/run-tests', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  rawFetch: async (method: 'GET' | 'POST', url: string, body?: unknown) => {
    const started = performance.now();
    const res = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: method === 'POST' ? JSON.stringify(body ?? {}) : undefined,
    });
    const elapsedMs = Math.round(performance.now() - started);
    const text = await res.text();
    let parsed: unknown = text;
    try {
      parsed = JSON.parse(text);
    } catch {
      // Keep plain text
    }
    return {
      status: res.status,
      elapsedMs,
      backendRuntime: res.headers.get('x-backend-runtime') || 'Express / Node.js',
      data: parsed,
    };
  },
};
