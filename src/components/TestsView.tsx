import { useState } from 'react';
import { CheckCircle2, Loader2, Play, ShieldAlert } from 'lucide-react';
import { api } from '../api';
import type { OverviewResponse, TestSuiteResponse } from '../types';

interface TestsViewProps {
  overview: OverviewResponse;
}

export function TestsView({ overview }: TestsViewProps) {
  const [suite, setSuite] = useState<TestSuiteResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [invalidResp, setInvalidResp] = useState<{
    status: number;
    body: string;
  } | null>(null);
  const [testingInvalid, setTestingInvalid] = useState(false);

  async function handleRunSuite() {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runTests();
      setSuite(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Test run failed.');
    } finally {
      setRunning(false);
    }
  }

  async function handleTestInvalidInput() {
    setTestingInvalid(true);
    setInvalidResp(null);
    try {
      const res = await api.rawFetch('POST', '/api/score', {
        features: {
          amount: 5000,
          hour: 2,
          dist_home_km: 40,
          txn_last_24h: 3,
          amt_to_avg: 2.1,
        },
      });
      setInvalidResp({
        status: res.status,
        body: JSON.stringify(res.data, null, 2),
      });
    } finally {
      setTestingInvalid(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Tests &amp; Validation (Table 6.1)
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Execute all five unit, integration, and Shapley property tests directly inside the live Python backend and compare against the report.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void handleRunSuite()}
          disabled={running}
          className="inline-flex items-center gap-2 px-4 py-2 bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 text-white text-sm font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start"
        >
          {running ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Play className="h-4 w-4" />
          )}
          {running ? 'Running in Python...' : 'Run All 5 Tests'}
        </button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {/* Table 6.1 Results */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Live Test Suite Results
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {suite
                ? `Last executed at ${new Date(suite.executedAt).toLocaleTimeString()} · ${suite.passed} of ${suite.total} passed`
                : 'Click "Run All 5 Tests" to execute these checks live in Python.'}
            </p>
          </div>
          {suite && (
            <div className="flex items-center gap-1.5 text-sm font-medium text-[#0F766E]">
              <CheckCircle2 className="h-4 w-4" />
              <span className="tabular-nums">
                {suite.passed}/{suite.total} Pass
              </span>
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
                <th className="py-3 px-5 text-left">No.</th>
                <th className="py-3 px-4 text-left">Test Description</th>
                <th className="py-3 px-4 text-left">Expected Result</th>
                <th className="py-3 px-4 text-left">Report Result</th>
                <th className="py-3 px-4 text-left">Live Python Result</th>
                <th className="py-3 px-5 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(suite?.results ?? overview.reportBenchmarks.testCases).map((tc) => {
                const liveActual =
                  'actual' in tc && typeof tc.actual === 'string' ? tc.actual : null;
                const status =
                  'status' in tc && (tc.status === 'Pass' || tc.status === 'Fail')
                    ? tc.status
                    : null;
                const detail =
                  'detail' in tc && typeof tc.detail === 'string' ? tc.detail : null;
                return (
                  <tr key={tc.no} className="align-top">
                    <td className="py-3.5 px-5 font-mono text-xs text-slate-500 tabular-nums">
                      {tc.no}
                    </td>
                    <td className="py-3.5 px-4 font-medium text-slate-900">
                      {tc.description}
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">
                      {tc.expected}
                    </td>
                    <td className="py-3.5 px-4 text-xs font-mono text-slate-500 tabular-nums">
                      {tc.reportActual}
                    </td>
                    <td className="py-3.5 px-4 text-xs font-mono text-slate-800 tabular-nums">
                      {liveActual ?? 'Not run yet'}
                      {detail && (
                        <div className="mt-1 font-sans text-[11px] text-slate-500">
                          {detail}
                        </div>
                      )}
                    </td>
                    <td className="py-3.5 px-5 text-right text-xs font-semibold">
                      {status ? (
                        <span
                          className={
                            status === 'Pass' ? 'text-[#0F766E]' : 'text-[#DC2626]'
                          }
                        >
                          {status}
                        </span>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Validation Demo for Test Case 5 */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="max-w-2xl">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-slate-700" />
              <h2 className="text-sm font-semibold text-slate-900">
                Try Input Validation Live (Test Case 5)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-600 leading-relaxed">
              Send a deliberately incomplete payload containing only 5 features to{' '}
              <span className="font-mono">POST /api/score</span>. Python raises a real{' '}
              <span className="font-mono">ValueError</span>, and Express returns HTTP 400 to the browser.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleTestInvalidInput()}
            disabled={testingInvalid}
            className="px-4 py-2 bg-slate-900 hover:bg-slate-800 disabled:opacity-60 text-white text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start"
          >
            {testingInvalid ? 'Sending...' : 'Send 5-Feature Request'}
          </button>
        </div>

        {invalidResp && (
          <div className="mt-4 bg-slate-950 text-slate-100 rounded-md p-4 overflow-x-auto">
            <div className="text-xs font-mono text-amber-400 mb-2">
              HTTP {invalidResp.status} Bad Request — Returned by Python 3.11
            </div>
            <pre className="text-xs font-mono leading-relaxed">{invalidResp.body}</pre>
          </div>
        )}
      </section>

      {/* Dataset Split & Limitations Note */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-lg p-6">
          <h3 className="text-sm font-semibold text-slate-900">
            Stratified Split Verification
          </h3>
          <div className="mt-3 space-y-2 text-xs text-slate-600">
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span>Training Set (56%)</span>
              <span className="font-mono tabular-nums text-slate-900">
                {overview.dataset.train.toLocaleString()} records
              </span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span>Validation Set (14%)</span>
              <span className="font-mono tabular-nums text-slate-900">
                {overview.dataset.validation.toLocaleString()} records
              </span>
            </div>
            <div className="flex justify-between py-1.5">
              <span>Held-Out Test Set (30%)</span>
              <span className="font-mono tabular-nums text-slate-900">
                {overview.dataset.test.toLocaleString()} records ({overview.dataset.testFrauds} frauds)
              </span>
            </div>
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-lg p-6">
          <h3 className="text-sm font-semibold text-slate-900">
            Testing Limitations (Chapter 6.4)
          </h3>
          <p className="mt-2 text-xs text-slate-600 leading-relaxed">
            These checks verify pipeline correctness, input rejection, and mathematical properties of exact Shapley values. Additivity holds by construction for exact coalition enumeration, so passing confirms implementation accuracy rather than business usefulness. A production system would also add time-based splits, load testing, and analyst user studies.
          </p>
        </section>
      </div>
    </div>
  );
}
