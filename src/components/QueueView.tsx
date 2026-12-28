import { useEffect, useState } from 'react';
import { Loader2, Search } from 'lucide-react';
import { api } from '../api';
import type {
  AnalystDecision,
  ModelId,
  QueueItem,
  TransactionFeatures,
  TransactionsResponse,
} from '../types';

interface QueueViewProps {
  activeModel: ModelId;
  onModelChange: (model: ModelId) => void;
  onInspectTransaction: (txId: string, features: TransactionFeatures) => void;
  decisionsVersion: number;
}

const FILTER_TABS = [
  { id: 'all', label: 'All Sampled' },
  { id: 'flagged', label: 'Flagged Alerts' },
  { id: 'fraud_actual', label: 'Actual Frauds' },
  { id: 'genuine', label: 'Routine / Low Risk' },
  { id: 'reviewed', label: 'Reviewed' },
];

const VERDICT_LABEL: Record<AnalystDecision['verdict'], string> = {
  confirmed_fraud: 'Confirmed Fraud',
  false_alarm: 'False Alarm',
  needs_customer_check: 'Needs Check',
};

export function QueueView({
  activeModel,
  onModelChange,
  onInspectTransaction,
  decisionsVersion,
}: QueueViewProps) {
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [data, setData] = useState<TransactionsResponse | null>(null);
  const [decisions, setDecisions] = useState<AnalystDecision[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      api.getTransactions(activeModel, filter, query),
      api.getDecisions(),
    ])
      .then(([txRes, decRes]) => {
        if (!active) return;
        setData(txRes);
        setDecisions(decRes.items);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeModel, filter, query, decisionsVersion]);

  function handleInspect(item: QueueItem) {
    onInspectTransaction(item.txId, item.features);
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Analyst Alert Queue
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Sampled transactions from the held-out test set scored by Python. Select any row to compute its exact Shapley explanation.
          </p>
        </div>

        <select
          value={activeModel}
          onChange={(e) => onModelChange(e.target.value as ModelId)}
          aria-label="Select model for queue scoring"
          className="px-3 py-2 text-xs font-medium bg-white border border-slate-200 rounded-md text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8] self-start"
        >
          <option value="gradient_boosting">Gradient Boosting</option>
          <option value="logistic_regression">Logistic Regression</option>
          <option value="random_forest">Random Forest</option>
        </select>
      </div>

      {/* Filters & Search Toolbar */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg overflow-x-auto max-w-full">
          {FILTER_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setFilter(t.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filter === t.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="relative w-full lg:w-64">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search ID, amount, hour..."
            className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
          />
        </div>
      </div>

      {/* Transactions Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-3 border-b border-slate-200 flex items-center justify-between text-xs text-slate-500">
          <span>
            {data
              ? `${data.total} matching test records · Threshold ${data.threshold.toFixed(3)}`
              : 'Loading records...'}
          </span>
          {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-slate-400" />}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-2.5 px-5 text-left">Record</th>
                <th className="py-2.5 px-3 text-right">Amount</th>
                <th className="py-2.5 px-3 text-right">Hour</th>
                <th className="py-2.5 px-3 text-right">Dist (km)</th>
                <th className="py-2.5 px-3 text-right">Ratio</th>
                <th className="py-2.5 px-3 text-right">Score</th>
                <th className="py-2.5 px-3 text-left">Decision</th>
                <th className="py-2.5 px-3 text-left">Ground Truth</th>
                <th className="py-2.5 px-5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data && data.items.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-10 px-6 text-center text-sm text-slate-500">
                    No sampled transactions match the current filter.
                  </td>
                </tr>
              )}
              {data?.items.map((item) => (
                <tr
                  key={item.txId}
                  className="hover:bg-slate-50/80 transition-colors"
                >
                  <td className="py-2.5 px-5 font-mono font-medium text-slate-900">
                    {item.txId}
                    {item.review && (
                      <div className="font-sans text-[11px] font-normal text-[#1D4ED8]">
                        {VERDICT_LABEL[item.review.verdict]}
                      </div>
                    )}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                    {item.features.amount.toLocaleString('en-IN', {
                      maximumFractionDigits: 0,
                    })}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                    {Math.round(item.features.hour)}:00
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                    {item.features.dist_home_km.toFixed(1)}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                    {item.features.amt_to_avg.toFixed(2)}×
                  </td>
                  <td
                    className={`py-2.5 px-3 text-right font-mono tabular-nums font-semibold ${
                      item.flagged ? 'text-[#B91C1C]' : 'text-[#0F766E]'
                    }`}
                  >
                    {item.score.toFixed(4)}
                  </td>
                  <td className="py-2.5 px-3 text-slate-700">
                    {item.flagged ? 'Flagged' : 'Low risk'}
                  </td>
                  <td
                    className={`py-2.5 px-3 ${
                      item.actualFraud
                        ? 'font-medium text-[#B91C1C]'
                        : 'text-slate-500'
                    }`}
                  >
                    {item.actualFraud ? 'Fraud' : 'Genuine'}
                  </td>
                  <td className="py-2.5 px-5 text-right">
                    <button
                      type="button"
                      onClick={() => handleInspect(item)}
                      className="text-xs font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Explain →
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Recorded Analyst Decisions Log */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Saved Analyst Decisions ({decisions.length})
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Stored on the Python backend in analyst_decisions.json for review and future feedback loops.
          </p>
        </div>

        {decisions.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">
            No analyst reviews recorded yet. Open any transaction with &ldquo;Explain →&rdquo; and submit a review decision.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <th className="py-2.5 px-5 text-left">Decision ID</th>
                  <th className="py-2.5 px-3 text-left">Record</th>
                  <th className="py-2.5 px-3 text-left">Verdict</th>
                  <th className="py-2.5 px-3 text-right">Score</th>
                  <th className="py-2.5 px-3 text-left">Note</th>
                  <th className="py-2.5 px-5 text-right">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {decisions.map((d) => (
                  <tr key={d.id}>
                    <td className="py-2.5 px-5 font-mono text-slate-700">{d.id}</td>
                    <td className="py-2.5 px-3 font-mono text-slate-900">{d.txId}</td>
                    <td className="py-2.5 px-3 font-medium text-slate-800">
                      {VERDICT_LABEL[d.verdict]}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {d.score.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-slate-600 max-w-xs truncate">
                      {d.note || '—'}
                    </td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-500">
                      {new Date(d.createdAt).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
