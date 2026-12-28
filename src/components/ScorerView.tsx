import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Loader2, ShieldAlert, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import type {
  AnalystDecision,
  FeatureMeta,
  ModelId,
  ReportBenchmarks,
  SampleCasePreset,
  ScoreResponse,
  TransactionFeatures,
} from '../types';
import { ShapleyDivergingChart } from './Charts';

interface ScorerViewProps {
  featuresMeta: FeatureMeta[];
  reportBenchmarks: ReportBenchmarks;
  activeModel: ModelId;
  onModelChange: (model: ModelId) => void;
  initialFeatures: TransactionFeatures | null;
  initialTxId: string;
  onDecisionSaved: () => void;
}

const MODEL_OPTIONS: Array<{ id: ModelId; label: string }> = [
  { id: 'gradient_boosting', label: 'Gradient Boosting' },
  { id: 'logistic_regression', label: 'Logistic Regression' },
  { id: 'random_forest', label: 'Random Forest' },
];

export function ScorerView({
  featuresMeta,
  reportBenchmarks,
  activeModel,
  onModelChange,
  initialFeatures,
  initialTxId,
  onDecisionSaved,
}: ScorerViewProps) {
  const [presets, setPresets] = useState<SampleCasePreset[]>([]);
  const [form, setForm] = useState<TransactionFeatures>(
    initialFeatures ?? reportBenchmarks.flaggedCaseFig73.features
  );
  const [txId, setTxId] = useState<string>(initialTxId || 'FIG-7.3');
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Analyst feedback recording
  const [verdict, setVerdict] =
    useState<AnalystDecision['verdict']>('needs_customer_check');
  const [note, setNote] = useState('');
  const [savingDecision, setSavingDecision] = useState(false);
  const [decisionSavedMsg, setDecisionSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    api
      .getSampleCases()
      .then((res) => setPresets(res.presets))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (initialFeatures) {
      setForm(initialFeatures);
      setTxId(initialTxId || 'CUSTOM');
      void runScore(initialFeatures, activeModel);
    } else {
      void runScore(form, activeModel);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialFeatures, initialTxId]);

  async function runScore(values: TransactionFeatures, model: ModelId) {
    setLoading(true);
    setError(null);
    setDecisionSavedMsg(null);
    try {
      const res = await api.scoreTransaction(values, model);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to score transaction.');
    } finally {
      setLoading(false);
    }
  }

  function handlePreset(preset: SampleCasePreset) {
    setForm(preset.features);
    setTxId(preset.id.toUpperCase().replaceAll('_', '-'));
    void runScore(preset.features, activeModel);
  }

  function handleFieldChange(key: keyof TransactionFeatures, raw: string) {
    const val = Number(raw);
    setForm((prev) => ({
      ...prev,
      [key]: Number.isFinite(val) ? val : 0,
    }));
  }

  function handleModelSwitch(model: ModelId) {
    onModelChange(model);
    void runScore(form, model);
  }

  async function handleSaveDecision(e: React.FormEvent) {
    e.preventDefault();
    if (!result) return;
    setSavingDecision(true);
    setDecisionSavedMsg(null);
    try {
      const saved = await api.recordDecision({
        txId,
        verdict,
        note,
        score: result.explanation.score,
        modelId: result.modelId,
      });
      setNote('');
      setDecisionSavedMsg(`Recorded decision ${saved.id} in Python backend.`);
      onDecisionSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save analyst decision.');
    } finally {
      setSavingDecision(false);
    }
  }

  const additivitySum = result
    ? result.explanation.baseValue +
      result.explanation.contributions.reduce((acc, c) => acc + c.phi, 0)
    : 0;

  return (
    <div className="space-y-6">
      {/* Header + Model selector */}
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Transaction Scorer &amp; Shapley Explainer
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Submit eight transaction attributes to the Python backend to compute a fraud score and exact 256-subset Shapley explanation.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg self-start shrink-0 overflow-x-auto max-w-full">
          {MODEL_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => handleModelSwitch(opt.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeModel === opt.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Presets bar */}
      {presets.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-slate-500 mr-1">Load example:</span>
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => handlePreset(p)}
              className="px-3 py-1.5 text-xs font-medium bg-white border border-slate-200 rounded-md text-slate-700 hover:border-[#1D4ED8] hover:text-[#1D4ED8] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              title={p.subtitle}
            >
              {p.label}
            </button>
          ))}
        </div>
      )}

      {/* Main 2-column split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runScore(form, activeModel);
          }}
          className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-6 space-y-4"
        >
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Transaction Attributes (8)
              </h2>
              <p className="text-xs text-slate-500">Record ID: {txId}</p>
            </div>
            <span className="text-xs font-mono text-slate-500">POST /api/score</span>
          </div>

          <div className="space-y-3.5">
            {featuresMeta.map((f) => {
              const value = form[f.key];
              if (f.type === 'Binary') {
                return (
                  <div key={f.key} className="flex items-center justify-between gap-4">
                    <div className="min-w-0">
                      <label className="block text-xs font-medium text-slate-800">
                        {f.label}
                      </label>
                      <span className="text-[11px] font-mono text-slate-500">
                        {f.shortLabel}
                      </span>
                    </div>
                    <div className="inline-flex items-center gap-1 p-0.5 bg-slate-100 rounded-md shrink-0">
                      <button
                        type="button"
                        onClick={() =>
                          setForm((prev) => ({ ...prev, [f.key]: 0 }))
                        }
                        className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                          value === 0
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        0 · No
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setForm((prev) => ({ ...prev, [f.key]: 1 }))
                        }
                        className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                          value === 1
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        1 · Yes
                      </button>
                    </div>
                  </div>
                );
              }

              return (
                <div key={f.key}>
                  <div className="flex items-baseline justify-between mb-1">
                    <label
                      htmlFor={`field-${f.key}`}
                      className="text-xs font-medium text-slate-800"
                    >
                      {f.label}{' '}
                      <span className="font-mono font-normal text-slate-500">
                        ({f.shortLabel})
                      </span>
                    </label>
                    <span className="text-[11px] text-slate-500">{f.unit}</span>
                  </div>
                  <input
                    id={`field-${f.key}`}
                    type="number"
                    min={f.min}
                    max={f.max}
                    step={f.step}
                    value={value}
                    onChange={(e) => handleFieldChange(f.key, e.target.value)}
                    className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
                  />
                </div>
              );
            })}
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2.5 px-4 bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 text-white text-sm font-medium rounded-md transition-colors flex items-center justify-center gap-2 cursor-pointer"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            {loading ? 'Computing Exact Shapley...' : 'Score & Explain Transaction'}
          </button>

          {error && (
            <div className="p-3 bg-red-50 border border-red-200 rounded-md flex items-start gap-2 text-xs text-red-800">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </form>

        {/* Right: Results & Explanations */}
        <div className="xl:col-span-8 space-y-6">
          {/* Prediction Summary */}
          {result && (
            <section className="bg-white border border-slate-200 rounded-lg p-6">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-5 border-b border-slate-200">
                <div className="flex items-start gap-3">
                  {result.flagged ? (
                    <ShieldAlert className="h-6 w-6 text-[#DC2626] shrink-0 mt-0.5" />
                  ) : (
                    <ShieldCheck className="h-6 w-6 text-[#0F766E] shrink-0 mt-0.5" />
                  )}
                  <div>
                    <div
                      className={`text-sm font-semibold ${
                        result.flagged ? 'text-[#B91C1C]' : 'text-[#0F766E]'
                      }`}
                    >
                      {result.decision}
                    </div>
                    <p className="text-xs text-slate-500 mt-0.5">
                      {result.modelName} · Validation-tuned threshold{' '}
                      <span className="font-mono tabular-nums">
                        {result.threshold.toFixed(3)}
                      </span>
                    </p>
                  </div>
                </div>

                <div className="sm:text-right">
                  <div className="text-xs text-slate-500">Fraud Score</div>
                  <div
                    className={`text-3xl font-bold font-mono tabular-nums ${
                      result.flagged ? 'text-[#DC2626]' : 'text-[#0F766E]'
                    }`}
                  >
                    {result.explanation.score.toFixed(4)}
                  </div>
                </div>
              </div>

              {/* Exact Shapley Chart */}
              <div className="pt-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Exact Shapley Feature Contributions
                  </h3>
                  <span className="text-xs text-slate-500 tabular-nums">
                    {result.explanation.subsetsEvaluated} subsets ·{' '}
                    {result.explanation.backgroundSize} background rows
                  </span>
                </div>

                <ShapleyDivergingChart
                  contributions={result.explanation.contributions}
                />
              </div>

              {/* Additivity Verification Line */}
              <div className="mt-5 pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="font-mono tabular-nums text-slate-700">
                  base ({result.explanation.baseValue.toFixed(3)}) + Σφ (
                  {result.explanation.contributions
                    .reduce((acc, c) => acc + c.phi, 0)
                    .toFixed(3)}
                  ) = {additivitySum.toFixed(3)} vs. output{' '}
                  {result.explanation.outputLogOdds.toFixed(3)}
                </div>
                <div className="text-[#0F766E] font-mono tabular-nums">
                  Additivity error: {result.explanation.additivityError.toExponential(1)}
                </div>
              </div>
            </section>
          )}

          {/* Sensitivity Check & Analyst Decision Row */}
          {result && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <section className="bg-white border border-slate-200 rounded-lg p-6">
                <h3 className="text-sm font-semibold text-slate-900">
                  What-If Sensitivity Check
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  Mirrors Chapter 7.2: tests whether the alert depends solely on device &amp; location flags ({result.counterfactual.description}).
                </p>

                <div className="mt-4 grid grid-cols-2 gap-4 py-3 border-y border-slate-100">
                  <div>
                    <div className="text-xs text-slate-500">Original Score</div>
                    <div className="mt-0.5 text-lg font-mono font-bold tabular-nums text-slate-900">
                      {result.counterfactual.originalScore.toFixed(4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Without Device/Foreign</div>
                    <div className="mt-0.5 text-lg font-mono font-bold tabular-nums text-slate-900">
                      {result.counterfactual.modifiedScore.toFixed(4)}
                    </div>
                  </div>
                </div>

                <p className="mt-3 text-xs text-slate-600 leading-relaxed">
                  Score shift:{' '}
                  <span className="font-mono tabular-nums font-medium">
                    {result.counterfactual.delta >= 0 ? '+' : ''}
                    {result.counterfactual.delta.toFixed(4)}
                  </span>
                  . Result remains{' '}
                  <span className="font-medium text-slate-900">
                    {result.counterfactual.stillAboveThreshold
                      ? 'above threshold (still flagged)'
                      : 'below threshold (clears alert)'}
                  </span>
                  .
                </p>
              </section>

              <section className="bg-white border border-slate-200 rounded-lg p-6">
                <h3 className="text-sm font-semibold text-slate-900">
                  Record Analyst Decision
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  Follows Figure 4.3 &amp; Chapter 8.2: human analyst verifies alert factors before action.
                </p>

                <form onSubmit={handleSaveDecision} className="mt-4 space-y-3">
                  <div>
                    <label
                      htmlFor="verdict-select"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      Review Verdict
                    </label>
                    <select
                      id="verdict-select"
                      value={verdict}
                      onChange={(e) =>
                        setVerdict(e.target.value as AnalystDecision['verdict'])
                      }
                      className="w-full px-3 py-2 text-sm bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
                    >
                      <option value="needs_customer_check">
                        Needs Customer Verification
                      </option>
                      <option value="confirmed_fraud">Confirmed Fraud</option>
                      <option value="false_alarm">False Alarm (Genuine)</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="verdict-note"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      Verification Note (optional)
                    </label>
                    <input
                      id="verdict-note"
                      type="text"
                      maxLength={200}
                      placeholder="e.g. Checked travel history with cardholder"
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                      className="w-full px-3 py-2 text-sm bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
                    />
                  </div>

                  <button
                    type="submit"
                    disabled={savingDecision}
                    className="w-full py-2 px-4 bg-slate-900 hover:bg-slate-800 disabled:opacity-60 text-white text-xs font-medium rounded-md transition-colors cursor-pointer"
                  >
                    {savingDecision ? 'Saving...' : 'Save Review Decision'}
                  </button>

                  {decisionSavedMsg && (
                    <div className="flex items-center gap-1.5 text-xs text-[#0F766E]">
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                      <span>{decisionSavedMsg}</span>
                    </div>
                  )}
                </form>
              </section>
            </div>
          )}

          {/* Reference comparison when viewing the Appendix case */}
          {txId === 'FIG-7.3' && (
            <section className="bg-slate-50 border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-800">
                  Report Appendix Reference — Fig. 7.3 (scikit-learn HistGradientBoosting)
                </h3>
                <span className="text-xs font-mono tabular-nums text-slate-600">
                  base = -5.014 · output = 2.818 · score = 0.944
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">
                In the PDF report, <span className="font-mono">dist_home_km = 113.22</span> contributed{' '}
                <span className="font-mono text-[#B91C1C]">+2.620</span>,{' '}
                <span className="font-mono">amt_to_avg = 3.20</span> contributed{' '}
                <span className="font-mono text-[#B91C1C]">+2.074</span>,{' '}
                <span className="font-mono">hour = 1</span> contributed{' '}
                <span className="font-mono text-[#B91C1C]">+1.067</span>, and setting{' '}
                <span className="font-mono">new_device = 0, foreign = 0</span> lowered the score only from{' '}
                <span className="font-mono">0.944</span> to <span className="font-mono">0.839</span>.
              </p>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
