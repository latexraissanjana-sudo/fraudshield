import { useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { api } from '../api';
import type { ModelId, ThresholdResponse } from '../types';
import { PrecisionRecallCurveChart } from './Charts';

interface ThresholdViewProps {
  activeModel: ModelId;
  onModelChange: (model: ModelId) => void;
}

const MODEL_OPTIONS: Array<{ id: ModelId; label: string }> = [
  { id: 'gradient_boosting', label: 'Gradient Boosting' },
  { id: 'logistic_regression', label: 'Logistic Regression' },
  { id: 'random_forest', label: 'Random Forest' },
];

export function ThresholdView({ activeModel, onModelChange }: ThresholdViewProps) {
  const [sliderValue, setSliderValue] = useState<number>(0.135);
  const [data, setData] = useState<ThresholdResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Initial load for selected model (uses model's optimal threshold)
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .getThresholdAnalysis(activeModel)
      .then((res) => {
        if (!active) return;
        setData(res);
        setSliderValue(res.optimalThreshold);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load threshold data.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeModel]);

  async function applyThreshold(nextT: number) {
    setSliderValue(nextT);
    try {
      const res = await api.getThresholdAnalysis(activeModel, nextT);
      setData(res);
    } catch {
      // Keep last valid state on transient failure
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Decision Threshold &amp; Precision–Recall
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Drag the threshold slider to observe the live trade-off between fraud caught (recall) and analyst alert volume (precision) on 12,000 test records.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg self-start shrink-0 overflow-x-auto max-w-full">
          {MODEL_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => onModelChange(opt.id)}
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

      {loading && !data && (
        <div className="bg-white border border-slate-200 rounded-lg p-12 flex items-center justify-center gap-2 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin" />
          Computing live confusion matrix in Python...
        </div>
      )}

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {data && (
        <>
          {/* Slider Control Card */}
          <section className="bg-white border border-slate-200 rounded-lg p-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Active Decision Threshold
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Validation-optimal F1 threshold for {data.modelName}:{' '}
                  <span className="font-mono tabular-nums font-medium text-slate-800">
                    {data.optimalThreshold.toFixed(3)}
                  </span>
                </p>
              </div>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => void applyThreshold(data.optimalThreshold)}
                  className="px-3 py-1.5 text-xs font-medium border border-slate-200 rounded-md text-slate-700 hover:border-[#1D4ED8] hover:text-[#1D4ED8] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Reset to Optimal
                </button>
                <div className="text-2xl font-mono font-bold tabular-nums text-[#1D4ED8]">
                  {sliderValue.toFixed(3)}
                </div>
              </div>
            </div>

            <input
              type="range"
              min={0.02}
              max={0.96}
              step={0.005}
              value={sliderValue}
              onChange={(e) => void applyThreshold(Number(e.target.value))}
              className="xai-slider"
              aria-label="Decision threshold slider"
            />
            <div className="mt-1.5 flex justify-between text-[11px] font-mono text-slate-500 tabular-nums">
              <span>0.020 (More alerts, higher recall)</span>
              <span>0.500 (Default)</span>
              <span>0.960 (Fewer alerts, higher precision)</span>
            </div>

            {/* Live metrics band */}
            <div className="mt-6 pt-5 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-5 gap-4">
              <div>
                <div className="text-xs text-slate-500">Alerts Raised</div>
                <div className="mt-0.5 text-xl font-mono font-bold tabular-nums text-slate-900">
                  {data.current.alerts.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Frauds Caught</div>
                <div className="mt-0.5 text-xl font-mono font-bold tabular-nums text-[#0F766E]">
                  {data.current.fraudsCaught} / {data.current.totalFrauds}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Precision</div>
                <div className="mt-0.5 text-xl font-mono font-bold tabular-nums text-slate-900">
                  {data.current.precision.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Recall</div>
                <div className="mt-0.5 text-xl font-mono font-bold tabular-nums text-slate-900">
                  {data.current.recall.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">F1-Score</div>
                <div className="mt-0.5 text-xl font-mono font-bold tabular-nums text-[#1D4ED8]">
                  {data.current.f1.toFixed(3)}
                </div>
              </div>
            </div>
          </section>

          {/* Confusion Matrix + PR Curve */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Confusion Matrix (Live Python)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  At threshold {data.current.threshold.toFixed(3)} across 12,000 test transactions.
                </p>

                <div className="mt-6">
                  <div className="grid grid-cols-[90px_1fr_1fr] gap-2 text-xs text-center text-slate-500 mb-2">
                    <div />
                    <div className="font-medium text-slate-700">Predicted Genuine</div>
                    <div className="font-medium text-slate-700">Predicted Fraud</div>
                  </div>

                  <div className="grid grid-cols-[90px_1fr_1fr] gap-2 items-stretch mb-2">
                    <div className="flex items-center justify-end pr-2 text-xs font-medium text-slate-700">
                      Actual Genuine
                    </div>
                    <div className="p-4 rounded-md bg-slate-900 text-white text-center">
                      <div className="text-2xl font-mono font-bold tabular-nums">
                        {data.current.tn.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-slate-300 mt-0.5">
                        True Negative (TN)
                      </div>
                    </div>
                    <div className="p-4 rounded-md bg-amber-50 border border-amber-200 text-amber-900 text-center">
                      <div className="text-2xl font-mono font-bold tabular-nums">
                        {data.current.fp.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-amber-800 mt-0.5">
                        False Alarm (FP)
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-[90px_1fr_1fr] gap-2 items-stretch">
                    <div className="flex items-center justify-end pr-2 text-xs font-medium text-slate-700">
                      Actual Fraud
                    </div>
                    <div className="p-4 rounded-md bg-red-50 border border-red-200 text-red-900 text-center">
                      <div className="text-2xl font-mono font-bold tabular-nums">
                        {data.current.fn.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-red-800 mt-0.5">
                        Missed Fraud (FN)
                      </div>
                    </div>
                    <div className="p-4 rounded-md bg-teal-50 border border-teal-200 text-teal-900 text-center">
                      <div className="text-2xl font-mono font-bold tabular-nums">
                        {data.current.tp.toLocaleString()}
                      </div>
                      <div className="text-[11px] text-teal-800 mt-0.5">
                        Caught Fraud (TP)
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="mt-5 pt-4 border-t border-slate-100 text-xs text-slate-600 leading-relaxed">
                Accuracy is{' '}
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {(data.current.accuracy * 100).toFixed(2)}%
                </span>
                , whereas simply predicting every transaction as genuine yields{' '}
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {((1 - data.randomBaselinePrecision) * 100).toFixed(2)}%
                </span>{' '}
                — illustrating Chapter 7.2&apos;s warning that raw accuracy misleads on rare events.
              </div>
            </section>

            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Precision–Recall Curve (Fig. 7.5)
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Dashed line marks random guessing equal to the test fraud rate.
                  </p>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-700">
                  PR-AUC {data.prAuc.toFixed(3)} · ROC-AUC {data.rocAuc.toFixed(3)}
                </div>
              </div>

              <PrecisionRecallCurveChart
                curve={data.prCurve}
                baselinePrecision={data.randomBaselinePrecision}
                activeRecall={data.current.recall}
                activePrecision={data.current.precision}
                activeThreshold={data.current.threshold}
              />
            </section>
          </div>

          {/* Threshold Sweep Tables */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200">
                <h2 className="text-sm font-semibold text-slate-900">
                  Live Threshold Trade-Off ({data.modelName})
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Click any row to apply that threshold to the slider above.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <th className="py-2.5 px-4 text-left">Threshold</th>
                      <th className="py-2.5 px-3 text-right">Alerts</th>
                      <th className="py-2.5 px-3 text-right">Caught</th>
                      <th className="py-2.5 px-3 text-right">Precision</th>
                      <th className="py-2.5 px-4 text-right">Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.sweep.map((row) => (
                      <tr
                        key={row.threshold}
                        onClick={() => void applyThreshold(row.threshold)}
                        className="hover:bg-blue-50/50 cursor-pointer transition-colors"
                      >
                        <td className="py-2.5 px-4 font-mono tabular-nums font-medium text-slate-900">
                          {row.threshold.toFixed(3)}
                          {Math.abs(row.threshold - data.optimalThreshold) < 0.001 && (
                            <span className="ml-1.5 font-sans font-normal text-[#1D4ED8]">
                              (optimal)
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.alerts}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.fraudsCaught}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.precision.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.recall.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200">
                <h2 className="text-sm font-semibold text-slate-900">
                  Report Table 7.2 — Reference (Gradient Boosting)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Published test trade-off from the PDF report (181 actual frauds).
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <th className="py-2.5 px-4 text-left">Threshold</th>
                      <th className="py-2.5 px-3 text-right">Alerts</th>
                      <th className="py-2.5 px-3 text-right">Caught</th>
                      <th className="py-2.5 px-3 text-right">Precision</th>
                      <th className="py-2.5 px-4 text-right">Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.reportThresholdTable.map((row) => (
                      <tr key={row.threshold}>
                        <td className="py-2.5 px-4 font-mono tabular-nums font-medium text-slate-900">
                          {row.threshold.toFixed(3)}
                          {row.threshold === 0.135 && (
                            <span className="ml-1.5 font-sans font-normal text-slate-500">
                              (report)
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.alerts}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.fraudsCaught}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {row.precision.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.recall.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
