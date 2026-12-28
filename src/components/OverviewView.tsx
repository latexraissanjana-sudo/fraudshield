import { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import type { NavSection, OverviewResponse } from '../types';
import { GlobalImportanceChart, ModelComparisonChart } from './Charts';

interface OverviewViewProps {
  data: OverviewResponse;
  onNavigate: (section: NavSection) => void;
}

export function OverviewView({ data, onNavigate }: OverviewViewProps) {
  const [sourceMode, setSourceMode] = useState<'live' | 'report'>('live');

  const isLive = sourceMode === 'live';
  const models = isLive ? data.liveModels : data.reportBenchmarks.models;
  const importance = isLive
    ? data.globalImportance
    : data.reportBenchmarks.globalImportance;
  const gbModel =
    models.find((m) => m.id === 'gradient_boosting') ?? models[models.length - 1];

  const totalTx = isLive ? data.dataset.total : data.reportBenchmarks.dataset.total;
  const totalFrauds = isLive
    ? data.dataset.frauds
    : data.reportBenchmarks.dataset.frauds;
  const fraudPct = (totalFrauds / totalTx) * 100;
  const testCount = isLive ? data.dataset.test : data.reportBenchmarks.dataset.test;
  const testFrauds = isLive
    ? data.dataset.testFrauds
    : data.reportBenchmarks.dataset.testFrauds;
  const trainCount = isLive ? data.dataset.train : data.reportBenchmarks.dataset.train;
  const valCount = isLive
    ? data.dataset.validation
    : data.reportBenchmarks.dataset.validation;

  return (
    <div className="space-y-6">
      {/* Intro & Source Mode Switch */}
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs text-slate-500">
            Rajeev Institute of Technology, Hassan · Dept. of ISE · VTU 2026–27
          </p>
          <h1 className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Explainable AI for Fraud Detection
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Interactive research workbench backed by a live Python engine. Compare three classifiers trained on imbalanced card transactions, inspect exact 256-subset Shapley attributions, and review analyst decisions.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg self-start shrink-0">
          <button
            type="button"
            onClick={() => setSourceMode('live')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              isLive
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Live Python Run
          </button>
          <button
            type="button"
            onClick={() => setSourceMode('report')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              !isLive
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Report Table 7.1
          </button>
        </div>
      </div>

      {/* KPI Summary Strip (single-elevation horizontal band) */}
      <div className="bg-white border border-slate-200 rounded-lg grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-5">
          <div className="text-xs text-slate-500">Synthetic Dataset</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
            {totalTx.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {totalFrauds} frauds ({fraudPct.toFixed(2)}%)
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500">Stratified Split</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
            {testCount.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            test ({testFrauds} frauds) · {trainCount.toLocaleString()} train · {valCount.toLocaleString()} val
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500">Gradient Boosting PR-AUC</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#1D4ED8]">
            {gbModel.prAuc.toFixed(3)}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            ROC-AUC {gbModel.rocAuc.toFixed(3)} · F1 {gbModel.f1.toFixed(3)}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500">Exact Shapley Coalitions</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
            256
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            2⁸ subsets across 8 attributes
          </div>
        </div>
      </div>

      {/* Main Charts Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Model Performance Comparison
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {isLive
                  ? 'Computed live by Python 3.11 models on 12,000 test transactions.'
                  : 'Reference scikit-learn results from Chapter 7, Table 7.1 of the project report.'}
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('threshold')}
              className="text-xs font-medium text-[#1D4ED8] hover:underline flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
            >
              Tune threshold
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <ModelComparisonChart models={models} />
        </section>

        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Global Feature Importance
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {isLive
                ? 'Live mean |Shapley value| across sampled test records.'
                : 'Reported mean |Shapley value| across 200 test records (Fig. 7.2).'}
            </p>
          </div>
          <GlobalImportanceChart items={importance} />
        </section>
      </div>

      {/* Table 7.1 Metrics Grid */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              {isLive ? 'Live Python Evaluation Metrics (Test Set)' : 'Table 7.1 — Report Model Performance (scikit-learn)'}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Each classifier picks its decision threshold on the validation set to maximise F1-score.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('scorer')}
            className="text-xs font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-auto"
          >
            Inspect single transaction →
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
                <th className="py-3 px-6 text-left">Model</th>
                <th className="py-3 px-4 text-right">Threshold</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-4 text-right">F1-Score</th>
                <th className="py-3 px-4 text-right">ROC-AUC</th>
                <th className="py-3 px-6 text-right">PR-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-50/70 transition-colors">
                  <td className="py-3.5 px-6 font-medium text-slate-900">
                    {m.name}
                    {m.selected && (
                      <span className="ml-2 text-xs font-normal text-[#1D4ED8]">
                        (Selected by val PR-AUC)
                      </span>
                    )}
                  </td>
                  <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {typeof m.threshold === 'number' ? m.threshold.toFixed(3) : '—'}
                  </td>
                  <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {m.precision.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {m.recall.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {m.f1.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {m.rocAuc.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-6 text-right font-mono tabular-nums font-semibold text-[#1D4ED8]">
                    {m.prAuc.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="px-6 py-3.5 bg-slate-50 border-t border-slate-200 text-xs text-slate-600 leading-relaxed">
          Note on class weighting &amp; calibration: In the live Python run, Logistic Regression and Random Forest use balanced class weights (matching Chapter 5.6), which pushes raw output scores higher and explains why their F1-optimal thresholds sit near 0.93–0.95. This demonstrates directly why uncalibrated weighted probabilities should not be read as literal fraud odds.
        </div>
      </section>

      {/* Quiet Editorial Summary Strip */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6">
          <h3 className="text-sm font-semibold text-slate-900">
            Scope &amp; Honest Interpretation
          </h3>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            Predicting every transaction as genuine already yields{' '}
            <span className="font-mono tabular-nums font-medium text-slate-900">
              {(data.dataset.baselineAllGenuineAccuracy * 100).toFixed(1)}%
            </span>{' '}
            accuracy on this imbalanced dataset. Precision, Recall, F1-score, and PR-AUC are used instead so rare-event detection quality stays visible. Because the dataset is synthetic, results do not measure real bank performance.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Pipeline Verification &amp; Test Suite
            </h3>
            <p className="mt-2 text-sm text-slate-600 leading-relaxed">
              Run all five unit, integration, and Shapley property checks from Table 6.1 live against the Python backend, including additivity, repeatability, and 5-feature input rejection.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('tests')}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-[#1D4ED8] hover:underline self-start cursor-pointer"
          >
            Open Tests &amp; Validation
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
