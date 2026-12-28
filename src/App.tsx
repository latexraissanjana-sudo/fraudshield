/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from 'react';
import {
  Activity,
  CheckSquare,
  ListFilter,
  Loader2,
  Menu,
  Scale,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { api } from './api';
import { OverviewView } from './components/OverviewView';
import { QueueView } from './components/QueueView';
import { ScorerView } from './components/ScorerView';
import { TestsView } from './components/TestsView';
import { ThresholdView } from './components/ThresholdView';
import type {
  ModelId,
  NavSection,
  OverviewResponse,
  TransactionFeatures,
} from './types';

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  icon: typeof Activity;
}> = [
  { id: 'overview', label: 'Overview', icon: Activity },
  { id: 'scorer', label: 'Transaction Scorer', icon: Scale },
  { id: 'threshold', label: 'Threshold & Metrics', icon: SlidersHorizontal },
  { id: 'queue', label: 'Analyst Queue', icon: ListFilter },
  { id: 'tests', label: 'Tests & Validation', icon: CheckSquare },
];

const MODEL_SHORT: Record<ModelId, string> = {
  gradient_boosting: 'Gradient Boosting',
  logistic_regression: 'Logistic Regression',
  random_forest: 'Random Forest',
};

export default function App() {
  const [section, setSection] = useState<NavSection>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  const [activeModel, setActiveModel] = useState<ModelId>('gradient_boosting');
  const [inspectFeatures, setInspectFeatures] =
    useState<TransactionFeatures | null>(null);
  const [inspectTxId, setInspectTxId] = useState<string>('FIG-7.3');
  const [decisionsVersion, setDecisionsVersion] = useState(0);

  async function loadOverview() {
    setBootError(null);
    try {
      const res = await api.getOverview();
      setOverview(res);
    } catch (err) {
      setBootError(
        err instanceof Error
          ? err.message
          : 'Could not reach the Python ML backend.'
      );
    }
  }

  useEffect(() => {
    void loadOverview();
  }, []);

  function navigateTo(next: NavSection) {
    setSection(next);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function handleInspectFromQueue(txId: string, features: TransactionFeatures) {
    setInspectTxId(txId);
    setInspectFeatures(features);
    navigateTo('scorer');
  }

  const activeNav = NAV_ITEMS.find((n) => n.id === section) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-[#F7F8FA] text-[#0F172A] flex">
      {/* Mobile Sidebar Overlay */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/35 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-60 bg-white border-r border-slate-200 flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-14 px-5 flex items-center justify-between border-b border-slate-200 shrink-0">
          <button
            type="button"
            onClick={() => navigateTo('overview')}
            className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            XAI Fraud Lab
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="p-1 text-slate-500 hover:text-slate-900 lg:hidden cursor-pointer"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigateTo(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? 'bg-blue-50 text-[#1D4ED8] font-medium'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1 shrink-0">
          <div className="font-medium text-slate-700">Python 3.11 Backend</div>
          <div>Exact 2⁸ Shapley · 8 attributes</div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Breadcrumb Bar (3-zone contract) */}
        <header className="sticky top-0 z-30 h-14 bg-white/95 backdrop-blur-sm border-b border-slate-200 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="p-1.5 -ml-1.5 text-slate-600 hover:text-slate-900 lg:hidden cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="text-sm text-slate-500 truncate whitespace-nowrap">
              <span>XAI Fraud Lab</span>
              <span className="mx-2 text-slate-300" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-slate-900">{activeNav.label}</span>
            </div>
          </div>

          <div className="hidden sm:block text-xs text-slate-500 whitespace-nowrap shrink-0">
            Active model: <span className="font-medium text-slate-800">{MODEL_SHORT[activeModel]}</span>
          </div>

          <button
            type="button"
            onClick={() =>
              navigateTo(section === 'scorer' ? 'queue' : 'scorer')
            }
            className="px-3.5 py-1.5 text-xs font-medium bg-[#1D4ED8] hover:bg-[#1E40AF] text-white rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {section === 'scorer' ? 'Analyst Queue' : 'Score Transaction'}
          </button>
        </header>

        {/* Scrollable Workspace Viewport */}
        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-[1280px] w-full mx-auto">
          {!overview && !bootError && (
            <div className="bg-white border border-slate-200 rounded-lg p-12 flex flex-col items-center justify-center text-center gap-3">
              <Loader2 className="h-6 w-6 animate-spin text-[#1D4ED8]" />
              <div className="text-sm font-medium text-slate-900">
                Initializing Python ML &amp; Shapley Backend
              </div>
              <p className="text-xs text-slate-500 max-w-md">
                Generating 40,000 synthetic card transactions, running the stratified split, and training Logistic Regression, Random Forest, and Gradient Boosting models...
              </p>
            </div>
          )}

          {bootError && (
            <div className="bg-white border border-red-200 rounded-lg p-8 max-w-xl mx-auto text-center space-y-3">
              <div className="text-sm font-semibold text-[#B91C1C]">
                Could not connect to the Python backend
              </div>
              <p className="text-xs text-slate-600">{bootError}</p>
              <button
                type="button"
                onClick={() => void loadOverview()}
                className="px-4 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 cursor-pointer"
              >
                Retry Connection
              </button>
            </div>
          )}

          {overview && section === 'overview' && (
            <OverviewView data={overview} onNavigate={navigateTo} />
          )}

          {overview && section === 'scorer' && (
            <ScorerView
              featuresMeta={overview.features}
              reportBenchmarks={overview.reportBenchmarks}
              activeModel={activeModel}
              onModelChange={setActiveModel}
              initialFeatures={inspectFeatures}
              initialTxId={inspectTxId}
              onDecisionSaved={() => setDecisionsVersion((v) => v + 1)}
            />
          )}

          {overview && section === 'threshold' && (
            <ThresholdView
              activeModel={activeModel}
              onModelChange={setActiveModel}
            />
          )}

          {overview && section === 'queue' && (
            <QueueView
              activeModel={activeModel}
              onModelChange={setActiveModel}
              onInspectTransaction={handleInspectFromQueue}
              decisionsVersion={decisionsVersion}
            />
          )}

          {overview && section === 'tests' && <TestsView overview={overview} />}
        </main>
      </div>
    </div>
  );
}
