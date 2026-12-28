import type {
  GlobalImportanceItem,
  ModelMetric,
  PrPoint,
  ShapContribution,
} from '../types';

const METRIC_SERIES = [
  { key: 'precision', label: 'Precision', color: '#1D4ED8' },
  { key: 'recall', label: 'Recall', color: '#D97706' },
  { key: 'f1', label: 'F1-Score', color: '#0F766E' },
  { key: 'prAuc', label: 'PR-AUC', color: '#DC2626' },
] as const;

export function ModelComparisonChart({ models }: { models: ModelMetric[] }) {
  const maxVal = Math.max(
    0.45,
    ...models.flatMap((m) => [m.precision, m.recall, m.f1, m.prAuc])
  );
  const yCeiling = Math.ceil(maxVal * 10) / 10;
  const ticks = [0, yCeiling * 0.25, yCeiling * 0.5, yCeiling * 0.75, yCeiling];

  const width = 620;
  const height = 250;
  const pad = { top: 20, right: 16, bottom: 38, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const groupW = plotW / models.length;
  const barW = Math.min(28, (groupW - 36) / METRIC_SERIES.length);

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-600">
        {METRIC_SERIES.map((s) => (
          <div key={s.key} className="flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-[2px]"
              style={{ backgroundColor: s.color }}
              aria-hidden="true"
            />
            <span>{s.label}</span>
          </div>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        role="img"
        aria-label="Grouped bar chart comparing Precision, Recall, F1-Score, and PR-AUC across models"
      >
        {ticks.map((t) => {
          const y = pad.top + plotH - (t / yCeiling) * plotH;
          return (
            <g key={t}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke={t === 0 ? '#CBD5E1' : '#E2E8F0'}
                strokeWidth={t === 0 ? 1.2 : 1}
              />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {t.toFixed(2)}
              </text>
            </g>
          );
        })}

        {models.map((m, mi) => {
          const groupStart = pad.left + mi * groupW;
          const totalBarsW = barW * METRIC_SERIES.length + 6 * (METRIC_SERIES.length - 1);
          const innerStart = groupStart + (groupW - totalBarsW) / 2;

          return (
            <g key={m.id}>
              {METRIC_SERIES.map((s, si) => {
                const val = m[s.key];
                const barH = Math.max(1, (val / yCeiling) * plotH);
                const x = innerStart + si * (barW + 6);
                const y = pad.top + plotH - barH;
                return (
                  <g key={s.key}>
                    <title>
                      {m.name} — {s.label}: {val.toFixed(3)}
                    </title>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={barH}
                      rx={2}
                      fill={s.color}
                      className="transition-opacity duration-150 hover:opacity-80"
                    />
                    <text
                      x={x + barW / 2}
                      y={y - 5}
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono tabular-nums"
                    >
                      {val.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              <text
                x={groupStart + groupW / 2}
                y={height - 14}
                textAnchor="middle"
                className="fill-slate-800 text-[11px] font-medium"
              >
                {m.name}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function GlobalImportanceChart({ items }: { items: GlobalImportanceItem[] }) {
  const maxVal = Math.max(0.05, ...items.map((i) => i.meanAbsPhi));
  return (
    <div className="space-y-2.5">
      {items.map((item) => {
        const pct = Math.max(2, (item.meanAbsPhi / maxVal) * 100);
        return (
          <div key={item.feature} className="grid grid-cols-[136px_1fr_64px] items-center gap-3">
            <div className="text-xs font-mono text-slate-700 truncate" title={item.feature}>
              {item.feature}
            </div>
            <div className="h-5 w-full bg-slate-100 rounded-[3px] overflow-hidden">
              <div
                className="h-full bg-[#1D4ED8] rounded-[3px] transition-transform duration-200 origin-left"
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="text-right text-xs font-mono text-slate-700 tabular-nums">
              {item.meanAbsPhi.toFixed(3)}
            </div>
          </div>
        );
      })}
      <p className="pt-1 text-xs text-slate-500">
        Mean |Shapley value| in log-odds across sampled test transactions.
      </p>
    </div>
  );
}

export function ShapleyDivergingChart({
  contributions,
}: {
  contributions: ShapContribution[];
}) {
  const maxAbs = Math.max(0.25, ...contributions.map((c) => Math.abs(c.phi)));

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-[164px_1fr_76px] items-center gap-3 pb-1 text-[11px] text-slate-500 border-b border-slate-100">
        <span>Feature = Value</span>
        <div className="flex items-center justify-between">
          <span className="text-[#0F766E]">← Lowers risk</span>
          <span className="text-[#DC2626]">Raises risk →</span>
        </div>
        <span className="text-right">φ (log-odds)</span>
      </div>

      {contributions.map((c) => {
        const isPos = c.phi >= 0;
        const pct = Math.min(100, (Math.abs(c.phi) / maxAbs) * 100);
        const formattedVal =
          c.feature === 'amount'
            ? Number(c.value).toLocaleString('en-IN', { maximumFractionDigits: 1 })
            : c.feature === 'new_device' || c.feature === 'foreign' || c.feature === 'hour' || c.feature === 'txn_last_24h' || c.feature === 'account_age_days'
              ? String(Math.round(c.value))
              : Number(c.value).toFixed(2);

        return (
          <div
            key={c.feature}
            className="grid grid-cols-[164px_1fr_76px] items-center gap-3 py-1"
          >
            <div className="min-w-0">
              <div className="text-xs font-mono text-slate-800 truncate">
                {c.feature} = {formattedVal}
              </div>
              <div className="text-[11px] text-slate-500 truncate">{c.label}</div>
            </div>

            <div className="relative h-6 flex items-center">
              {/* Zero axis divider */}
              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300" aria-hidden="true" />
              <div className="w-1/2 flex justify-end pr-0.5">
                {!isPos && (
                  <div
                    className="h-4 bg-[#0F766E] rounded-l-[2px] transition-all duration-200"
                    style={{ width: `${Math.max(2, pct)}%` }}
                    title={`${c.feature} lowers risk by ${Math.abs(c.phi).toFixed(4)} log-odds`}
                  />
                )}
              </div>
              <div className="w-1/2 flex justify-start pl-0.5">
                {isPos && (
                  <div
                    className="h-4 bg-[#DC2626] rounded-r-[2px] transition-all duration-200"
                    style={{ width: `${Math.max(2, pct)}%` }}
                    title={`${c.feature} raises risk by +${c.phi.toFixed(4)} log-odds`}
                  />
                )}
              </div>
            </div>

            <div
              className={`text-right text-xs font-mono font-medium tabular-nums ${
                isPos ? 'text-[#B91C1C]' : 'text-[#0F766E]'
              }`}
            >
              {isPos ? '+' : ''}
              {c.phi.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function PrecisionRecallCurveChart({
  curve,
  baselinePrecision,
  activeRecall,
  activePrecision,
  activeThreshold,
}: {
  curve: PrPoint[];
  baselinePrecision: number;
  activeRecall: number;
  activePrecision: number;
  activeThreshold: number;
}) {
  const width = 560;
  const height = 270;
  const pad = { top: 20, right: 20, bottom: 42, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const toX = (r: number) => pad.left + Math.max(0, Math.min(1, r)) * plotW;
  const toY = (p: number) => pad.top + (1 - Math.max(0, Math.min(1, p))) * plotH;

  const pathD =
    curve.length > 0
      ? curve
          .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.recall).toFixed(1)} ${toY(pt.precision).toFixed(1)}`)
          .join(' ')
      : '';

  const areaD =
    curve.length > 0
      ? `${pathD} L ${toX(curve[curve.length - 1].recall).toFixed(1)} ${toY(0).toFixed(1)} L ${toX(curve[0].recall).toFixed(1)} ${toY(0).toFixed(1)} Z`
      : '';

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const baseY = toY(baselinePrecision);
  const cx = toX(activeRecall);
  const cy = toY(activePrecision);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto"
      role="img"
      aria-label="Precision-Recall curve with random guessing baseline and active threshold marker"
    >
      {ticks.map((t) => (
        <g key={`y-${t}`}>
          <line
            x1={pad.left}
            x2={width - pad.right}
            y1={toY(t)}
            y2={toY(t)}
            stroke="#E2E8F0"
            strokeWidth={1}
          />
          <text
            x={pad.left - 8}
            y={toY(t) + 4}
            textAnchor="end"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            {t.toFixed(1)}
          </text>
          <text
            x={toX(t)}
            y={height - 20}
            textAnchor="middle"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            {t.toFixed(1)}
          </text>
        </g>
      ))}

      {/* Axes */}
      <line x1={pad.left} x2={pad.left} y1={pad.top} y2={pad.top + plotH} stroke="#94A3B8" strokeWidth={1.2} />
      <line x1={pad.left} x2={width - pad.right} y1={pad.top + plotH} y2={pad.top + plotH} stroke="#94A3B8" strokeWidth={1.2} />

      {/* Area fill */}
      {areaD && <path d={areaD} fill="#1D4ED8" fillOpacity={0.07} />}

      {/* Random guessing baseline */}
      <line
        x1={pad.left}
        x2={width - pad.right}
        y1={baseY}
        y2={baseY}
        stroke="#64748B"
        strokeDasharray="4 4"
        strokeWidth={1.2}
      />
      <text
        x={width - pad.right - 4}
        y={baseY - 6}
        textAnchor="end"
        className="fill-slate-500 text-[10px]"
      >
        Random guessing ({(baselinePrecision * 100).toFixed(2)}%)
      </text>

      {/* Curve */}
      {pathD && (
        <path
          d={pathD}
          fill="none"
          stroke="#1D4ED8"
          strokeWidth={2.2}
          strokeLinejoin="round"
        />
      )}

      {/* Active threshold crosshairs */}
      <line x1={cx} x2={cx} y1={pad.top} y2={pad.top + plotH} stroke="#DC2626" strokeOpacity={0.35} strokeDasharray="3 3" />
      <line x1={pad.left} x2={width - pad.right} y1={cy} y2={cy} stroke="#DC2626" strokeOpacity={0.35} strokeDasharray="3 3" />
      <circle cx={cx} cy={cy} r={5.5} fill="#DC2626" stroke="#FFFFFF" strokeWidth={2} />
      <text
        x={Math.min(cx + 10, width - pad.right - 95)}
        y={Math.max(cy - 10, pad.top + 12)}
        className="fill-[#B91C1C] text-[10px] font-mono font-medium tabular-nums"
      >
        t={activeThreshold.toFixed(3)} ({activePrecision.toFixed(2)}, {activeRecall.toFixed(2)})
      </text>

      {/* Axis labels */}
      <text
        x={pad.left + plotW / 2}
        y={height - 4}
        textAnchor="middle"
        className="fill-slate-700 text-[11px] font-medium"
      >
        Recall
      </text>
      <text
        x={14}
        y={pad.top + plotH / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        className="fill-slate-700 text-[11px] font-medium"
      >
        Precision
      </text>
    </svg>
  );
}
