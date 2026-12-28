export type ModelId = 'logistic_regression' | 'random_forest' | 'gradient_boosting';

export type NavSection =
  | 'overview'
  | 'scorer'
  | 'threshold'
  | 'queue'
  | 'tests';

export interface FeatureMeta {
  key: keyof TransactionFeatures;
  label: string;
  shortLabel: string;
  type: 'Float' | 'Integer' | 'Binary';
  unit: string;
  min: number;
  max: number;
  step: number;
  description: string;
}

export interface TransactionFeatures {
  amount: number;
  hour: number;
  dist_home_km: number;
  txn_last_24h: number;
  amt_to_avg: number;
  new_device: number;
  foreign: number;
  account_age_days: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelMetric {
  id: ModelId;
  name: string;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  prAuc: number;
  valPrAuc?: number;
  threshold?: number;
  accuracy?: number;
  alerts?: number;
  selected: boolean;
  confusionMatrix?: ConfusionMatrix;
  baselineAllGenuineAccuracy?: number;
}

export interface GlobalImportanceItem {
  feature: string;
  label?: string;
  meanAbsPhi: number;
}

export interface PrPoint {
  recall: number;
  precision: number;
  threshold: number;
}

export interface ReportBenchmarks {
  dataset: {
    total: number;
    frauds: number;
    fraudRate: number;
    train: number;
    validation: number;
    test: number;
    testFrauds: number;
    backgroundSize: number;
    subsets: number;
  };
  models: ModelMetric[];
  thresholdTable: Array<{
    threshold: number;
    alerts: number;
    fraudsCaught: number;
    precision: number;
    recall: number;
  }>;
  globalImportance: GlobalImportanceItem[];
  flaggedCaseFig73: {
    features: TransactionFeatures;
    base: number;
    output: number;
    score: number;
    threshold: number;
    counterfactualNoNewDeviceNoForeignScore: number;
    shap: Record<string, number>;
  };
  lowRiskCaseFig76: {
    features: TransactionFeatures;
    score: number;
    shap: Record<string, number>;
  };
  testCases: Array<{
    no: number;
    description: string;
    expected: string;
    reportActual: string;
  }>;
  team: {
    title: string;
    institution: string;
    department: string;
    university: string;
    academicYear: string;
    guide: string;
    hod: string;
    principal: string;
    students: Array<{ name: string; usn: string }>;
  };
}

export interface OverviewResponse {
  dataset: {
    total: number;
    frauds: number;
    fraudRate: number;
    train: number;
    validation: number;
    test: number;
    testFrauds: number;
    testGenuine: number;
    baselineAllGenuineAccuracy: number;
    featuresCount: number;
    subsetsCount: number;
  };
  selectedModel: ModelId;
  features: FeatureMeta[];
  liveModels: ModelMetric[];
  globalImportance: GlobalImportanceItem[];
  prCurves: Record<ModelId, PrPoint[]>;
  reportBenchmarks: ReportBenchmarks;
  decisionsCount: number;
}

export interface ShapContribution {
  feature: string;
  label: string;
  value: number;
  phi: number;
  absPhi: number;
  direction: 'raises risk' | 'lowers risk';
  unit: string;
}

export interface ScoreResponse {
  modelId: ModelId;
  modelName: string;
  threshold: number;
  flagged: boolean;
  decision: string;
  features: TransactionFeatures;
  explanation: {
    modelId: ModelId;
    baseValue: number;
    outputLogOdds: number;
    score: number;
    additivityError: number;
    subsetsEvaluated: number;
    backgroundSize: number;
    contributions: ShapContribution[];
  };
  counterfactual: {
    description: string;
    originalScore: number;
    modifiedScore: number;
    delta: number;
    stillAboveThreshold: boolean;
  };
}

export interface ThresholdMetrics {
  threshold: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  alerts: number;
  fraudsCaught: number;
  totalFrauds: number;
  totalGenuine: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
}

export interface ThresholdResponse {
  modelId: ModelId;
  modelName: string;
  optimalThreshold: number;
  current: ThresholdMetrics;
  sweep: ThresholdMetrics[];
  prCurve: PrPoint[];
  prAuc: number;
  rocAuc: number;
  randomBaselinePrecision: number;
  reportThresholdTable: ReportBenchmarks['thresholdTable'];
}

export interface AnalystDecision {
  id: string;
  txId: string;
  verdict: 'confirmed_fraud' | 'false_alarm' | 'needs_customer_check';
  note: string;
  score: number;
  modelId: ModelId;
  createdAt: string;
}

export interface QueueItem {
  txId: string;
  testIndex: number;
  score: number;
  flagged: boolean;
  actualFraud: boolean;
  features: TransactionFeatures;
  review: AnalystDecision | null;
}

export interface TransactionsResponse {
  modelId: ModelId;
  modelName: string;
  threshold: number;
  total: number;
  items: QueueItem[];
}

export interface SampleCasePreset {
  id: string;
  label: string;
  subtitle: string;
  features: TransactionFeatures;
}

export interface TestSuiteResult {
  no: number;
  description: string;
  expected: string;
  actual: string;
  detail?: string;
  reportActual: string;
  status: 'Pass' | 'Fail';
}

export interface TestSuiteResponse {
  modelId: ModelId;
  passed: number;
  total: number;
  executedAt: string;
  results: TestSuiteResult[];
}

export interface RuntimeInfoResponse {
  webGateway: {
    runtime: string;
    framework: string;
    port: number;
  };
  mlBackend: {
    ready: boolean;
    port: number;
    error: string | null;
    health: {
      ok: boolean;
      runtime: string;
      bootMs: number;
      selectedModel: ModelId;
      datasetRows: number;
    } | null;
  };
  reportPdfUrl: string;
}
