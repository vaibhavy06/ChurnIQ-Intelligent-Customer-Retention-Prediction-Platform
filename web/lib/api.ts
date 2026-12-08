const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface Prediction {
  customer_id: string;
  churn_probability: number;
  churn_predicted: boolean;
  risk_level: string;
  model_version: string;
  decision_threshold: number;
  top_risk_factors: string[];
  estimated_customer_value?: number | null;
  potential_financial_exposure?: number | null;
}

export interface Overview {
  total_customers: number;
  predicted_high_risk: number;
  predicted_medium_risk: number;
  predicted_low_risk: number;
  observed_churn_rate: number | null;
  risk_distribution: { labels: string[]; counts: number[] };
  estimated_total_value: number;
  total_revenue_at_risk: number;
  high_risk_exposure: number;
  model_version: string;
  note?: string;
  error?: string;
}

export interface Explanation {
  customer_id: string;
  churn_probability: number;
  risk_level: string;
  model_version: string;
  top_risk_factors: string[];
  top_protective_factors: string[];
  contributions: { feature: string; shap_value: number; direction: string }[];
  disclaimer?: string;
}

export interface Recommendations {
  customer_id: string;
  churn_probability: number;
  risk_level: string;
  recommendations: {
    intervention: string;
    reason: string;
    estimated_cost: number;
    evidence: string;
    estimated_financial_exposure?: number;
  }[];
  limitations?: string;
}

export interface ModelInfo {
  name: string;
  version: string;
  threshold: number;
  calibrator: string;
  artifact_path: string;
}

export interface Health {
  status: string;
  version: string;
  model_loaded: boolean;
}

export interface DriftReport {
  data_drift?: {
    n_alerts: number;
    features: { feature: string; psi: number | null; status: string }[];
  };
  prediction_drift?: { psi: number; status: string };
  missing_values?: { status: string; alerts: Record<string, number> };
  error?: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    signal: AbortSignal.timeout(60000),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`API ${res.status}: ${body.slice(0, 200)}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/health"),
  modelInfo: () => request<ModelInfo>("/model/info"),
  overview: () => request<Overview>("/analytics/overview"),
  predict: (customer: Record<string, unknown>) =>
    request<Prediction>("/predict", {
      method: "POST",
      body: JSON.stringify({ customer }),
    }),
  batchPredict: (customers: Record<string, unknown>[]) =>
    request<{ count: number; predictions: Prediction[] }>("/predict/batch", {
      method: "POST",
      body: JSON.stringify({ customers }),
    }),
  explanation: (customerId: string, features: Record<string, unknown>) => {
    const qs = new URLSearchParams(
      Object.fromEntries(
        Object.entries(features).map(([k, v]) => [k, String(v ?? "")]),
      ),
    );
    return request<Explanation>(
      `/customers/${encodeURIComponent(customerId)}/explanation?${qs}`,
    );
  },
  recommendations: (customerId: string, features: Record<string, unknown>) => {
    const qs = new URLSearchParams(
      Object.fromEntries(
        Object.entries(features).map(([k, v]) => [k, String(v ?? "")]),
      ),
    );
    return request<Recommendations>(
      `/customers/${encodeURIComponent(customerId)}/recommendations?${qs}`,
    );
  },
  drift: () => request<DriftReport>("/monitoring/drift"),
};
