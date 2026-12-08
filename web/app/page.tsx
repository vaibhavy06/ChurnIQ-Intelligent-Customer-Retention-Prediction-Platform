"use client";

import { useCallback, useEffect, useState } from "react";
import {
  api, DriftReport, Explanation, Health, ModelInfo, Overview,
  Prediction, Recommendations,
} from "@/lib/api";

type Tab = "overview" | "predict" | "customer" | "model" | "monitoring";

const FEATURES = [
  ["customerID", "text"], ["gender", "select:Male,Female"],
  ["SeniorCitizen", "number"], ["Partner", "select:Yes,No"],
  ["Dependents", "select:Yes,No"], ["tenure", "number"],
  ["PhoneService", "select:Yes,No"],
  ["MultipleLines", "select:Yes,No,No phone service"],
  ["InternetService", "select:DSL,Fiber optic,No"],
  ["OnlineSecurity", "select:Yes,No,No internet service"],
  ["OnlineBackup", "select:Yes,No,No internet service"],
  ["DeviceProtection", "select:Yes,No,No internet service"],
  ["TechSupport", "select:Yes,No,No internet service"],
  ["StreamingTV", "select:Yes,No,No internet service"],
  ["StreamingMovies", "select:Yes,No,No internet service"],
  ["Contract", "select:Month-to-month,One year,Two year"],
  ["PaperlessBilling", "select:Yes,No"],
  ["PaymentMethod", "select:Electronic check,Mailed check,Bank transfer (automatic),Credit card (automatic)"],
  ["MonthlyCharges", "number"], ["TotalCharges", "number"],
] as const;

const DEFAULT_CUSTOMER: Record<string, string> = {
  customerID: "WEB_001", gender: "Female", SeniorCitizen: "0",
  Partner: "Yes", Dependents: "No", tenure: "3", PhoneService: "Yes",
  MultipleLines: "Yes", InternetService: "Fiber optic",
  OnlineSecurity: "No", OnlineBackup: "No", DeviceProtection: "No",
  TechSupport: "No", StreamingTV: "No", StreamingMovies: "No",
  Contract: "Month-to-month", PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check", MonthlyCharges: "99.65",
  TotalCharges: "298.95",
};

export default function Home() {
  const [tab, setTab] = useState<Tab>("overview");
  const [health, setHealth] = useState<Health | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setApiError(String(e)));
  }, []);

  return (
    <div className="app">
      <header className="top">
        <h1>
          Churn<span>IQ</span>
        </h1>
        <span className={`status-pill ${health?.model_loaded ? "ok" : "bad"}`}>
          {health ? (health.model_loaded ? "API + model online" : "API up, model offline") : apiError ? "API unreachable" : "connecting…"}
        </span>
      </header>

      <nav className="tabs">
        {(["overview", "predict", "customer", "model", "monitoring"] as Tab[]).map((t) => (
          <button key={t} className={`tab ${tab === t ? "active" : ""}`} onClick={() => setTab(t)}>
            {t[0].toUpperCase() + t.slice(1)}
          </button>
        ))}
      </nav>

      {tab === "overview" && <OverviewTab />}
      {tab === "predict" && <PredictTab />}
      {tab === "customer" && <CustomerTab />}
      {tab === "model" && <ModelTab health={health} />}
      {tab === "monitoring" && <MonitoringTab />}
    </div>
  );
}

function OverviewTab() {
  const [data, setData] = useState<Overview | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.overview()
      .then(setData)
      .catch((e) => setErr(String(e)))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="loading">Computing portfolio analytics…</div>;
  if (err) return <div className="error-box">{err}</div>;
  if (!data) return null;

  const maxCount = Math.max(...(data.risk_distribution?.counts || [1]), 1);

  return (
    <>
      {data.note && <div className="notice">{data.note}</div>}
      <div className="grid cols-4">
        <div className="card"><div className="kpi">{data.total_customers.toLocaleString()}</div><div className="kpi-label">Total customers</div></div>
        <div className="card"><div className="kpi" style={{ color: "var(--red)" }}>{data.predicted_high_risk.toLocaleString()}</div><div className="kpi-label">Predicted high-risk</div></div>
        <div className="card"><div className="kpi">{data.observed_churn_rate != null ? `${(data.observed_churn_rate * 100).toFixed(1)}%` : "—"}</div><div className="kpi-label">Observed churn rate</div></div>
        <div className="card"><div className="kpi">${Math.round(data.total_revenue_at_risk).toLocaleString()}</div><div className="kpi-label">Est. revenue at risk</div><div className="kpi-sub">heuristic CLV × P(churn)</div></div>
      </div>
      <div className="grid cols-2" style={{ marginTop: "1rem" }}>
        <div className="card">
          <h3>Churn probability distribution</h3>
          {(data.risk_distribution?.labels || []).map((l, i) => (
            <div className="bar-row" key={l}>
              <span className="lbl">{l}</span>
              <div className="track"><div className="fill" style={{ width: `${((data.risk_distribution.counts[i] || 0) / maxCount) * 100}%` }} /></div>
              <span className="val">{(data.risk_distribution.counts[i] || 0).toLocaleString()}</span>
            </div>
          ))}
        </div>
        <div className="card">
          <h3>Risk segments</h3>
          <div className="bar-row"><span className="lbl">High</span><div className="track"><div className="fill" style={{ width: `${(data.predicted_high_risk / Math.max(data.total_customers, 1)) * 100}%`, background: "var(--red)" }} /></div><span className="val">{data.predicted_high_risk.toLocaleString()}</span></div>
          <div className="bar-row"><span className="lbl">Medium</span><div className="track"><div className="fill" style={{ width: `${(data.predicted_medium_risk / Math.max(data.total_customers, 1)) * 100}%`, background: "var(--amber)" }} /></div><span className="val">{data.predicted_medium_risk.toLocaleString()}</span></div>
          <div className="bar-row"><span className="lbl">Low</span><div className="track"><div className="fill" style={{ width: `${(data.predicted_low_risk / Math.max(data.total_customers, 1)) * 100}%`, background: "var(--green)" }} /></div><span className="val">{data.predicted_low_risk.toLocaleString()}</span></div>
          <p className="kpi-sub" style={{ marginTop: "0.75rem" }}>Model version: {data.model_version}</p>
        </div>
      </div>
    </>
  );
}

function CustomerForm({ onSubmit, submitLabel, busy }: {
  onSubmit: (f: Record<string, string>) => void;
  submitLabel: string; busy: boolean;
}) {
  const [form, setForm] = useState<Record<string, string>>(DEFAULT_CUSTOMER);
  return (
    <form className="grid-form" onSubmit={(e) => { e.preventDefault(); onSubmit(form); }}>
      {FEATURES.map(([key, kind]) => (
        <label key={key}>
          {key}
          {kind.startsWith("select:") ? (
            <select value={form[key] ?? ""} onChange={(e) => setForm({ ...form, [key]: e.target.value })}>
              {kind.slice(7).split(",").map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          ) : (
            <input type={kind === "number" ? "number" : "text"} step="any"
              value={form[key] ?? ""}
              onChange={(e) => setForm({ ...form, [key]: e.target.value })} />
          )}
        </label>
      ))}
      <button className="primary" disabled={busy}>{busy ? "Running…" : submitLabel}</button>
    </form>
  );
}

function toPayload(form: Record<string, string>) {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(form)) {
    if (v === "") continue;
    if (["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"].includes(k)) {
      const n = Number(v); out[k] = Number.isNaN(n) ? v : n;
    } else out[k] = v;
  }
  return out;
}

function PredictTab() {
  const [result, setResult] = useState<Prediction | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [lastForm, setLastForm] = useState<Record<string, string>>(DEFAULT_CUSTOMER);

  const run = async (form: Record<string, string>) => {
    setBusy(true); setErr(null); setResult(null); setLastForm(form);
    try { setResult(await api.predict(toPayload(form))); }
    catch (e) { setErr(String(e)); }
    finally { setBusy(false); }
  };

  return (
    <>
      <div className="card"><h3>Customer features</h3><CustomerForm onSubmit={run} submitLabel="Predict churn" busy={busy} /></div>
      {err && <div className="error-box" style={{ marginTop: "1rem" }}>{err}</div>}
      {result && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h3>Prediction</h3>
          <div className="grid cols-4">
            <div><div className="kpi">{(result.churn_probability * 100).toFixed(1)}%</div><div className="kpi-label">P(churn)</div></div>
            <div><span className={`badge ${result.risk_level}`}>{result.risk_level} RISK</span><div className="kpi-label" style={{ marginTop: "0.4rem" }}>{result.churn_predicted ? "Predicted churn" : "Predicted retain"}</div></div>
            <div><div className="kpi">{result.estimated_customer_value != null ? `$${Math.round(result.estimated_customer_value).toLocaleString()}` : "—"}</div><div className="kpi-label">Est. customer value</div></div>
            <div><div className="kpi">{result.potential_financial_exposure != null ? `$${Math.round(result.potential_financial_exposure).toLocaleString()}` : "—"}</div><div className="kpi-label">Financial exposure</div></div>
          </div>
          {result.top_risk_factors.length > 0 && (
            <p className="kpi-sub">Top risk factors: {result.top_risk_factors.join(", ")}</p>
          )}
          <p className="kpi-sub">Model {result.model_version} · threshold {result.decision_threshold}</p>
          <ShapAndRecs customerId={result.customer_id || lastForm.customerID || "WEB_001"} form={lastForm} />
        </div>
      )}
    </>
  );
}

function ShapAndRecs({ customerId, form }: { customerId: string; form: Record<string, string> }) {
  const [expl, setExpl] = useState<Explanation | null>(null);
  const [recs, setRecs] = useState<Recommendations | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setBusy(true); setErr(null);
    try {
      const payload = toPayload(form);
      const [e, r] = await Promise.all([
        api.explanation(customerId, payload).catch(() => null),
        api.recommendations(customerId, payload).catch(() => null),
      ]);
      setExpl(e); setRecs(r);
      if (!e && !r) setErr("Explanation/recommendations unavailable");
    } finally { setBusy(false); }
  };

  const maxAbs = Math.max(...(expl?.contributions.map((c) => Math.abs(c.shap_value)) || [1]), 0.001);
  const mid = maxAbs / 2;

  return (
    <div style={{ marginTop: "1rem" }}>
      <button className="ghost" onClick={load} disabled={busy}>
        {busy ? "Loading…" : "Load SHAP explanation + recommendations"}
      </button>
      {err && <div className="error-box" style={{ marginTop: "0.75rem" }}>{err}</div>}
      {expl && (
        <div className="card" style={{ marginTop: "0.75rem" }}>
          <h3>SHAP explanation</h3>
          {expl.contributions.slice(0, 10).map((c, i) => (
            <div className="shap-row" key={i}>
              <span className="feat" title={c.feature}>{c.feature}</span>
              <div className="track">
                <div className={`fill ${c.shap_value >= 0 ? "pos" : "neg"}`}
                  style={{
                    left: c.shap_value >= 0 ? "50%" : `${50 - (Math.abs(c.shap_value) / maxAbs) * 50}%`,
                    width: `${(Math.abs(c.shap_value) / maxAbs) * 50}%`,
                  }} />
              </div>
              <span className="num">{c.shap_value >= 0 ? "+" : ""}{c.shap_value.toFixed(3)}</span>
            </div>
          ))}
          {expl.disclaimer && <p className="kpi-sub" style={{ marginTop: "0.6rem" }}>{expl.disclaimer}</p>}
        </div>
      )}
      {recs && (
        <div className="card" style={{ marginTop: "0.75rem" }}>
          <h3>Retention recommendations</h3>
          {recs.recommendations.length === 0 && <p className="kpi-sub">No recommendations triggered.</p>}
          {recs.recommendations.map((r, i) => (
            <div className="rec" key={i}>
              <h4>{r.intervention}</h4>
              <p>{r.reason}</p>
              <p>Est. cost ${r.estimated_cost} · {r.evidence}</p>
            </div>
          ))}
          {recs.limitations && <p className="kpi-sub">{recs.limitations}</p>}
        </div>
      )}
    </div>
  );
}

function CustomerTab() {
  const [form, setForm] = useState<Record<string, string>>(DEFAULT_CUSTOMER);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true); setErr(null); setPred(null);
    try { setPred(await api.predict(toPayload(form))); }
    catch (e) { setErr(String(e)); }
    finally { setBusy(false); }
  };

  return (
    <>
      <div className="card"><h3>Look up / score a customer</h3>
        <CustomerForm onSubmit={(f) => { setForm(f); run(); }} submitLabel="Score customer" busy={busy} />
      </div>
      {err && <div className="error-box" style={{ marginTop: "1rem" }}>{err}</div>}
      {pred && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h3>Result — {pred.customer_id}</h3>
          <table className="table">
            <tbody>
              <tr><td>Churn probability</td><td><strong>{(pred.churn_probability * 100).toFixed(1)}%</strong></td></tr>
              <tr><td>Risk level</td><td><span className={`badge ${pred.risk_level}`}>{pred.risk_level}</span></td></tr>
              <tr><td>Model version</td><td>{pred.model_version}</td></tr>
              <tr><td>Decision threshold</td><td>{pred.decision_threshold}</td></tr>
              <tr><td>Estimated customer value</td><td>{pred.estimated_customer_value != null ? `$${Math.round(pred.estimated_customer_value).toLocaleString()}` : "—"}</td></tr>
              <tr><td>Financial exposure</td><td>{pred.potential_financial_exposure != null ? `$${Math.round(pred.potential_financial_exposure).toLocaleString()}` : "—"}</td></tr>
            </tbody>
          </table>
          <ShapAndRecs customerId={pred.customer_id || form.customerID || "WEB_001"} form={form} />
        </div>
      )}
    </>
  );
}

function ModelTab({ health }: { health: Health | null }) {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.modelInfo().then(setInfo).catch((e) => setErr(String(e)));
  }, []);
  return (
    <div className="grid cols-2">
      <div className="card"><h3>Active model</h3>
        {err ? <div className="error-box">{err}</div> : info ? (
          <table className="table"><tbody>
            <tr><td>Name</td><td>{info.name}</td></tr>
            <tr><td>Version</td><td>{info.version}</td></tr>
            <tr><td>Decision threshold</td><td>{info.threshold}</td></tr>
            <tr><td>Calibrator</td><td>{info.calibrator}</td></tr>
            <tr><td>API status</td><td>{health?.status ?? "unknown"}</td></tr>
          </tbody></table>
        ) : <div className="loading">Loading…</div>}
      </div>
      <div className="card"><h3>About model evaluation</h3>
        <p className="kpi-sub">
          Trained models, metrics and calibration details live in the
          training reports (<code>reports/model_comparison.csv</code>) and
          the Streamlit dashboard&apos;s Model Intelligence page. The API
          serves the champion artifact only.
        </p>
      </div>
    </div>
  );
}

function MonitoringTab() {
  const [data, setData] = useState<DriftReport | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    setBusy(true); setErr(null);
    try { setData(await api.drift()); }
    catch (e) { setErr(String(e)); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <h3>Drift &amp; monitoring</h3>
      <button className="ghost" onClick={load} disabled={busy}>
        {busy ? "Computing…" : "Run drift report"}
      </button>
      {err && <div className="error-box" style={{ marginTop: "0.75rem" }}>{err}</div>}
      {data?.error && <div className="error-box" style={{ marginTop: "0.75rem" }}>{data.error}</div>}
      {data && !data.error && (
        <div style={{ marginTop: "1rem" }}>
          <p>Data drift alerts: <strong>{data.data_drift?.n_alerts ?? "—"}</strong></p>
          <p>Prediction drift PSI: <strong>{data.prediction_drift?.psi?.toFixed(3) ?? "—"}</strong> ({data.prediction_drift?.status})</p>
          <p>Missing-value status: <strong>{data.missing_values?.status ?? "—"}</strong></p>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Feature</th><th>PSI</th><th>Status</th></tr></thead>
              <tbody>
                {(data.data_drift?.features || []).slice(0, 20).map((f) => (
                  <tr key={f.feature}>
                    <td>{f.feature}</td>
                    <td>{f.psi != null ? f.psi.toFixed(3) : "—"}</td>
                    <td><span className={`badge ${f.status === "alert" ? "HIGH" : "LOW"}`}>{f.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
