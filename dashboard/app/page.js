"use client";

/**
 * Fraud Risk Manager - live operations dashboard.
 *
 * Every number on this page comes from the running FastAPI service. There is
 * no mock data and no hardcoded metric: the KPIs come from /metrics, the feed
 * from /audit-log, the scoring result from /score, and the evaluation charts
 * are served from /charts. If the API is down the page says so rather than
 * rendering stale placeholders.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

const COLORS = {
  AUTO_BLOCK: "#e05252",
  ESCALATE_TO_REVIEW: "#e0a020",
  AUTO_ALLOW: "#3fa06a",
};
const SHORT = {
  AUTO_BLOCK: "BLOCK",
  ESCALATE_TO_REVIEW: "REVIEW",
  AUTO_ALLOW: "ALLOW",
};

/** Indian digit grouping - the cost model is denominated in rupees. */
function inr(n, digits = 0) {
  if (n === null || n === undefined || Number.isNaN(n)) return "--";
  return "₹" + Number(n).toLocaleString("en-IN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}
function pct(n, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "--";
  return (Number(n) * 100).toFixed(digits) + "%";
}

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [records, setRecords] = useState([]);
  const [selected, setSelected] = useState(null);
  const [scoreResult, setScoreResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [form, setForm] = useState({
    TransactionAmt: "12500",
    ProductCD: "C",
    card4: "visa",
    card6: "credit",
    P_emaildomain: "temp-mail.org",
    R_emaildomain: "mail.ru",
    DeviceType: "mobile",
    DeviceInfo: "rv:48.0",
    addr1: "204",
    C1: "12",
    C13: "18",
    D1: "4",
  });
  const feedRef = useRef(null);

  // ---------------------------------------------------------------- polling
  const refresh = useCallback(async () => {
    try {
      const [h, m, a] = await Promise.all([
        fetch(`${API}/health`).then((r) => r.json()),
        fetch(`${API}/metrics`).then((r) => r.json()),
        fetch(`${API}/audit-log?limit=60`).then((r) => r.json()),
      ]);
      setHealth(h);
      setMetrics(m);
      // newest first for the feed
      setRecords([...(a.records || [])].reverse());
      setErr(null);
    } catch {
      setErr(
        `Cannot reach the API at ${API}. Start it with:  uvicorn api:app --port 8000`
      );
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 2500); // live-updating feed
    return () => clearInterval(id);
  }, [refresh]);

  // ---------------------------------------------------------------- actions
  async function scoreTransaction(e) {
    e?.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      const payload = {};
      for (const [k, v] of Object.entries(form)) {
        if (v === "" || v === null) continue;
        // numeric IEEE-CIS fields must go over the wire as numbers
        payload[k] = /^(TransactionAmt|addr1|card1|C\d+|D\d+)$/.test(k)
          ? Number(v)
          : v;
      }
      const res = await fetch(`${API}/score`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error((await res.text()).slice(0, 300));
      const data = await res.json();
      setScoreResult(data);
      setSelected(data);
      refresh();
    } catch (e2) {
      setErr(`Scoring failed: ${e2.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function loadSample(kind) {
    try {
      const r = await fetch(`${API}/sample-transaction?kind=${kind}`).then((x) =>
        x.json()
      );
      const t = r.transaction || {};
      const next = { ...form };
      for (const k of Object.keys(next)) next[k] = t[k] !== undefined ? String(t[k]) : "";
      // keep the amount always populated
      if (t.TransactionAmt !== undefined)
        next.TransactionAmt = String(Math.round(t.TransactionAmt * 100) / 100);
      setForm(next);
    } catch {
      setErr("Could not load a sample transaction.");
    }
  }

  // ----------------------------------------------------------------- charts
  const actionData = useMemo(() => {
    if (!metrics?.actions) return [];
    return Object.entries(metrics.actions)
      .filter(([, v]) => v > 0)
      .map(([k, v]) => ({ name: SHORT[k] || k, key: k, value: v }));
  }, [metrics]);

  const costData = useMemo(() => {
    if (!metrics) return [];
    return [
      { name: "Naive baseline", value: metrics.naive_baseline_cost_inr || 0, fill: "#e05252" },
      { name: "This system", value: metrics.our_cost_inr || 0, fill: "#4c8dd9" },
    ];
  }, [metrics]);

  const detail = selected || scoreResult;
  const ho = metrics?.held_out_evaluation;

  return (
    <div className="wrap">
      <header className="top">
        <div>
          <h1>Fraud Risk Manager</h1>
          <div className="sub">
            Detector &rarr; verifier &rarr; auto-responder &middot; every autonomous
            action is explained, gated by two independent models, and logged
          </div>
        </div>
        <div className="status">
          <span className={`dot ${health ? "" : "bad"}`} />
          {health ? (
            <span>
              API healthy &middot; threshold{" "}
              {health.decision_threshold?.toFixed(3)} &middot;{" "}
              {health.audit_log_records?.toLocaleString("en-IN")} audit records
            </span>
          ) : (
            <span>API unreachable</span>
          )}
        </div>
      </header>

      {err && (
        <div className="banner" style={{ borderLeftColor: "#e05252", color: "#e8b0b0" }}>
          {err}
        </div>
      )}

      {/* --------------------------------------------------------- KPIs */}
      <div className="kpis">
        <div className="kpi">
          <div className="label">Transactions scored</div>
          <div className="value">
            {(metrics?.transactions_scored ?? 0).toLocaleString("en-IN")}
          </div>
          <div className="note">{metrics?.labelled_transactions ?? 0} with known outcome</div>
        </div>
        <div className="kpi allow">
          <div className="label">Fraud caught</div>
          <div className="value">{metrics?.fraud_caught ?? 0}</div>
          <div className="note">
            {inr(metrics?.fraud_value_caught_inr)} prevented &middot;{" "}
            {metrics?.fraud_missed ?? 0} missed
          </div>
        </div>
        <div className="kpi money">
          <div className="label">Saved vs naive baseline</div>
          <div className="value">{inr(metrics?.money_saved_vs_baseline_inr)}</div>
          <div className="note">
            vs {inr(metrics?.naive_baseline_cost_inr)} for &quot;block above p95 amount&quot;
          </div>
        </div>
        <div className="kpi escalate">
          <div className="label">Escalation rate</div>
          <div className="value">{pct(metrics?.escalation_rate)}</div>
          <div className="note">models disagreed &rarr; human decides</div>
        </div>
        <div className="kpi block">
          <div className="label">Auto-block rate</div>
          <div className="value">{pct(metrics?.auto_block_rate)}</div>
          <div className="note">both models agreed on high risk</div>
        </div>
      </div>

      {/* ------------------------------------------------- feed + scorer */}
      <div className="grid">
        <div className="panel">
          <h2>
            <span>Live decision feed</span>
            <span style={{ textTransform: "none", letterSpacing: 0, fontWeight: 400 }}>
              polling /audit-log every 2.5s
            </span>
          </h2>
          <div className="feed" ref={feedRef}>
            {records.length === 0 && (
              <div className="empty">
                No decisions yet. Score a transaction, or run{" "}
                <code>python -m src.pipeline</code> to replay held-out traffic.
              </div>
            )}
            {records.map((r) => (
              <div
                key={r.sequence}
                className={`row ${detail?.sequence === r.sequence ? "sel" : ""}`}
                onClick={() => {
                  setSelected(r);
                  setScoreResult(null);
                }}
              >
                <div className={`tag ${r.action}`}>{SHORT[r.action] || r.action}</div>
                <div>
                  <div className="id">#{r.transaction_id}</div>
                  <div className="scores">
                    detector {r.models.detector_score.toFixed(3)} &middot; verifier{" "}
                    {r.models.verifier_anomaly_score.toFixed(3)} &middot;{" "}
                    {r.models.models_agree ? "agree" : "DISAGREE"}
                  </div>
                </div>
                <div className="amt">{inr(r.amount_inr, 2)}</div>
              </div>
            ))}
          </div>
        </div>

        <div>
          <div className="panel">
            <h2>Score a transaction</h2>
            <div className="body">
              <form onSubmit={scoreTransaction}>
                <div className="fields">
                  <div className="full">
                    <label>Amount (INR)</label>
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      required
                      value={form.TransactionAmt}
                      onChange={(e) =>
                        setForm({ ...form, TransactionAmt: e.target.value })
                      }
                    />
                  </div>
                  <div>
                    <label>Payer email domain</label>
                    <input
                      value={form.P_emaildomain}
                      onChange={(e) =>
                        setForm({ ...form, P_emaildomain: e.target.value })
                      }
                    />
                  </div>
                  <div>
                    <label>Recipient email domain</label>
                    <input
                      value={form.R_emaildomain}
                      onChange={(e) =>
                        setForm({ ...form, R_emaildomain: e.target.value })
                      }
                    />
                  </div>
                  <div>
                    <label>Product code</label>
                    <select
                      value={form.ProductCD}
                      onChange={(e) => setForm({ ...form, ProductCD: e.target.value })}
                    >
                      {["W", "C", "R", "H", "S"].map((o) => (
                        <option key={o}>{o}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label>Card type</label>
                    <select
                      value={form.card6}
                      onChange={(e) => setForm({ ...form, card6: e.target.value })}
                    >
                      {["debit", "credit"].map((o) => (
                        <option key={o}>{o}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label>Device type</label>
                    <select
                      value={form.DeviceType}
                      onChange={(e) => setForm({ ...form, DeviceType: e.target.value })}
                    >
                      {["mobile", "desktop"].map((o) => (
                        <option key={o}>{o}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label>Device fingerprint</label>
                    <input
                      value={form.DeviceInfo}
                      onChange={(e) => setForm({ ...form, DeviceInfo: e.target.value })}
                    />
                  </div>
                  <div>
                    <label>C1 (velocity)</label>
                    <input
                      value={form.C1}
                      onChange={(e) => setForm({ ...form, C1: e.target.value })}
                    />
                  </div>
                  <div>
                    <label>D1 (account age, days)</label>
                    <input
                      value={form.D1}
                      onChange={(e) => setForm({ ...form, D1: e.target.value })}
                    />
                  </div>
                </div>
                <div style={{ display: "flex", gap: 9, marginTop: 14, flexWrap: "wrap" }}>
                  <button type="submit" disabled={busy}>
                    {busy ? "Scoring..." : "Score transaction"}
                  </button>
                  <button type="button" className="ghost" onClick={() => loadSample("risky")}>
                    Load risky sample
                  </button>
                  <button type="button" className="ghost" onClick={() => loadSample("safe")}>
                    Load safe sample
                  </button>
                </div>
              </form>

              {detail && (
                <div className="result">
                  <div className={`head ${detail.action}`}>
                    <span className={`tag ${detail.action}`}>
                      {SHORT[detail.action] || detail.action}
                    </span>
                    <span className="what">{detail.action.replace(/_/g, " ")}</span>
                    <span style={{ marginLeft: "auto", fontFamily: "var(--mono)", fontSize: 12 }}>
                      {inr(detail.amount_inr, 2)}
                    </span>
                  </div>
                  <div className="body2">
                    <div className="reason">{detail.reason}</div>

                    {detail.explanation?.top_contributions?.length > 0 && (
                      <>
                        <div
                          style={{
                            fontSize: 11,
                            textTransform: "uppercase",
                            letterSpacing: "0.6px",
                            color: "var(--muted)",
                            marginBottom: 9,
                          }}
                        >
                          Top SHAP contributions
                        </div>
                        <div className="bars">
                          {detail.explanation.top_contributions.map((c, i) => {
                            const max = Math.max(
                              ...detail.explanation.top_contributions.map((x) =>
                                Math.abs(x.shap_value)
                              )
                            );
                            return (
                              <div className="bar" key={i}>
                                <div className="t">
                                  <span className="n">{c.plain_name}</span>
                                  <span className="v">
                                    {c.shap_value > 0 ? "+" : ""}
                                    {c.shap_value.toFixed(3)}
                                  </span>
                                </div>
                                <div className="track">
                                  <div
                                    className={`fill ${c.direction}`}
                                    style={{
                                      width: `${(Math.abs(c.shap_value) / max) * 100}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                        <div className="summary">{detail.explanation.summary}</div>
                      </>
                    )}

                    <div className="meta">
                      <span>detector {detail.models.detector_score.toFixed(4)}</span>
                      <span>threshold {detail.models.detector_threshold.toFixed(4)}</span>
                      <span>verifier {detail.models.verifier_anomaly_score.toFixed(4)}</span>
                      <span>{detail.models.models_agree ? "models agree" : "MODELS DISAGREE"}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* ------------------------------------------------- live charts */}
      <div className="charts">
        <div className="panel">
          <h2>Decisions by action (live)</h2>
          <div className="body" style={{ height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={actionData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={52}
                  outerRadius={82}
                  paddingAngle={2}
                >
                  {actionData.map((d) => (
                    <Cell key={d.key} fill={COLORS[d.key]} stroke="#171a21" />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    background: "#1e222b",
                    border: "1px solid #2a2f3a",
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                  formatter={(v) => v.toLocaleString("en-IN")}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h2>Cost vs naive baseline (live, rupees)</h2>
          <div className="body" style={{ height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={costData} layout="vertical" margin={{ left: 20, right: 30 }}>
                <XAxis type="number" tick={{ fontSize: 11, fill: "#9aa3b2" }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={110}
                  tick={{ fontSize: 11, fill: "#9aa3b2" }}
                />
                <Tooltip
                  contentStyle={{
                    background: "#1e222b",
                    border: "1px solid #2a2f3a",
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                  formatter={(v) => inr(v, 2)}
                />
                <Bar dataKey="value" radius={[0, 5, 5, 0]}>
                  {costData.map((d, i) => (
                    <Cell key={i} fill={d.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* --------------------------- held-out evaluation (static charts) */}
      {ho && (
        <div className="banner">
          <strong>Held-out test set</strong> (temporal split, latest 30% by
          timestamp): ROC-AUC {ho.roc_auc?.toFixed(3)} &middot; PR-AUC{" "}
          {ho.pr_auc?.toFixed(3)} &middot; precision {ho.precision?.toFixed(3)}{" "}
          &middot; recall {ho.recall?.toFixed(3)} &middot; threshold{" "}
          {ho.threshold?.toFixed(3)}. Saved {inr(ho.savings_vs_baseline_inr)} (
          {ho.savings_vs_baseline_pct?.toFixed(1)}%) against the naive baseline.
          Choosing the F1-optimal threshold instead would have cost{" "}
          {inr(ho.f1_choice_would_cost_extra_inr)} more.
        </div>
      )}

      <div className="charts">
        {[
          ["cost_vs_threshold.png", "The threshold is chosen to minimise rupee cost, not F1. The two optima sit in different places, and the gap between them is real money."],
          ["pr_curve.png", "Precision-recall on the held-out set, with the deployed operating point marked. Accuracy is meaningless at a 3.5% base rate."],
          ["confusion_matrix.png", "Confusion matrix at the deployed threshold, with each cell priced in rupees."],
          ["cost_comparison.png", "Every strategy priced against the same cost model, including the naive baseline we have to beat."],
          ["action_buckets.png", "What the agreement gate routes where: fraud rate and traffic share per action."],
          ["robustness.png", "Robustness check: how often a 1% change in amount flips the decision. Reported whether or not it flatters us."],
          ["fp_cost_sensitivity.png", "Sensitivity to the one number we assumed - the flat false-positive friction cost."],
        ].map(([file, cap]) => (
          <div className="panel" key={file}>
            <h2>{file.replace(".png", "").replace(/_/g, " ")}</h2>
            <div className="chart-cap">{cap}</div>
            <div className="body">
              <img src={`${API}/charts/${file}`} alt={cap} />
            </div>
          </div>
        ))}
      </div>

      <div className="banner">
        <strong>DEFENSE-ONLY.</strong> This system detects, verifies, and responds
        to payment fraud. Nothing in this codebase can be repurposed to design,
        optimise, or evade fraud detection. Every autonomous action requires two
        independently-trained models to agree; disagreement always routes to a
        human, and every decision is written to a hash-chained append-only audit
        log before it is returned.
      </div>
    </div>
  );
}
