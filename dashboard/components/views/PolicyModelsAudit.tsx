"use client";

/**
 * Secondary views: Rules (decision policy), Models, Audit Logs.
 *
 * Every value shown is read from the live API — /health, /metrics and
 * /audit-log/verify. Nothing is hardcoded, so these pages stay correct if the
 * threshold or cost model is reconfigured server-side.
 */

import {
  Binoculars,
  Brain,
  CheckCircle2,
  Coins,
  Database,
  RefreshCw,
  ScrollText,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  XCircle,
} from "lucide-react";
import { useEffect, useState } from "react";
import { chartUrl, verifyChain } from "@/lib/api";
import { clockTime, inr, num, pct } from "@/lib/format";
import type { AuditRecord, ChainVerification, Health, Metrics } from "@/lib/types";
import { DecisionBadge, SectionHeader } from "../primitives";

/* =================================================================== Rules */

const GATE_ROWS = [
  {
    detector: "Above threshold",
    verifier: "Anomalous",
    action: "AUTO_BLOCK" as const,
    note: "Both models independently agree on high risk.",
  },
  {
    detector: "Below threshold",
    verifier: "Ordinary",
    action: "AUTO_ALLOW" as const,
    note: "Both models independently agree on low risk.",
  },
  {
    detector: "Above threshold",
    verifier: "Ordinary",
    action: "ESCALATE_TO_REVIEW" as const,
    note: "Possible detector false positive on an unusual but legitimate customer.",
  },
  {
    detector: "Below threshold",
    verifier: "Anomalous",
    action: "ESCALATE_TO_REVIEW" as const,
    note: "Structurally novel traffic the supervised model has not seen before.",
  },
];

export function RulesView({ health, metrics }: { health: Health | null; metrics: Metrics | null }) {
  return (
    <div style={{ display: "grid", gap: 16 }}>
      <section className="panel">
        <SectionHeader
          icon={<SlidersHorizontal size={14} strokeWidth={2.2} />}
          title="Decision policy"
          subtitle="The active rule set governing autonomous action"
        />
        <div className="panel-body" style={{ display: "grid", gap: 18 }}>
          <div>
            <div className="label" style={{ marginBottom: 10 }}>
              Agreement gate
            </div>
            <div className="tbl-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th scope="col">Detector</th>
                    <th scope="col">Verifier</th>
                    <th scope="col">Action</th>
                    <th scope="col">Rationale</th>
                  </tr>
                </thead>
                <tbody>
                  {GATE_ROWS.map((r) => (
                    <tr key={r.detector + r.verifier} style={{ cursor: "default" }}>
                      <td>{r.detector}</td>
                      <td>{r.verifier}</td>
                      <td>
                        <DecisionBadge decision={r.action} />
                      </td>
                      <td
                        style={{
                          whiteSpace: "normal",
                          color: "var(--text-2)",
                          fontSize: 12.5,
                          maxWidth: 420,
                        }}
                      >
                        {r.note}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="note" style={{ marginTop: 10 }}>
              A disagreement is never resolved by trusting one model. Doing so would make the
              second model decorative — it would change no outcome.
            </p>
          </div>
        </div>
      </section>

      <div className="chart-grid">
        <section className="panel">
          <SectionHeader
            icon={<ShieldCheck size={14} strokeWidth={2.2} />}
            title="Active thresholds"
            subtitle="Loaded from the running service"
          />
          <div className="panel-body">
            <dl className="kv">
              <dt>Detector decision threshold</dt>
              <dd className="mono">{health?.decision_threshold?.toFixed(6) ?? "—"}</dd>
              <dt>Selected by</dt>
              <dd>Minimum expected cost</dd>
              <dt>Selected on</dt>
              <dd>Validation slice</dd>
              <dt>Pipeline version</dt>
              <dd className="mono">v{health?.pipeline_version ?? "—"}</dd>
              <dt>Model trained</dt>
              <dd className="mono">{health?.model_trained_at ?? "—"}</dd>
            </dl>
          </div>
        </section>

        <section className="panel">
          <SectionHeader
            icon={<Coins size={14} strokeWidth={2.2} />}
            title="Cost model"
            subtitle="What each error is priced at"
          />
          <div className="panel-body">
            <dl className="kv">
              <dt>False negative</dt>
              <dd>{health?.cost_model.false_negative ?? "—"}</dd>
              <dt>False positive</dt>
              <dd>{inr(health?.cost_model.false_positive_inr)}</dd>
              <dt>Manual review</dt>
              <dd>{inr(metrics?.assumptions.manual_review_cost_inr)}</dd>
            </dl>
            <p className="note" style={{ marginTop: 12 }}>
              {metrics?.assumptions.note}
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

/* ================================================================== Models */

export function ModelsView({ metrics }: { metrics: Metrics | null }) {
  const ho = metrics?.held_out_evaluation;
  const charts: [string, string][] = [
    ["cost_vs_threshold.png", "The threshold minimises rupee cost, not F1. The two optima sit in different places."],
    ["pr_curve.png", "Precision–recall on the held-out set with the deployed operating point marked."],
    ["confusion_matrix.png", "Confusion matrix at the deployed threshold, each cell priced in rupees."],
    ["cost_comparison.png", "Every strategy priced against the same cost model."],
    ["action_buckets.png", "What the agreement gate routes where."],
    ["robustness.png", "How often a 1% amount change flips the decision."],
    ["fp_cost_sensitivity.png", "Sensitivity to the assumed false-positive friction cost."],
  ];

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="chart-grid">
        <section className="panel">
          <SectionHeader
            icon={<Brain size={14} strokeWidth={2.2} />}
            title="Detector"
            subtitle="XGBoost · supervised"
          />
          <div className="panel-body">
            <dl className="kv">
              <dt>Objective</dt>
              <dd>Match known fraud patterns</dd>
              <dt>Trained with labels</dt>
              <dd style={{ color: "var(--warning)" }}>Yes</dd>
              <dt>ROC-AUC</dt>
              <dd className="mono">{ho?.roc_auc.toFixed(4) ?? "—"}</dd>
              <dt>PR-AUC</dt>
              <dd className="mono">{ho?.pr_auc.toFixed(4) ?? "—"}</dd>
              <dt>Precision</dt>
              <dd className="mono">{ho?.precision.toFixed(3) ?? "—"}</dd>
              <dt>Recall</dt>
              <dd className="mono">{ho?.recall.toFixed(3) ?? "—"}</dd>
            </dl>
          </div>
        </section>

        <section className="panel">
          <SectionHeader
            icon={<Binoculars size={14} strokeWidth={2.2} />}
            title="Verifier"
            subtitle="Isolation Forest · unsupervised"
          />
          <div className="panel-body">
            <dl className="kv">
              <dt>Objective</dt>
              <dd>Detect structural anomaly</dd>
              <dt>Trained with labels</dt>
              <dd style={{ color: "var(--success)" }}>Never</dd>
              <dt>Role</dt>
              <dd>Independent second opinion</dd>
              <dt>Gate</dt>
              <dd>Must agree to act</dd>
            </dl>
            <p className="note" style={{ marginTop: 12 }}>
              Trained without ever seeing a fraud label, so its failures are uncorrelated with
              the detector&apos;s. That independence is what makes the agreement gate meaningful.
            </p>
          </div>
        </section>
      </div>

      {ho && (
        <section className="panel">
          <SectionHeader
            icon={<ShieldAlert size={14} strokeWidth={2.2} />}
            title="Held-out evaluation"
            subtitle="Temporal split — the latest 30% of transactions by timestamp, scored once"
          />
          <div className="panel-body">
            <dl className="kv" style={{ maxWidth: 620 }}>
              <dt>Savings vs naive baseline</dt>
              <dd style={{ color: "var(--success)" }}>
                {inr(ho.savings_vs_baseline_inr)} ({ho.savings_vs_baseline_pct.toFixed(1)}%)
              </dd>
              <dt>Cost of choosing F1 instead</dt>
              <dd style={{ color: "var(--danger)" }}>
                +{inr(ho.f1_choice_would_cost_extra_inr)}
              </dd>
            </dl>
          </div>
        </section>
      )}

      <div className="chart-grid">
        {charts.map(([file, caption]) => (
          <section className="panel" key={file}>
            <SectionHeader title={file.replace(".png", "").replace(/_/g, " ")} subtitle={caption} />
            <div className="panel-body">
              <img className="chart-img" src={chartUrl(file)} alt={caption} loading="lazy" />
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}

/* ============================================================== Audit Logs */

export function AuditLogsView({
  records,
  onSelect,
}: {
  records: AuditRecord[];
  onSelect: (r: AuditRecord) => void;
}) {
  const [chain, setChain] = useState<ChainVerification | null>(null);
  const [checking, setChecking] = useState(false);

  const check = async () => {
    setChecking(true);
    try {
      setChain(await verifyChain());
    } catch {
      setChain(null);
    } finally {
      setChecking(false);
    }
  };
  useEffect(() => {
    void check();
  }, []);

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <section className="panel">
        <SectionHeader
          icon={<ShieldCheck size={14} strokeWidth={2.2} />}
          title="Chain integrity"
          subtitle="Recomputes every SHA-256 link in the append-only log"
          actions={
            <button className="btn btn-ghost btn-sm" onClick={check} disabled={checking}>
              <RefreshCw size={13} strokeWidth={2.2} className={checking ? "spin" : undefined} />
              {checking ? "Verifying…" : "Re-verify"}
            </button>
          }
        />
        <div className="panel-body">
          {chain ? (
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              {chain.valid ? (
                <CheckCircle2 size={18} strokeWidth={2.2} color="var(--success)" />
              ) : (
                <XCircle size={18} strokeWidth={2.2} color="var(--danger)" />
              )}
              <div>
                <div style={{ fontWeight: 550, color: chain.valid ? "var(--success)" : "var(--danger)" }}>
                  {chain.valid ? "Chain verified" : "Chain broken"}
                </div>
                <div className="note">
                  {chain.valid
                    ? `All ${num(chain.records)} records hash-chained and unmodified.`
                    : `First break at index ${chain.first_broken_index} (transaction ${chain.first_broken_transaction_id}).`}
                </div>
              </div>
            </div>
          ) : (
            <div className="note">{checking ? "Verifying…" : "Verification unavailable."}</div>
          )}
        </div>
      </section>

      <section className="panel">
        <SectionHeader
          icon={<ScrollText size={14} strokeWidth={2.2} />}
          title="Decision records"
          subtitle={`${num(records.length)} most recent entries — select a row for its full trace`}
        />
        <div className="panel-body flush">
          <div className="tbl-wrap" style={{ maxHeight: 620, overflowY: "auto" }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th scope="col">Seq</th>
                  <th scope="col">Time</th>
                  <th scope="col">Decision</th>
                  <th scope="col">Transaction</th>
                  <th scope="col" style={{ textAlign: "right" }}>
                    Amount
                  </th>
                  <th scope="col">Record hash</th>
                </tr>
              </thead>
              <tbody>
                {records.map((r) => (
                  <tr
                    key={r.record_hash}
                    tabIndex={0}
                    onClick={() => onSelect(r)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelect(r);
                      }
                    }}
                  >
                    <td className="mono" style={{ color: "var(--text-3)" }}>
                      {r.sequence}
                    </td>
                    <td className="mono">{clockTime(r.decided_at)}</td>
                    <td>
                      <DecisionBadge decision={r.action} />
                    </td>
                    <td className="txn-id">#{r.transaction_id}</td>
                    <td className="td-num">{inr(r.amount_inr, 2)}</td>
                    <td className="mono" style={{ color: "var(--text-3)" }}>
                      {r.record_hash.slice(0, 16)}…
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}

export { Database };
