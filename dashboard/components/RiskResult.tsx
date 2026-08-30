"use client";

/**
 * The Risk Analysis Result panel.
 *
 * Everything rendered here traces to a value the API actually returned. The
 * "Why this transaction was flagged" list is the SHAP top-K from the response —
 * the feature name, its value, its direction and its share of evidence. No
 * bullet is written by the frontend, because an explainability surface that
 * invents its own reasons is worse than no explanation at all.
 */

import { motion } from "framer-motion";
import {
  Binoculars,
  Brain,
  CheckCircle2,
  FileClock,
  GitCompareArrows,
  Info,
} from "lucide-react";
import { DECISION_CLASS, DecisionBadge, ModelScore, RiskScoreMeter } from "./primitives";
import { inr, ms } from "@/lib/format";
import type { AuditRecord } from "@/lib/types";

function formatValue(v: number | null, feature: string): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "missing";
  if (feature.endsWith("_freq")) return `${(v * 100).toFixed(3)}%`;
  if (Math.abs(v - Math.round(v)) < 1e-9 && Math.abs(v) < 1e6) return String(Math.round(v));
  return v.toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

export function RiskResult({
  record,
  onOpenTrace,
}: {
  record: AuditRecord;
  onOpenTrace: (r: AuditRecord) => void;
}) {
  const cls = DECISION_CLASS[record.action];
  const m = record.models;
  const contribs = record.explanation?.top_contributions ?? [];
  const maxAbs = Math.max(...contribs.map((c) => Math.abs(c.shap_value)), 1e-9);

  const agree = m.models_agree;
  const agreementText = agree
    ? record.action === "AUTO_BLOCK"
      ? "Model agreement — confirmed high risk. Blocked automatically."
      : "Model agreement — confirmed low risk. Allowed automatically."
    : m.detector_flags_high_risk
      ? "Model disagreement — the detector matched known fraud patterns but the verifier found the transaction structurally ordinary. Manual review required."
      : "Model disagreement — the verifier found this structurally anomalous but the detector matched no known fraud pattern. Manual review required.";

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: [0.32, 0.72, 0, 1] }}
      className="result"
      aria-label="Risk analysis result"
    >
      <header className={`result-head ${cls}`}>
        <DecisionBadge decision={record.action} size="lg" />
        <div style={{ minWidth: 0 }}>
          <div className="txn-id" style={{ fontSize: 13 }}>
            #{record.transaction_id}
          </div>
          <div className="txn-meta">
            {inr(record.amount_inr, 2)}
            {record.stage_timings_ms && (
              <> · decided in {ms(record.stage_timings_ms.total_ms)}</>
            )}
          </div>
        </div>
        <button
          className="btn btn-ghost btn-sm"
          style={{ marginLeft: "auto" }}
          onClick={() => onOpenTrace(record)}
        >
          <FileClock size={13} strokeWidth={2.2} />
          Decision trace
        </button>
      </header>

      <div className="result-section">
        <RiskScoreMeter
          score={m.detector_score}
          threshold={m.detector_threshold}
          decision={record.action}
        />
      </div>

      <div className="result-section">
        <div className="label" style={{ marginBottom: 10 }}>
          Dual-model evaluation
        </div>
        <div className="models-row">
          <ModelScore
            name="Detector"
            icon={<Brain size={12} strokeWidth={2.2} />}
            score={m.detector_score}
            flagged={m.detector_flags_high_risk}
            verdict={m.detector_flags_high_risk ? "Matches known fraud" : "No known pattern"}
          />
          <ModelScore
            name="Verifier"
            icon={<Binoculars size={12} strokeWidth={2.2} />}
            score={m.verifier_anomaly_score}
            flagged={m.verifier_flags_anomalous}
            verdict={m.verifier_flags_anomalous ? "Structurally anomalous" : "Structurally ordinary"}
          />
        </div>

        <div className={`agreement ${agree ? "agree" : "disagree"}`}>
          {agree ? (
            <CheckCircle2 size={14} strokeWidth={2.3} aria-hidden="true" />
          ) : (
            <GitCompareArrows size={14} strokeWidth={2.3} aria-hidden="true" />
          )}
          <span>{agreementText}</span>
        </div>
      </div>

      {contribs.length > 0 && (
        <div className="result-section">
          <div className="label" style={{ marginBottom: 4 }}>
            Why this transaction was {record.action === "AUTO_ALLOW" ? "allowed" : "flagged"}
          </div>
          <p className="note" style={{ marginTop: 0, marginBottom: 12 }}>
            Top {contribs.length} SHAP contributions, ranked by impact on the model output.
          </p>

          <div className="evidence">
            {contribs.map((c) => (
              <div className="ev" key={c.feature}>
                <span className="ev-name">
                  {c.plain_name}
                  <span style={{ color: "var(--text-3)" }}>
                    {" "}
                    = {formatValue(c.value, c.feature)}
                  </span>
                </span>
                <span className="ev-val">
                  {c.direction === "raised" ? "+" : ""}
                  {c.shap_value.toFixed(3)} · {(c.share_of_evidence * 100).toFixed(0)}%
                </span>
                <span className="ev-track">
                  <motion.span
                    className={`ev-fill ${c.direction}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${(Math.abs(c.shap_value) / maxAbs) * 100}%` }}
                    transition={{ duration: 0.45, ease: [0.32, 0.72, 0, 1] }}
                    style={{ display: "block", height: "100%" }}
                  />
                </span>
              </div>
            ))}
          </div>

          <p className="note" style={{ marginTop: 10, display: "flex", gap: 6 }}>
            <Info size={12} strokeWidth={2.2} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              Red raised risk, green reduced it. Values are log-odds contributions that sum
              to the model output.
            </span>
          </p>
        </div>
      )}

      {record.explanation?.summary && (
        <div className="result-section">
          <div className="label" style={{ marginBottom: 8 }}>
            Analyst summary
          </div>
          <p className="narrative">{record.explanation.summary}</p>
          <p className="note" style={{ marginTop: 8 }}>
            Generated deterministically from the SHAP output
            <span className="mono"> ({record.explanation.generated_by})</span>.
          </p>
        </div>
      )}
    </motion.section>
  );
}
