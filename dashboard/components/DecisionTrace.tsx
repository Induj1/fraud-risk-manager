"use client";

/**
 * Decision trace drawer — the audit view for a single transaction.
 *
 * Stage timings come from `stage_timings_ms` on the audit record, which the
 * pipeline measures with a perf counter at each stage. Where a record predates
 * that instrumentation, the timing line is omitted rather than estimated, and
 * the trace says so. Nothing on this timeline is illustrative.
 */

import { AnimatePresence, motion } from "framer-motion";
import {
  Binoculars,
  Brain,
  CheckCircle2,
  Gavel,
  Inbox,
  Link2,
  Layers,
  X,
} from "lucide-react";
import { useEffect, useRef } from "react";
import { DECISION_CLASS, DECISION_LABEL, DecisionBadge } from "./primitives";
import { clockTime, inr, ms } from "@/lib/format";
import type { AuditRecord } from "@/lib/types";

function TimelineItem({
  icon,
  tone,
  time,
  title,
  detail,
}: {
  icon: React.ReactNode;
  tone?: string;
  time: string;
  title: string;
  detail?: React.ReactNode;
}) {
  return (
    <li className="tl-item">
      <span className={`tl-dot ${tone ?? ""}`} aria-hidden="true">
        {icon}
      </span>
      <div className="tl-time">{time}</div>
      <div className="tl-title">{title}</div>
      {detail && <div className="tl-detail">{detail}</div>}
    </li>
  );
}

export function AuditTimeline({ record }: { record: AuditRecord }) {
  const t = record.stage_timings_ms;
  const m = record.models;
  const received = record.received_at ?? record.decided_at;
  const cls = DECISION_CLASS[record.action];

  return (
    <ol className="timeline" style={{ listStyle: "none", margin: 0, padding: "0 0 0 26px" }}>
      <TimelineItem
        icon={<Inbox size={9} strokeWidth={2.6} />}
        time={clockTime(received)}
        title="Transaction received"
        detail={
          <>
            #{record.transaction_id} · {inr(record.amount_inr, 2)}
          </>
        }
      />
      <TimelineItem
        icon={<Layers size={9} strokeWidth={2.6} />}
        time={t ? `+${ms(t.features_ms)}` : "—"}
        title="Features engineered"
        detail="Encoders fitted on the training slice, applied unchanged at serving time."
      />
      <TimelineItem
        icon={<Brain size={9} strokeWidth={2.6} />}
        tone={m.detector_flags_high_risk ? "block" : "accent"}
        time={t ? `+${ms(t.detector_ms)}` : "—"}
        title={`Detector evaluated · ${m.detector_score.toFixed(4)}`}
        detail={
          <>
            {m.detector_flags_high_risk ? "Above" : "Below"} threshold{" "}
            {m.detector_threshold.toFixed(4)} — {m.detector_flags_high_risk
              ? "matches known fraud patterns"
              : "no known fraud pattern matched"}
          </>
        }
      />
      <TimelineItem
        icon={<Binoculars size={9} strokeWidth={2.6} />}
        tone={m.verifier_flags_anomalous ? "block" : "accent"}
        time={t ? `+${ms(t.verifier_ms)}` : "—"}
        title={`Verifier evaluated · ${m.verifier_anomaly_score.toFixed(4)}`}
        detail={
          m.verifier_flags_anomalous
            ? "Structurally anomalous versus normal traffic"
            : "Structurally ordinary versus normal traffic"
        }
      />
      <TimelineItem
        icon={<Gavel size={9} strokeWidth={2.6} />}
        tone={cls}
        time={t ? `+${ms(t.explain_ms)}` : "—"}
        title={`Decision generated · ${DECISION_LABEL[record.action]}`}
        detail={
          m.models_agree
            ? "Both models agreed — autonomous action permitted."
            : "Models disagreed — autonomous action withheld, routed to human review."
        }
      />
      <TimelineItem
        icon={<CheckCircle2 size={9} strokeWidth={2.6} />}
        tone={cls}
        time={clockTime(record.decided_at)}
        title="Action executed and logged"
        detail={
          <>
            Written to the append-only audit log as sequence #{record.sequence}
            {t && <> · {ms(t.total_ms)} end to end</>}
          </>
        }
      />
    </ol>
  );
}

export function DecisionTraceDrawer({
  record,
  onClose,
}: {
  record: AuditRecord | null;
  onClose: () => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);

  // Focus management + escape-to-close: a drawer that traps a keyboard user is
  // an accessibility bug, not a detail.
  useEffect(() => {
    if (!record) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [record, onClose]);

  return (
    <AnimatePresence>
      {record && (
        <>
          <motion.div
            className="scrim"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={onClose}
          />
          <motion.aside
            className="drawer"
            role="dialog"
            aria-modal="true"
            aria-label={`Decision trace for transaction ${record.transaction_id}`}
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ duration: 0.3, ease: [0.32, 0.72, 0, 1] }}
          >
            <header className="drawer-head">
              <div style={{ minWidth: 0 }}>
                <h2 className="panel-title">Decision trace</h2>
                <p className="panel-sub">
                  #{record.transaction_id} · sequence {record.sequence}
                </p>
              </div>
              <div className="panel-actions">
                <DecisionBadge decision={record.action} />
                <button
                  ref={closeRef}
                  className="icon-btn"
                  onClick={onClose}
                  aria-label="Close decision trace"
                >
                  <X size={15} strokeWidth={2.2} />
                </button>
              </div>
            </header>

            <div className="drawer-body">
              <AuditTimeline record={record} />

              {record.stage_timings_ms?.basis === "batch_mean" && (
                <p className="note" style={{ marginTop: 16 }}>
                  Stage durations are the per-transaction mean of a batch replay of{" "}
                  {record.stage_timings_ms.batch_size.toLocaleString("en-IN")} rows.
                  Transactions scored individually through the API record exact timings.
                </p>
              )}
              {!record.stage_timings_ms && (
                <p className="note" style={{ marginTop: 16 }}>
                  This record predates stage-timing instrumentation, so per-stage durations
                  are unavailable. They are omitted rather than estimated.
                </p>
              )}

              <section style={{ marginTop: 24 }}>
                <div className="label" style={{ marginBottom: 10 }}>
                  Integrity
                </div>
                <dl className="kv">
                  <dt>Pipeline</dt>
                  <dd className="mono">v{record.pipeline_version}</dd>
                  <dt>Model trained</dt>
                  <dd className="mono">{record.model_trained_at}</dd>
                  {record.ground_truth_is_fraud !== undefined && (
                    <>
                      <dt>Known outcome</dt>
                      <dd
                        style={{
                          color: record.ground_truth_is_fraud
                            ? "var(--danger)"
                            : "var(--success)",
                        }}
                      >
                        {record.ground_truth_is_fraud ? "Fraud" : "Legitimate"}
                      </dd>
                    </>
                  )}
                </dl>

                <div style={{ marginTop: 14 }}>
                  <div
                    className="note"
                    style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 5 }}
                  >
                    <Link2 size={12} strokeWidth={2.2} />
                    Hash chain
                  </div>
                  <div className="hash">
                    <span style={{ color: "var(--text-3)" }}>prev </span>
                    {record.prev_hash}
                  </div>
                  <div className="hash" style={{ marginTop: 4 }}>
                    <span style={{ color: "var(--accent)" }}>this </span>
                    {record.record_hash}
                  </div>
                  <p className="note" style={{ marginTop: 8 }}>
                    Each record commits to the SHA-256 of the one before it. Editing any past
                    decision breaks every hash after it. Tamper-evident, not tamper-proof.
                  </p>
                </div>
              </section>

              {record.explanation && (
                <section style={{ marginTop: 24 }}>
                  <div className="label" style={{ marginBottom: 10 }}>
                    Model reasoning
                  </div>
                  <p className="narrative">{record.explanation.summary}</p>
                  <dl className="kv" style={{ marginTop: 12 }}>
                    <dt>Base log-odds</dt>
                    <dd className="mono">{record.explanation.base_log_odds.toFixed(4)}</dd>
                    <dt>Output log-odds</dt>
                    <dd className="mono">{record.explanation.output_log_odds.toFixed(4)}</dd>
                  </dl>
                </section>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
