"use client";

/**
 * The metrics strip.
 *
 * Sparklines and trend pills are computed from the audit-log window the
 * dashboard already holds. They are not decorative and not random — but they
 * are also deliberately restrained, for a reason worth stating:
 *
 *   A trend pill is only shown for RATE metrics (escalation, auto-block).
 *   Those have a large denominator per bucket, so the movement is real.
 *
 *   Count and value metrics (fraud detected, amount protected) are rare-event
 *   and heavy-tailed. Over a window this size a bucket holds a handful of
 *   fraud events, so a "-80%" pill would be reporting sampling noise as if it
 *   were a trend. They get a sparkline for shape and no percentage.
 *
 *   Volume gets neither: buckets are equal-sized by construction, so a volume
 *   sparkline would be a flat line that means nothing. It shows the decision
 *   mix across the window instead, which is real information.
 *
 * When a series has too few underlying events to be meaningful, it is omitted
 * rather than drawn.
 */

import { Activity, Ban, IndianRupee, ShieldAlert, Users } from "lucide-react";
import type { ReactNode } from "react";
import { Sparkline, Trend } from "./primitives";
import { inr, num, pct } from "@/lib/format";
import type { AuditRecord, Metrics } from "@/lib/types";

const BUCKETS = 12;
/** Below this many contributing events a series is noise, not shape. */
const MIN_EVENTS = 24;
/**
 * A rate trend needs a real denominator. Auto-blocks are ~2.6% of traffic, so
 * even a 1,200-record window holds only ~30 of them — roughly 2 per bucket,
 * where a single event swings the pill by triple digits. Requiring 100 events
 * means the escalation trend (~19% of traffic) shows and the auto-block trend
 * correctly stays hidden until there is enough volume to mean something.
 */
const MIN_EVENTS_FOR_TREND = 100;

function buckets(records: AuditRecord[]): AuditRecord[][] {
  if (records.length < BUCKETS * 8) return [];
  const asc = [...records].sort((a, b) => a.sequence - b.sequence);
  const size = Math.floor(asc.length / BUCKETS);
  return Array.from({ length: BUCKETS }, (_, i) => asc.slice(i * size, (i + 1) * size));
}

function series(bs: AuditRecord[][], reduce: (rows: AuditRecord[]) => number): number[] {
  return bs.map(reduce);
}

/** Change between the first and last third of a series, as a fraction. */
function trendOf(s: number[]): number | null {
  if (s.length < 6) return null;
  const k = Math.max(1, Math.floor(s.length / 3));
  const head = s.slice(0, k).reduce((a, b) => a + b, 0) / k;
  const tail = s.slice(-k).reduce((a, b) => a + b, 0) / k;
  if (head === 0) return null;
  return (tail - head) / head;
}

function Metric({
  icon,
  label,
  value,
  note,
  children,
  trend,
  goodWhenUp,
}: {
  icon: ReactNode;
  label: string;
  value: string;
  note: string;
  children?: ReactNode;
  trend?: number | null;
  goodWhenUp?: boolean;
}) {
  return (
    <div className="metric">
      <div className="metric-head">
        <span style={{ color: "var(--text-3)", display: "grid" }} aria-hidden="true">
          {icon}
        </span>
        <span className="label">{label}</span>
      </div>
      <div className="metric-value">
        <span>{value}</span>
        {trend !== undefined && <Trend delta={trend ?? null} goodWhenUp={goodWhenUp} />}
      </div>
      <div className="metric-note" title={note}>
        {note}
      </div>
      {children && <div className="metric-spark">{children}</div>}
    </div>
  );
}

/** Decision mix across the window — replaces a meaningless volume sparkline. */
function DecisionMix({ records }: { records: AuditRecord[] }) {
  const total = records.length || 1;
  const parts = [
    { key: "AUTO_ALLOW", color: "var(--success)", n: records.filter((r) => r.action === "AUTO_ALLOW").length },
    { key: "ESCALATE_TO_REVIEW", color: "var(--warning)", n: records.filter((r) => r.action === "ESCALATE_TO_REVIEW").length },
    { key: "AUTO_BLOCK", color: "var(--danger)", n: records.filter((r) => r.action === "AUTO_BLOCK").length },
  ];
  return (
    <div
      role="img"
      aria-label={parts.map((p) => `${p.key} ${((p.n / total) * 100).toFixed(1)}%`).join(", ")}
      style={{ display: "flex", gap: 2, height: 5, marginTop: 10 }}
    >
      {parts.map(
        (p) =>
          p.n > 0 && (
            <span
              key={p.key}
              title={`${p.key}: ${((p.n / total) * 100).toFixed(1)}%`}
              style={{
                width: `${(p.n / total) * 100}%`,
                background: p.color,
                borderRadius: 2,
                opacity: 0.75,
              }}
            />
          ),
      )}
    </div>
  );
}

export function MetricStrip({
  metrics,
  records,
}: {
  metrics: Metrics | null;
  records: AuditRecord[];
}) {
  if (!metrics) {
    return (
      <div className="metric-strip">
        {Array.from({ length: 5 }).map((_, i) => (
          <div className="metric" key={i}>
            <div className="skeleton" style={{ height: 11, width: "55%" }} />
            <div className="skeleton" style={{ height: 27, width: "70%", marginTop: 12 }} />
            <div className="skeleton" style={{ height: 11, width: "80%", marginTop: 10 }} />
          </div>
        ))}
      </div>
    );
  }

  const bs = buckets(records);

  const fraudSeries = series(bs, (r) => r.filter((x) => x.ground_truth_is_fraud === 1).length);
  const fraudEvents = fraudSeries.reduce((a, b) => a + b, 0);

  const protectedSeries = series(bs, (r) =>
    r
      .filter((x) => x.ground_truth_is_fraud === 1 && x.action !== "AUTO_ALLOW")
      .reduce((a, x) => a + x.amount_inr, 0),
  );

  const escSeries = series(
    bs,
    (r) => r.filter((x) => x.action === "ESCALATE_TO_REVIEW").length / Math.max(r.length, 1),
  );
  const blockSeries = series(
    bs,
    (r) => r.filter((x) => x.action === "AUTO_BLOCK").length / Math.max(r.length, 1),
  );

  const escEvents = records.filter((r) => r.action === "ESCALATE_TO_REVIEW").length;
  const blockEvents = records.filter((r) => r.action === "AUTO_BLOCK").length;

  const fraudRate = metrics.labelled_transactions
    ? metrics.fraud_caught / metrics.labelled_transactions
    : 0;

  const enoughFraud = fraudEvents >= MIN_EVENTS;

  return (
    <section className="metric-strip" aria-label="Key metrics">
      <Metric
        icon={<Activity size={13} strokeWidth={2.2} />}
        label="Transactions scored"
        value={num(metrics.transactions_scored)}
        note={`${num(metrics.labelled_transactions)} with known outcome`}
      >
        {records.length > 0 && <DecisionMix records={records} />}
      </Metric>

      <Metric
        icon={<ShieldAlert size={13} strokeWidth={2.2} />}
        label="Fraud detected"
        value={num(metrics.fraud_caught)}
        note={`${pct(fraudRate, 1)} of labelled · ${num(metrics.fraud_missed)} missed`}
      >
        {enoughFraud && (
          <Sparkline data={fraudSeries} color="var(--success)" ariaLabel="Fraud detected across window" />
        )}
      </Metric>

      <Metric
        icon={<IndianRupee size={13} strokeWidth={2.2} />}
        label="Amount protected"
        value={inr(metrics.money_saved_vs_baseline_inr)}
        note={`vs ${inr(metrics.naive_baseline_cost_inr)} naive baseline cost`}
      >
        {enoughFraud && (
          <Sparkline
            data={protectedSeries}
            color="var(--success)"
            ariaLabel="Amount protected across window"
          />
        )}
      </Metric>

      <Metric
        icon={<Users size={13} strokeWidth={2.2} />}
        label="Escalation rate"
        value={pct(metrics.escalation_rate)}
        note={`${num(metrics.actions.ESCALATE_TO_REVIEW)} sent to human review`}
        trend={escEvents >= MIN_EVENTS_FOR_TREND ? trendOf(escSeries) : null}
        goodWhenUp={false}
      >
        {bs.length > 0 && (
          <Sparkline data={escSeries} color="var(--warning)" ariaLabel="Escalation rate across window" />
        )}
      </Metric>

      <Metric
        icon={<Ban size={13} strokeWidth={2.2} />}
        label="Auto-block rate"
        value={pct(metrics.auto_block_rate)}
        note={`${num(metrics.actions.AUTO_BLOCK)} blocked without a human`}
        trend={blockEvents >= MIN_EVENTS_FOR_TREND ? trendOf(blockSeries) : null}
        goodWhenUp={false}
      >
        {bs.length > 0 && (
          <Sparkline data={blockSeries} color="var(--danger)" ariaLabel="Auto-block rate across window" />
        )}
      </Metric>
    </section>
  );
}
