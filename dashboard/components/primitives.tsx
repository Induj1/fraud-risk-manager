"use client";

/** Shared presentational primitives. No data fetching, no business logic. */

import { motion } from "framer-motion";
import {
  Ban,
  CheckCircle2,
  AlertTriangle,
  Minus,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import type { ReactNode } from "react";
import type { Decision } from "@/lib/types";

/* ------------------------------------------------------------ decision maps */

export const DECISION_LABEL: Record<Decision, string> = {
  AUTO_BLOCK: "BLOCK",
  ESCALATE_TO_REVIEW: "REVIEW",
  AUTO_ALLOW: "ALLOW",
};

export const DECISION_CLASS: Record<Decision, "allow" | "review" | "block"> = {
  AUTO_BLOCK: "block",
  ESCALATE_TO_REVIEW: "review",
  AUTO_ALLOW: "allow",
};

export const DECISION_COLOR: Record<Decision, string> = {
  AUTO_BLOCK: "var(--danger)",
  ESCALATE_TO_REVIEW: "var(--warning)",
  AUTO_ALLOW: "var(--success)",
};

/** Short rationale shown under the transaction id in dense tables. */
export function riskPhrase(d: Decision, agree: boolean): string {
  if (d === "AUTO_BLOCK") return "High risk · models agree";
  if (d === "AUTO_ALLOW") return "Low risk · models agree";
  return agree ? "Flagged for review" : "Model disagreement";
}

/* ---------------------------------------------------------- DecisionBadge */

/**
 * Status is carried by an icon AND text, never by colour alone — colour is
 * reinforcement, so the badge still reads for colour-blind users and in
 * grayscale print.
 */
export function DecisionBadge({
  decision,
  size = "sm",
}: {
  decision: Decision;
  size?: "sm" | "lg";
}) {
  const cls = DECISION_CLASS[decision];
  const px = size === "lg" ? 13 : 11;
  const Icon =
    decision === "AUTO_BLOCK" ? Ban : decision === "AUTO_ALLOW" ? CheckCircle2 : AlertTriangle;
  return (
    <span className={`badge ${cls}${size === "lg" ? " lg" : ""}`}>
      <span className="glyph" aria-hidden="true">
        <Icon size={px} strokeWidth={2.4} />
      </span>
      {DECISION_LABEL[decision]}
    </span>
  );
}

/* --------------------------------------------------------- StatusIndicator */

export function StatusIndicator({
  ok,
  label,
  detail,
}: {
  ok: boolean;
  label: string;
  detail?: string;
}) {
  return (
    <div className="status-line">
      <span className={`pulse ${ok ? "ok" : "bad"}`} aria-hidden="true" />
      <span style={{ color: "var(--text)" }}>{label}</span>
      {detail && (
        <>
          <span className="divider" aria-hidden="true">
            ·
          </span>
          <span>{detail}</span>
        </>
      )}
    </div>
  );
}

/* ------------------------------------------------------------ SectionHeader */

export function SectionHeader({
  icon,
  title,
  subtitle,
  actions,
}: {
  icon?: ReactNode;
  title: string;
  subtitle?: string;
  actions?: ReactNode;
}) {
  return (
    <header className="panel-head">
      <div className="panel-head-text">
        <h2 className="panel-title">
          {icon}
          {title}
        </h2>
        {subtitle && <p className="panel-sub">{subtitle}</p>}
      </div>
      {actions && <div className="panel-actions">{actions}</div>}
    </header>
  );
}

/* ---------------------------------------------------------------- Sparkline

   Renders a real series. There is no synthetic smoothing or padding: if the
   caller has 4 points, 4 points are drawn.                                   */

export function Sparkline({
  data,
  color = "var(--accent)",
  height = 26,
  ariaLabel,
}: {
  data: number[];
  color?: string;
  height?: number;
  ariaLabel: string;
}) {
  if (data.length < 2) return <div style={{ height }} aria-hidden="true" />;

  const w = 100;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const span = max - min || 1;
  const step = w / (data.length - 1);

  const pts = data.map((v, i) => [i * step, height - ((v - min) / span) * (height - 3) - 1.5]);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
  const area = `${line} L${w},${height} L0,${height} Z`;
  const gid = `sg-${ariaLabel.replace(/\W/g, "")}`;

  return (
    <svg
      viewBox={`0 0 ${w} ${height}`}
      preserveAspectRatio="none"
      width="100%"
      height={height}
      role="img"
      aria-label={ariaLabel}
    >
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.26" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${gid})`} />
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        strokeLinejoin="round"
        strokeLinecap="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

/* ---------------------------------------------------------------- Trend pill

   `delta` is a fraction (0.08 = +8%). `goodWhenUp` flips the colour semantics:
   more fraud caught is good, a rising escalation rate is not.                */

export function Trend({
  delta,
  goodWhenUp = true,
}: {
  delta: number | null;
  goodWhenUp?: boolean;
}) {
  if (delta === null || !Number.isFinite(delta)) return null;
  const flat = Math.abs(delta) < 0.005;
  const up = delta > 0;
  const good = goodWhenUp ? up : !up;
  const cls = flat ? "flat" : good ? "up" : "down";
  const Icon = flat ? Minus : up ? TrendingUp : TrendingDown;
  return (
    <span className={`trend ${cls}`} title="Change across the sampled window">
      <Icon size={11} strokeWidth={2.6} aria-hidden="true" />
      {flat ? "0%" : `${up ? "+" : ""}${(delta * 100).toFixed(0)}%`}
    </span>
  );
}

/* -------------------------------------------------------------- RiskMeter */

export function RiskScoreMeter({
  score,
  threshold,
  decision,
  animate = true,
}: {
  /** 0..1 detector probability */
  score: number;
  /** 0..1 deployed decision threshold */
  threshold: number;
  decision: Decision;
  animate?: boolean;
}) {
  const pctScore = Math.round(score * 100);
  const color = DECISION_COLOR[decision];

  return (
    <div>
      <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", gap: 12 }}>
        <div>
          <div className="label" style={{ marginBottom: 6 }}>
            Risk score
          </div>
          <div className="meter-value">
            <span className="meter-num" style={{ color }}>
              {pctScore}
            </span>
            <span className="meter-den">/ 100</span>
          </div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div className="label" style={{ marginBottom: 6 }}>
            Threshold
          </div>
          <div className="mono" style={{ fontSize: 13, color: "var(--text-2)" }}>
            {(threshold * 100).toFixed(1)}
          </div>
        </div>
      </div>

      <div className="meter-track">
        <motion.div
          className="meter-fill"
          style={{ background: color }}
          initial={animate ? { width: 0 } : false}
          animate={{ width: `${Math.min(100, Math.max(0, pctScore))}%` }}
          transition={{ duration: 0.55, ease: [0.32, 0.72, 0, 1] }}
        />
        <div
          className="meter-thresh"
          style={{ left: `${Math.min(100, threshold * 100)}%` }}
          title={`Decision threshold ${(threshold * 100).toFixed(1)}`}
          aria-hidden="true"
        />
      </div>
      <div className="meter-scale">
        <span>0</span>
        <span>
          {score >= threshold ? "above" : "below"} threshold
        </span>
        <span>100</span>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------- ModelScore */

export function ModelScore({
  name,
  icon,
  score,
  verdict,
  flagged,
}: {
  name: string;
  icon: ReactNode;
  /** 0..1 */
  score: number;
  verdict: string;
  flagged: boolean;
}) {
  return (
    <div className="model-card">
      <div className="model-name">
        {icon}
        {name}
      </div>
      <div className="model-val" style={{ color: flagged ? "var(--danger)" : "var(--text)" }}>
        {(score * 100).toFixed(1)}%
      </div>
      <div className="model-verdict" style={{ color: flagged ? "var(--danger)" : "var(--text-3)" }}>
        {verdict}
      </div>
    </div>
  );
}
