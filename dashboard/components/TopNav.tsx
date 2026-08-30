"use client";

import { Bell, ShieldCheck } from "lucide-react";
import type { Health } from "@/lib/types";

export const VIEWS = [
  "Overview",
  "Transactions",
  "Rules",
  "Models",
  "Audit Logs",
] as const;
export type ViewName = (typeof VIEWS)[number];

export function TopNav({
  view,
  onView,
  health,
  unread,
  onBell,
}: {
  view: ViewName;
  onView: (v: ViewName) => void;
  health: Health | null;
  unread: number;
  onBell: () => void;
}) {
  return (
    <nav className="topnav" aria-label="Primary">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true">
          <ShieldCheck size={15} strokeWidth={2.4} />
        </span>
        <span className="brand-text">
          <span className="brand-name">Fraud Risk Manager</span>
          <span className="brand-sub">Real-time transaction intelligence</span>
        </span>
      </div>

      <span className="nav-divider" aria-hidden="true" />

      <div className="nav-links" role="tablist" aria-label="Sections">
        {VIEWS.map((v) => (
          <button
            key={v}
            role="tab"
            className="nav-link"
            aria-current={v === view ? "page" : undefined}
            aria-selected={v === view}
            onClick={() => onView(v)}
          >
            {v}
          </button>
        ))}
      </div>

      <div className="nav-right">
        {/* Reflects the real /health response, not a decorative dot. */}
        <span
          className="status-line"
          title={
            health
              ? `API ${health.status} · pipeline v${health.pipeline_version}`
              : "API unreachable"
          }
        >
          <span className={`pulse ${health ? "ok" : "bad"}`} aria-hidden="true" />
          <span style={{ fontSize: 12 }}>{health ? "API" : "Offline"}</span>
        </span>

        <select
          className="env-select"
          aria-label="Environment"
          defaultValue="Production"
          onChange={(e) => e.preventDefault()}
        >
          <option>Production</option>
        </select>

        <button
          className={`icon-btn${unread > 0 ? " has-dot" : ""}`}
          aria-label={
            unread > 0
              ? `${unread} transactions need review — open Transactions`
              : "No transactions awaiting review"
          }
          onClick={onBell}
        >
          <Bell size={15} strokeWidth={2} />
        </button>

        <button className="avatar" aria-label="Signed in as fraud analyst" title="Fraud analyst">
          FA
        </button>
      </div>
    </nav>
  );
}
