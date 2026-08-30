"use client";

/**
 * Fraud Risk Manager — operations dashboard.
 *
 * Single source of truth is the FastAPI service. There is no mock data: if the
 * API is unreachable the page says so rather than rendering stale numbers.
 * Polling is paused while a drawer is open so the view cannot shift underneath
 * an analyst who is reading a decision.
 */

import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  ExternalLink,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { DecisionTraceDrawer } from "@/components/DecisionTrace";
import { MetricStrip } from "@/components/MetricStrip";
import { RiskEvaluationForm } from "@/components/RiskEvaluationForm";
import { RiskResult } from "@/components/RiskResult";
import { SectionHeader, StatusIndicator } from "@/components/primitives";
import { TopNav, type ViewName } from "@/components/TopNav";
import { TransactionFilter, TransactionTable } from "@/components/TransactionTable";
import {
  AuditLogsView,
  ModelsView,
  RulesView,
} from "@/components/views/PolicyModelsAudit";
import { API, getAuditLog, getHealth, getMetrics } from "@/lib/api";
import { relativeTime } from "@/lib/format";
import type { AuditRecord, Decision, Health, Metrics } from "@/lib/types";

const POLL_MS = 2500;
const FEED_LIMIT = 60;
const WINDOW_LIMIT = 1200; // wide enough that the sparkline buckets are not noise

export default function Page() {
  const [view, setView] = useState<ViewName>("Overview");
  const [health, setHealth] = useState<Health | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [records, setRecords] = useState<AuditRecord[]>([]);
  const [selected, setSelected] = useState<AuditRecord | null>(null);
  const [traced, setTraced] = useState<AuditRecord | null>(null);
  const [filter, setFilter] = useState<Decision | "ALL">("ALL");
  const [err, setErr] = useState<string | null>(null);
  const [lastSync, setLastSync] = useState<string | null>(null);

  // Kept in a ref so the polling effect never needs to re-subscribe.
  const pausedRef = useRef(false);
  pausedRef.current = traced !== null;

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const [h, m, a] = await Promise.all([
        getHealth(signal),
        getMetrics(signal),
        getAuditLog({ limit: WINDOW_LIMIT }, signal),
      ]);
      setHealth(h);
      setMetrics(m);
      setRecords([...a.records].reverse()); // newest first
      setLastSync(new Date().toISOString());
      setErr(null);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setHealth(null);
      setErr(
        `Cannot reach the API at ${API}. Start it from the repo root with: uvicorn api:app --port 8000`,
      );
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void refresh(ctrl.signal);
    const id = setInterval(() => {
      if (!pausedRef.current) void refresh();
    }, POLL_MS);
    return () => {
      clearInterval(id);
      ctrl.abort();
    };
  }, [refresh]);

  const filtered = useMemo(
    () => (filter === "ALL" ? records : records.filter((r) => r.action === filter)),
    [records, filter],
  );
  const feed = useMemo(() => filtered.slice(0, FEED_LIMIT), [filtered]);

  const reviewCount = metrics?.actions.ESCALATE_TO_REVIEW ?? 0;

  const onScored = useCallback((r: AuditRecord) => {
    setSelected(r);
    void refresh();
  }, [refresh]);

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to main content
      </a>

      <TopNav
        view={view}
        onView={setView}
        health={health}
        unread={reviewCount}
        onBell={() => {
          setView("Transactions");
          setFilter("ESCALATE_TO_REVIEW");
        }}
      />

      <main className="page" id="main">
        <header className="page-head">
          <div>
            <h1 className="page-title">
              {view === "Overview" ? "Fraud Overview" : view}
            </h1>
            <p className="page-sub">
              {view === "Overview" &&
                "Real-time monitoring and automated transaction risk decisions"}
              {view === "Transactions" && "Every decision the system has made, newest first"}
              {view === "Rules" && "The active policy governing autonomous action"}
              {view === "Models" && "Detector and verifier performance on held-out data"}
              {view === "Audit Logs" && "Append-only, hash-chained decision records"}
            </p>
          </div>

          <StatusIndicator
            ok={!!health}
            label={health ? "Systems operational" : "API unreachable"}
            detail={
              health
                ? `Updated ${relativeTime(lastSync ?? undefined)}`
                : "Retrying every 2.5s"
            }
          />
        </header>

        {err && (
          <div className="alert" role="alert">
            <AlertTriangle size={15} strokeWidth={2.3} />
            <span>{err}</span>
          </div>
        )}

        {/* Keyed on `view` so switching remounts and replays the enter
            animation. Deliberately NOT wrapped in AnimatePresence mode="wait":
            that gates the incoming view on the outgoing one's exit, and a
            nested AnimatePresence inside the outgoing view can stall it — the
            symptom was the heading changing while the body stayed behind. */}
        <motion.div
          key={view}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.18, ease: [0.32, 0.72, 0, 1] }}
        >
            {view === "Overview" && (
              <>
                <MetricStrip metrics={metrics} records={records} />

                <div className="layout">
                  <section className="panel">
                    <SectionHeader
                      icon={<Activity size={14} strokeWidth={2.2} />}
                      title="Live transactions"
                      subtitle="Streaming real-time fraud decisions"
                      actions={
                        <>
                          <span className="status-line" style={{ marginRight: 4 }}>
                            <span className="pulse ok" aria-hidden="true" />
                            <span style={{ fontSize: 12 }}>Live</span>
                          </span>
                          <TransactionFilter value={filter} onChange={setFilter} />
                          <button
                            className="btn btn-quiet btn-sm"
                            onClick={() => setView("Transactions")}
                          >
                            View all
                            <ExternalLink size={12} strokeWidth={2.2} />
                          </button>
                        </>
                      }
                    />
                    <div className="panel-body flush">
                      <TransactionTable
                        records={feed}
                        selectedId={selected?.record_hash ?? null}
                        onSelect={setSelected}
                        emptyHint="No decisions yet. Score a transaction, or replay held-out traffic with python -m src.pipeline."
                      />
                    </div>
                  </section>

                  <div style={{ display: "grid", gap: 16 }}>
                    <section className="panel">
                      <SectionHeader
                        icon={<ScanSearch size={14} strokeWidth={2.2} />}
                        title="Risk evaluation"
                        subtitle="Evaluate a transaction using dual-model fraud analysis"
                      />
                      <RiskEvaluationForm
                        onResult={onScored}
                        onError={setErr}
                        amountToInr={health?.amount_to_inr ?? 1}
                      />
                    </section>

                    {selected && (
                      <RiskResult
                        key={selected.record_hash}
                        record={selected}
                        onOpenTrace={setTraced}
                      />
                    )}
                  </div>
                </div>
              </>
            )}

            {view === "Transactions" && (
              <div className="layout">
                <section className="panel">
                  <SectionHeader
                    icon={<Activity size={14} strokeWidth={2.2} />}
                    title="All transactions"
                    subtitle={`${filtered.length} records in the current window`}
                    actions={
                      <>
                        <TransactionFilter value={filter} onChange={setFilter} />
                        <button
                          className="btn btn-quiet btn-sm"
                          onClick={() => void refresh()}
                          aria-label="Refresh transactions"
                        >
                          <RefreshCw size={13} strokeWidth={2.2} />
                        </button>
                      </>
                    }
                  />
                  <div className="panel-body flush">
                    <TransactionTable
                      records={filtered}
                      selectedId={selected?.record_hash ?? null}
                      onSelect={setSelected}
                      maxHeight={680}
                    />
                  </div>
                </section>

                <div>
                  {selected ? (
                    <RiskResult record={selected} onOpenTrace={setTraced} />
                  ) : (
                    <section className="panel">
                      <div className="empty">
                        Select a transaction to inspect its risk analysis.
                      </div>
                    </section>
                  )}
                </div>
              </div>
            )}

            {view === "Rules" && <RulesView health={health} metrics={metrics} />}
            {view === "Models" && <ModelsView metrics={metrics} />}
            {view === "Audit Logs" && (
              <AuditLogsView records={records} onSelect={setTraced} />
            )}
        </motion.div>

        <footer
          style={{
            marginTop: 28,
            paddingTop: 16,
            borderTop: "1px solid var(--border)",
            display: "flex",
            gap: 10,
            alignItems: "flex-start",
          }}
        >
          <ShieldCheck size={14} strokeWidth={2.2} style={{ color: "var(--text-3)", flexShrink: 0, marginTop: 2 }} />
          <p className="note" style={{ maxWidth: 900 }}>
            <strong style={{ color: "var(--text-2)" }}>Defense-only.</strong> This system
            detects, verifies and responds to payment fraud. Every autonomous action requires
            two independently-trained models to agree; disagreement always routes to a human,
            and every decision is written to a hash-chained append-only audit log before it is
            returned.
          </p>
        </footer>
      </main>

      <DecisionTraceDrawer record={traced} onClose={() => setTraced(null)} />
    </div>
  );
}
