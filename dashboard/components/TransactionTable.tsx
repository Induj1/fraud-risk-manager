"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Filter, ListFilter } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { DecisionBadge, riskPhrase } from "./primitives";
import { inr, relativeTime } from "@/lib/format";
import type { AuditRecord, Decision } from "@/lib/types";

const FILTERS: { key: Decision | "ALL"; label: string }[] = [
  { key: "ALL", label: "All" },
  { key: "AUTO_BLOCK", label: "Block" },
  { key: "ESCALATE_TO_REVIEW", label: "Review" },
  { key: "AUTO_ALLOW", label: "Allow" },
];

export function TransactionFilter({
  value,
  onChange,
}: {
  value: Decision | "ALL";
  onChange: (v: Decision | "ALL") => void;
}) {
  return (
    <div className="seg" role="group" aria-label="Filter by decision">
      {FILTERS.map((f) => (
        <button
          key={f.key}
          aria-pressed={value === f.key}
          onClick={() => onChange(f.key)}
        >
          {f.label}
        </button>
      ))}
    </div>
  );
}

export function TransactionRow({
  record,
  selected,
  isNew,
  now,
  onSelect,
}: {
  record: AuditRecord;
  selected: boolean;
  isNew: boolean;
  now: number;
  onSelect: (r: AuditRecord) => void;
}) {
  const { models: m } = record;
  return (
    <motion.tr
      layout="position"
      initial={isNew ? { opacity: 0, y: -6 } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22, ease: [0.32, 0.72, 0, 1] }}
      className={isNew ? "row-new" : undefined}
      aria-selected={selected}
      tabIndex={0}
      onClick={() => onSelect(record)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect(record);
        }
      }}
    >
      <td>
        <DecisionBadge decision={record.action} />
      </td>
      <td>
        <div className="txn-id">#{record.transaction_id}</div>
        <div className="txn-meta">{riskPhrase(record.action, m.models_agree)}</div>
      </td>
      <td className="td-num">
        <div className="mono" style={{ fontSize: 12.5 }}>
          {(m.detector_score * 100).toFixed(1)}
        </div>
        <div className="txn-meta">v {(m.verifier_anomaly_score * 100).toFixed(0)}</div>
      </td>
      <td className="td-num" style={{ fontWeight: 550 }}>
        {inr(record.amount_inr, 2)}
      </td>
      <td className="td-num" style={{ color: "var(--text-3)", fontSize: 12 }}>
        {relativeTime(record.decided_at, now)}
      </td>
    </motion.tr>
  );
}

export function TransactionTable({
  records,
  selectedId,
  onSelect,
  maxHeight = 560,
  emptyHint,
}: {
  records: AuditRecord[];
  /** record_hash of the selected row, or null. */
  selectedId: string | null;
  onSelect: (r: AuditRecord) => void;
  maxHeight?: number;
  emptyHint?: string;
}) {
  // Ticks once a second so "2s ago" stays truthful without re-fetching.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  // Track which records we have already rendered, so only genuinely new rows
  // animate in — without this every poll would re-flash the whole table.
  // Keyed on record_hash rather than sequence: the hash chain guarantees
  // uniqueness, whereas a sequence can repeat if the log is written by more
  // than one process.
  const seen = useRef<Set<string>>(new Set());
  const firstRender = useRef(true);
  const newIds = new Set<string>();
  for (const r of records) {
    if (!seen.current.has(r.record_hash)) {
      if (!firstRender.current) newIds.add(r.record_hash);
      seen.current.add(r.record_hash);
    }
  }
  useEffect(() => {
    firstRender.current = false;
  }, []);

  if (records.length === 0) {
    return (
      <div className="empty">
        {emptyHint ?? "No transactions match this filter."}
      </div>
    );
  }

  return (
    <div className="tbl-wrap" style={{ maxHeight, overflowY: "auto" }}>
      <table className="tbl">
        <caption className="sr-only">
          Recent fraud decisions. Select a row to view its full risk analysis.
        </caption>
        <thead>
          <tr>
            <th scope="col">Decision</th>
            <th scope="col">Transaction</th>
            <th scope="col" style={{ textAlign: "right" }}>
              Risk
            </th>
            <th scope="col" style={{ textAlign: "right" }}>
              Amount
            </th>
            <th scope="col" style={{ textAlign: "right" }}>
              Time
            </th>
          </tr>
        </thead>
        <tbody>
          <AnimatePresence initial={false}>
            {records.map((r) => (
              <TransactionRow
                key={r.record_hash}
                record={r}
                selected={selectedId === r.record_hash}
                isNew={newIds.has(r.record_hash)}
                now={now}
                onSelect={onSelect}
              />
            ))}
          </AnimatePresence>
        </tbody>
      </table>
    </div>
  );
}

export { Filter, ListFilter };
