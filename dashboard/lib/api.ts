/** Thin typed wrapper over the FastAPI service. No data is synthesised here. */
import type {
  AuditLogResponse, ChainVerification, Decision, Health, Metrics,
  AuditRecord, SampleTransactionResponse, TransactionInput,
} from "./types";

export const API =
  process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API}${path}`, { signal, cache: "no-store" });
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json() as Promise<T>;
}

export const getHealth = (s?: AbortSignal) => get<Health>("/health", s);
export const getMetrics = (s?: AbortSignal) => get<Metrics>("/metrics", s);
export const verifyChain = (s?: AbortSignal) =>
  get<ChainVerification>("/audit-log/verify", s);

export function getAuditLog(
  opts: { limit?: number; action?: Decision | "ALL" } = {},
  signal?: AbortSignal,
) {
  const q = new URLSearchParams();
  q.set("limit", String(opts.limit ?? 60));
  if (opts.action && opts.action !== "ALL") q.set("action", opts.action);
  return get<AuditLogResponse>(`/audit-log?${q}`, signal);
}

export function getSample(kind: "random" | "risky" | "safe", signal?: AbortSignal) {
  return get<SampleTransactionResponse>(`/sample-transaction?kind=${kind}`, signal);
}

export async function scoreTransaction(txn: TransactionInput): Promise<AuditRecord> {
  const res = await fetch(`${API}/score`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(txn),
  });
  if (!res.ok) throw new Error((await res.text()).slice(0, 300));
  return res.json() as Promise<AuditRecord>;
}

export const chartUrl = (file: string) => `${API}/charts/${file}`;
