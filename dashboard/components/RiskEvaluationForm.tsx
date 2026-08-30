"use client";

import { motion } from "framer-motion";
import { CreditCard, Loader2, MonitorSmartphone, ScanSearch, UserRound } from "lucide-react";
import { useState } from "react";
import { getSample, scoreTransaction } from "@/lib/api";
import type { AuditRecord, TransactionInput } from "@/lib/types";

/** Fields the form edits. Values are strings while editing, coerced on submit. */
type FormState = {
  TransactionAmt: string;
  ProductCD: string;
  card6: string;
  P_emaildomain: string;
  R_emaildomain: string;
  D1: string;
  DeviceType: string;
  DeviceInfo: string;
  C1: string;
};

const INITIAL: FormState = {
  TransactionAmt: "12500",
  ProductCD: "C",
  card6: "credit",
  P_emaildomain: "temp-mail.org",
  R_emaildomain: "mail.ru",
  D1: "4",
  DeviceType: "mobile",
  DeviceInfo: "rv:48.0",
  C1: "12",
};

/** Numeric fields must go over the wire as numbers, not strings. */
const NUMERIC = new Set(["TransactionAmt", "D1", "C1", "addr1", "C13"]);

function toPayload(f: FormState): TransactionInput {
  const out: Record<string, string | number> = {};
  for (const [k, v] of Object.entries(f)) {
    if (v === "" || v === null) continue;
    out[k] = NUMERIC.has(k) ? Number(v) : v;
  }
  return out as unknown as TransactionInput;
}

function Section({
  icon,
  title,
  children,
}: {
  icon: React.ReactNode;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <fieldset className="form-section" style={{ border: 0, margin: 0, padding: 0 }}>
      <legend className="sr-only">{title}</legend>
      <div className="form-section-head" aria-hidden="true">
        <span style={{ color: "var(--text-3)", display: "grid" }}>{icon}</span>
        <span className="label">{title}</span>
      </div>
      <div className="grid-2">{children}</div>
    </fieldset>
  );
}

export function RiskEvaluationForm({
  onResult,
  onError,
}: {
  onResult: (r: AuditRecord) => void;
  onError: (msg: string | null) => void;
}) {
  const [form, setForm] = useState<FormState>(INITIAL);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState<"risky" | "safe" | null>(null);

  const set = (k: keyof FormState) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((f) => ({ ...f, [k]: e.target.value }));

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    onError(null);
    try {
      onResult(await scoreTransaction(toPayload(form)));
    } catch (err) {
      onError(`Scoring failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  /** Pulls a real held-out transaction from the API and fills the form. */
  async function loadSample(kind: "risky" | "safe") {
    setLoading(kind);
    onError(null);
    try {
      const { transaction: t } = await getSample(kind);
      setForm((f) => {
        const next = { ...f };
        (Object.keys(next) as (keyof FormState)[]).forEach((k) => {
          if (t[k] !== undefined && t[k] !== null) {
            next[k] =
              k === "TransactionAmt"
                ? String(Math.round(Number(t[k]) * 100) / 100)
                : String(t[k]);
          }
        });
        return next;
      });
    } catch {
      onError("Could not load a sample transaction from the API.");
    } finally {
      setLoading(null);
    }
  }

  return (
    <form onSubmit={submit} className="panel-body">
      <Section icon={<CreditCard size={13} strokeWidth={2.2} />} title="Transaction details">
        <div className="field full">
          <label htmlFor="amt">Amount</label>
          <div className="input-prefix">
            <span aria-hidden="true">₹</span>
            <input
              id="amt"
              type="number"
              step="0.01"
              min="0"
              required
              inputMode="decimal"
              value={form.TransactionAmt}
              onChange={set("TransactionAmt")}
            />
          </div>
        </div>
        <div className="field">
          <label htmlFor="prod">Product code</label>
          <select id="prod" value={form.ProductCD} onChange={set("ProductCD")}>
            {["W", "C", "R", "H", "S"].map((o) => (
              <option key={o}>{o}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor="card">Card type</label>
          <select id="card" value={form.card6} onChange={set("card6")}>
            <option value="debit">Debit</option>
            <option value="credit">Credit</option>
          </select>
        </div>
      </Section>

      <Section icon={<UserRound size={13} strokeWidth={2.2} />} title="Identity">
        <div className="field">
          <label htmlFor="pmail">Payer domain</label>
          <input id="pmail" value={form.P_emaildomain} onChange={set("P_emaildomain")} />
        </div>
        <div className="field">
          <label htmlFor="rmail">Recipient domain</label>
          <input id="rmail" value={form.R_emaildomain} onChange={set("R_emaildomain")} />
        </div>
        <div className="field full">
          <label htmlFor="age">Account age (days since prior event, D1)</label>
          <input id="age" type="number" min="0" inputMode="numeric" value={form.D1} onChange={set("D1")} />
        </div>
      </Section>

      <Section icon={<MonitorSmartphone size={13} strokeWidth={2.2} />} title="Device intelligence">
        <div className="field">
          <label htmlFor="dtype">Device type</label>
          <select id="dtype" value={form.DeviceType} onChange={set("DeviceType")}>
            <option value="mobile">Mobile</option>
            <option value="desktop">Desktop</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor="dinfo">Device fingerprint</label>
          <input id="dinfo" value={form.DeviceInfo} onChange={set("DeviceInfo")} />
        </div>
        <div className="field full">
          <label htmlFor="vel">Transaction velocity (C1)</label>
          <input id="vel" type="number" min="0" inputMode="numeric" value={form.C1} onChange={set("C1")} />
        </div>
      </Section>

      <div style={{ marginTop: 18 }}>
        <motion.button
          type="submit"
          className="btn btn-primary btn-full"
          disabled={busy}
          whileTap={{ scale: 0.985 }}
        >
          {busy ? (
            <>
              <Loader2 size={14} strokeWidth={2.4} className="spin" />
              Analysing…
            </>
          ) : (
            <>
              <ScanSearch size={14} strokeWidth={2.4} />
              Run risk analysis
            </>
          )}
        </motion.button>

        <div style={{ display: "flex", gap: 4, marginTop: 9, justifyContent: "center" }}>
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            onClick={() => loadSample("risky")}
            disabled={loading !== null}
          >
            {loading === "risky" ? "Loading…" : "Load risky example"}
          </button>
          <span style={{ color: "var(--text-3)", alignSelf: "center" }} aria-hidden="true">
            ·
          </span>
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            onClick={() => loadSample("safe")}
            disabled={loading !== null}
          >
            {loading === "safe" ? "Loading…" : "Load safe example"}
          </button>
        </div>
        <p className="note" style={{ textAlign: "center", marginTop: 7 }}>
          Examples are real held-out transactions. Ground truth is withheld.
        </p>
      </div>
    </form>
  );
}
