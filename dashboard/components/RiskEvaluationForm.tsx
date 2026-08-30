"use client";

import { motion } from "framer-motion";
import { CreditCard, Loader2, MonitorSmartphone, ScanSearch, UserRound } from "lucide-react";
import { useRef, useState } from "react";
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

/**
 * Merge the loaded sample's full field set with the user's visible edits.
 *
 * The model scores on 456 features but the form exposes nine. Sending only
 * those nine would score nothing like the transaction the sample came from —
 * "load a risky example" would return a low-risk decision, which would make
 * the demo a lie. So the full row is carried as hidden context and the visible
 * inputs are overlaid on top of it.
 */
function toPayload(
  f: FormState,
  base: Record<string, string | number> | null,
): TransactionInput {
  const out: Record<string, string | number> = base ? { ...base } : {};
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
  amountToInr = 1,
}: {
  onResult: (r: AuditRecord) => void;
  onError: (msg: string | null) => void;
  /** >1 when the dataset stores amounts in a different currency (IEEE-CIS: USD). */
  amountToInr?: number;
}) {
  const [form, setForm] = useState<FormState>(INITIAL);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState<"risky" | "safe" | null>(null);
  // Full field set of the last loaded sample; null when composing from scratch.
  //
  // Held in a REF, not state. The submit handler must see the loaded sample the
  // instant it exists — reading it from state made the payload depend on a
  // committed re-render, so a fast "load example → score" sequence
  // intermittently posted only the nine visible fields and scored a completely
  // different transaction from the one on screen. The ref is written
  // synchronously; the state below exists only to re-render the caption.
  const baseRef = useRef<Record<string, string | number> | null>(null);
  const [baseLabel, setBaseLabel] = useState<string | null>(null);

  const set = (k: keyof FormState) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm((f) => ({ ...f, [k]: e.target.value }));

  function clearSample() {
    baseRef.current = null;
    setBaseLabel(null);
    setForm(INITIAL);
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    onError(null);
    try {
      onResult(await scoreTransaction(toPayload(form, baseRef.current)));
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
      const { transaction: t, full_transaction: full } = await getSample(kind);
      baseRef.current = full ?? null;          // synchronous: no render needed
      setBaseLabel(kind);
      setForm((f) => {
        const next = { ...f };
        // CLEAR any field the sample does not carry, rather than leaving the
        // previous value in place. Keeping it would overlay a value the real
        // transaction never had — e.g. a row with no DeviceInfo would silently
        // inherit "rv:48.0" from the defaults and score differently from the
        // transaction it claims to be. An empty string is skipped by
        // toPayload(), so the field stays genuinely absent.
        (Object.keys(next) as (keyof FormState)[]).forEach((k) => {
          const v = t[k];
          if (v === undefined || v === null) {
            next[k] = "";
            return;
          }
          // No rounding: IEEE-CIS amounts carry three decimals, and the
          // model derives amt_decimal / amt_cents features from them. Rounding
          // 9.468 to 9.47 quietly scores a different transaction.
          next[k] = String(v);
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
          {/* The real IEEE-CIS TransactionAmt is USD and is converted to rupees
              server-side. Labelling this box "₹" would misstate what the user
              typed by a factor of 85, so the native unit is shown with a live
              conversion underneath. */}
          <label htmlFor="amt">
            Amount {amountToInr !== 1 ? "(USD, as stored in IEEE-CIS)" : "(INR)"}
          </label>
          <div className="input-prefix">
            <span aria-hidden="true">{amountToInr !== 1 ? "$" : "₹"}</span>
            <input
              id="amt"
              type="number"
              // "any", not "0.01": IEEE-CIS amounts carry three decimals
              // (51.643). With step="0.01" the browser's own validation
              // silently refuses to submit the form - no request, no error,
              // nothing on screen - which made "load example then score" look
              // like a dead button for roughly half of all samples.
              step="any"
              min="0"
              required
              inputMode="decimal"
              value={form.TransactionAmt}
              onChange={set("TransactionAmt")}
              aria-describedby={amountToInr !== 1 ? "amt-conv" : undefined}
            />
          </div>
          {amountToInr !== 1 && (
            <p id="amt-conv" className="note" style={{ marginTop: 4 }}>
              ≈ ₹
              {(Number(form.TransactionAmt || 0) * amountToInr).toLocaleString("en-IN", {
                maximumFractionDigits: 2,
              })}{" "}
              at the ×{amountToInr} rate the cost model uses
            </p>
          )}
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
        {baseLabel ? (
          <p className="note" style={{ textAlign: "center", marginTop: 7 }}>
            Scoring a real held-out <strong>{baseLabel}</strong> transaction with all
            456 features. Your edits above override its values.{" "}
            <button
              type="button"
              onClick={clearSample}
              style={{
                background: "none", border: 0, color: "var(--accent)",
                cursor: "pointer", font: "inherit", padding: 0,
              }}
            >
              Compose from scratch instead
            </button>
          </p>
        ) : (
          <p className="note" style={{ textAlign: "center", marginTop: 7 }}>
            Composing from scratch — only the fields above are sent, so the score
            reflects a sparse transaction. Load an example for a full-feature one.
          </p>
        )}
      </div>
    </form>
  );
}
