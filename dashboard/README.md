# Dashboard

Next.js 15 (App Router) · TypeScript · Framer Motion · Lucide · Recharts.

Built against the **live API**. There is no mock data anywhere in this app — if
the service is unreachable the page says so rather than rendering placeholders.

```bash
# 1. API must be running first (from the repo root)
uvicorn api:app --port 8000

# 2. then
cd dashboard && npm install && npm run dev
# http://localhost:3000
```

Point it elsewhere with `NEXT_PUBLIC_API_BASE=http://host:port npm run dev`.

## Views

| View | What it shows | Source |
|---|---|---|
| **Overview** | Metric strip, live decision feed, risk evaluation, result panel | `/metrics`, `/audit-log`, `/score` |
| **Transactions** | Full decision history with decision filters | `/audit-log` |
| **Rules** | The agreement-gate truth table, active threshold, cost model | `/health`, `/metrics` |
| **Models** | Detector/verifier cards, held-out evaluation, all seven charts | `/metrics`, `/charts/*` |
| **Audit Logs** | Hash-chain verification and raw decision records | `/audit-log/verify`, `/audit-log` |

Every nav item is a real view over real data. Nothing is a stub.

## Architecture

```
app/
  layout.tsx            fonts + global styles
  page.tsx              shell: polling, view routing, shared selection state
  globals.css           the whole design system (tokens, layout, components)
lib/
  types.ts              types transcribed from live API responses
  api.ts                typed fetch wrappers, AbortSignal-aware
  format.ts             INR grouping, relative time, millisecond precision
components/
  primitives.tsx        DecisionBadge, StatusIndicator, SectionHeader,
                        Sparkline, Trend, RiskScoreMeter, ModelScore
  TopNav.tsx            product header + navigation
  MetricStrip.tsx       grouped metrics panel with real sparklines
  TransactionTable.tsx  TransactionRow + filter, keyed on record_hash
  RiskEvaluationForm.tsx grouped form → POST /score
  RiskResult.tsx        risk meter, dual-model panel, SHAP evidence
  DecisionTrace.tsx     AuditTimeline + drawer
  views/PolicyModelsAudit.tsx   Rules, Models, Audit Logs
```

## Honesty rules this UI follows

These constrain the design, and they are the point of the product:

- **No invented explanations.** The "why this was flagged" list is the SHAP
  top-K straight from the API — feature, value, direction, share of evidence.
  The frontend writes none of it.
- **No invented timestamps.** The decision trace renders `stage_timings_ms`,
  measured by the pipeline with a perf counter. Records written before that
  instrumentation omit stage durations and say so, rather than estimating.
- **No noise dressed as signal.** Trend pills appear only on rate metrics with
  at least 100 contributing events in the window. Rare-event metrics (fraud
  count, amount) get a sparkline and no percentage, because a bucket holding
  ~2 events would swing a pill by triple digits. Volume gets neither: buckets
  are equal-sized by construction, so a volume sparkline would be a flat line
  meaning nothing — it shows the decision mix instead.

## Accessibility

- Decision status is carried by icon **and** text, never colour alone.
- Table rows are focusable and activate on Enter/Space.
- The trace drawer traps focus, closes on Escape, and restores scroll.
- Skip link, semantic landmarks, `<caption>` on data tables, labelled inputs.
- `prefers-reduced-motion` disables the pulse, row flash and spinners.

## Responsive

Verified at 375px, 768px and 1440px: no horizontal page overflow at any width.
Two-column on desktop (58/42), stacked on tablet, single column on mobile with
tables scrolling inside their own container.
