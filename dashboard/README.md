# Dashboard

Next.js 15 (App Router) + Recharts. Built against the **live API** - there is no
mock data anywhere in this app. If the API is down the page says so rather than
rendering stale placeholders.

```bash
# 1. API must be running first (from the repo root)
uvicorn api:app --port 8000

# 2. then
cd dashboard && npm install && npm run dev
# http://localhost:3000
```

Point it elsewhere with `NEXT_PUBLIC_API_BASE=http://host:port npm run dev`.

## What it shows

| Section | Source |
|---|---|
| KPI row (scored, fraud caught, money saved, escalation/auto-block rate) | `GET /metrics` |
| Live decision feed, colour-coded by action, polled every 2.5s | `GET /audit-log` |
| Score-a-transaction form with SHAP explanation | `POST /score` |
| Action donut + cost-vs-baseline bar | `GET /metrics` (Recharts) |
| Held-out evaluation charts | `GET /charts/*.png` |
