# Delta AIx demo app (Stressed Asset Desk)

A single-page web demo for lenders (banks, NBFCs, ARCs). It walks a stressed account through
Delta's six stages: Diagnosis, Solutions, Resolution plan, Implementation, Follow-up, Results.

- **Portfolio**: six sample accounts on the RBI SMA scale, including the three pilot types
  (plant, warehouse with pledged stock, agri-processing unit).
- **Case view**: the borrower file with the agent's evidence marked, recovery routes priced in
  present value, the plan's milestones, a week-by-week tracker (simulated) and before/after results.
- **Analyse a file**: paste text or drop `.txt` / exam `.json` files (same format as
  `data/exams/`) and run the diagnosis in the browser. Nothing leaves the page.

All companies and figures are made up. The in-browser diagnosis is a rule-based stand-in, like
`delta/offline.py`; the production Diagnosis Agent runs on Claude (see the repo README).
Money is shown in ₹ Cr and USD Mn at ₹92.7968/USD (RBI reference rate, 23 Nov 2026).

## Run locally

```bash
cd web && python -m http.server 8000   # open http://localhost:8000
```

## Deploy

`.github/workflows/pages.yml` publishes `web/` to GitHub Pages on every push to `main`
(Settings → Pages → Source: GitHub Actions).
