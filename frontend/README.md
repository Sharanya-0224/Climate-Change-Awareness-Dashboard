# Climate Change Awareness Dashboard — Frontend (Part A)

Shared React shell and reusable foundation for the `india-climate` branch.

## Quick Start (Ubuntu / Node 20+)

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Make sure the FastAPI backend is running on port `8000` from the repo root:

```bash
uvicorn api.main:app --app-dir src --port 8000
```

The Vite dev server proxies `/api/*` directly to `http://localhost:8000/*`. For Render or any remote backend, set `VITE_API_BASE_URL` in `.env.local`.

## Folder Structure

- `src/styles/theme.css` — All `:root` palette tokens, typography scale, and base rules (zero gradients, flat organic palette).
- `src/config/models.js` — Single source of truth for the four models (`rain`, `m1`, `m2`, `m3`), routes, endpoints, and labels matching `src/api/main.py`.
- `src/api/client.js` — Centralized fetch wrapper with FastAPI `422`/`503` handling and typed helpers for `/health`, `/rain/*`, and M1–M3 endpoints.
- `src/hooks/useHealth.js` — Live `/health` polling hook parsing `source !== "not loaded"`.
- `src/components/layout/` — `AppShell`, `Navbar`, `Footer`.
- `src/components/common/` — `AlertBanner`, `ModelStatusStrip`, `DemoTriggerPanel`, `WaveDivider`, `Doodles`, `SectionBand`, `ModelPageStub`.
- `src/pages/` — `OverviewPage`, `RainTab` (Part B target), `CountryEmissionsTab` (M1), `Co2GrowthTab` (M2), `IndiaTemperatureTab` (M3), `NotFoundPage`.

## Adding M1–M3 Pages (for Sara)

Each model already has its own route, page file, API helper, and `DemoTriggerPanel` slot:
- `src/pages/CountryEmissionsTab.jsx` (`/country-emissions`)
- `src/pages/Co2GrowthTab.jsx` (`/co2-growth`)
- `src/pages/IndiaTemperatureTab.jsx` (`/india-temperature`)

Replace the `<ModelPageStub />` body inside each file without modifying the shared shell.
