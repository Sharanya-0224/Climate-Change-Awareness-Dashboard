import { apiRequest } from '../../api/client';

/**
 * Data helpers for the Country Emissions page (Sara).
 * Kept here, not in the shared client.js, so Sharanya's file stays untouched.
 */

// frontend/public/data/m1_countries.json, made by: python3 src/data/export_m1_countries.py
export async function loadCountries(signal) {
  const res = await fetch(`${import.meta.env.BASE_URL}data/m1_countries.json`, { signal });
  const isJson = (res.headers.get('content-type') || '').includes('json');
  if (!res.ok || !isJson) {
    throw new Error('Country list missing. Run python3 src/data/export_m1_countries.py from the repo root.');
  }
  return res.json();
}

// POST /m1/path: yearly points for the line chart. Not written to the prediction log.
export function postM1Path(payload, signal) {
  return apiRequest('/m1/path', { method: 'POST', body: payload, signal });
}

/**
 * The country's OWN change over its last `years` years of data, as total %.
 * Real past values only; null when the data does not go back that far.
 * history rows: [year, co2_mt, population_millions, gdp_per_person]
 */
export function ownTrend(country, years) {
  if (!country || !years) return null;
  const rows = country.history;
  const end = rows[rows.length - 1];
  const start = rows.find((r) => r[0] === end[0] - years);
  if (!start) return null;
  const pct = (a, b) => Math.round((b / a - 1) * 1000) / 10;     // one decimal
  return {
    from: start[0],
    to: end[0],
    population_change_pct: pct(start[2], end[2]),
    income_change_pct: pct(start[3], end[3]),
  };
}
