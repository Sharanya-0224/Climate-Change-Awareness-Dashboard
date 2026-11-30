import { apiRequest } from '../../api/client';

/**
 * Data helpers for the CO2 Growth page (Sara).
 * Kept here, not in the shared client.js, so Sharanya's file stays untouched.
 */

// frontend/public/data/m2_years.json, made by: python3 src/data/export_m2_years.py
export async function loadYears(signal) {
  const res = await fetch(`${import.meta.env.BASE_URL}data/m2_years.json`, { signal });
  const isJson = (res.headers.get('content-type') || '').includes('json');
  if (!res.ok || !isJson) {
    throw new Error('Year list missing. Run python3 src/data/export_m2_years.py from the repo root.');
  }
  return res.json();
}

// POST /m2/split: the answer with real El Nino and with El Nino neutral. Not logged.
export function postM2Split(rows, signal) {
  return apiRequest('/m2/split', { method: 'POST', body: { rows }, signal });
}

export const toRequest = (y) => ({
  total_emissions_gtc: y.total_emissions_gtc,
  nino34: y.nino34,
  nino34_lag1: y.nino34_lag1,
});
