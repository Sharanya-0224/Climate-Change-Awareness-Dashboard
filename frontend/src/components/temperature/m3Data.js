import { apiRequest } from '../../api/client';

/**
 * Data helpers for the India Temperature page (Sara).
 * Kept here, not in the shared client.js, so Sharanya's file stays untouched.
 */

export const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
  'October', 'November', 'December'];
export const NINO_KEYS = ['nino_lag1', 'nino_lag3', 'nino_lag6', 'nino_prev12_mean'];

// frontend/public/data/m3_grid.json, made by: python3 src/data/export_m3_frontend.py
export async function loadGrid(signal) {
  const res = await fetch(`${import.meta.env.BASE_URL}data/m3_grid.json`, { signal });
  const isJson = (res.headers.get('content-type') || '').includes('json');
  if (!res.ok || !isJson) {
    throw new Error('Grid data missing. Run python3 src/data/export_m3_frontend.py from the repo root.');
  }
  return indexGrid(await res.json());
}

/** Adds lookups to the exported file: month inputs by "year-month", squares by cell, year positions. */
export function indexGrid(grid) {
  const monthByKey = new Map(grid.months.map((m) => [`${m.year}-${m.month}`, m]));
  const squareByCell = new Map(grid.squares.map((s) => [s.cell, s]));
  const yearIndex = new Map(grid.years.map((y, i) => [y, i]));
  const lastYear = grid.years[grid.years.length - 1];
  const lastCo2 = monthByKey.get(`${lastYear}-1`)?.co2_ppm;
  return { ...grid, monthByKey, squareByCell, yearIndex, firstYear: grid.years[0], lastYear, lastCo2 };
}

// POST /m3/split: answers with real CO2 and with CO2 at 1951's level. Not logged.
export function postM3Split(rows, naturalCo2, signal) {
  return apiRequest('/m3/split', { method: 'POST', body: { rows, natural_co2_ppm: naturalCo2 }, signal });
}

/** Same rule as the API (service.grid_square): 1-degree squares centred on .5 values. */
export function squareOf(lat, lon) {
  const a = Math.floor(lat) + 0.5;
  const b = Math.floor(lon) + 0.5;
  return { cell: `${a}_${b}`, lat: a, lon: b };
}

/** One request row per month of the given years, with that month's measured CO2 and El Niño. */
export function measuredRows(grid, square, years) {
  const rows = [];
  years.forEach((year) => {
    for (let month = 1; month <= 12; month += 1) {
      const m = grid.monthByKey.get(`${year}-${month}`);
      if (!m) continue;
      rows.push({ lat: square.lat, lon: square.lon, year, month, co2_ppm: m.co2_ppm,
        ...Object.fromEntries(NINO_KEYS.map((k) => [k, m[k]])) });
    }
  });
  return rows;
}

/** Yearly average of model answers (one per row); only years with all 12 months. */
export function yearlyMeans(rows, values) {
  const sum = new Map();
  rows.forEach((r, i) => {
    const s = sum.get(r.year) || { total: 0, n: 0 };
    s.total += values[i];
    s.n += 1;
    sum.set(r.year, s);
  });
  return new Map([...sum].filter(([, s]) => s.n === 12).map(([y, s]) => [y, Math.round((s.total / 12) * 1000) / 1000]));
}

/** Measured warming of each square: average of the last `span` years minus the first `span` years. */
export function measuredWarming(grid, span = 10, minYears = 7) {
  const n = grid.years.length;
  const mean = (arr) => {
    const v = arr.filter((x) => x != null);
    return v.length >= minYears ? v.reduce((a, b) => a + b, 0) / v.length : null;
  };
  const out = new Map();
  grid.squares.forEach((s) => {
    const vals = grid.measured[s.cell] || [];
    const early = mean(vals.slice(0, span));
    const late = mean(vals.slice(n - span));
    out.set(s.cell, early == null || late == null ? null : Math.round((late - early) * 100) / 100);
  });
  return {
    values: out,
    label: `Measured warming: average ${grid.years[n - span]}–${grid.lastYear} minus average ${grid.firstYear}–${
      grid.years[span - 1]}`,
  };
}
