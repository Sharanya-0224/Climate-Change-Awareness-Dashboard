import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';
import AlertBanner from '../common/AlertBanner';

/**
 * Future path for Model 3: CO₂ starts at the last measured year's level and rises by the
 * same number of ppm every year. El Niño is neutral (nobody knows it years ahead).
 * Every month of every future year is asked for the chosen square, then averaged per year.
 */
export function futureRows(square, lastYear, lastCo2, ratePpm, untilYear) {
  const rows = [];
  for (let year = lastYear + 1; year <= untilYear; year += 1) {
    const co2 = Math.round((lastCo2 + ratePpm * (year - lastYear)) * 100) / 100;
    for (let month = 1; month <= 12; month += 1) {
      rows.push({ lat: square.lat, lon: square.lon, year, month, co2_ppm: co2,
        nino_lag1: 0, nino_lag3: 0, nino_lag6: 0, nino_prev12_mean: 0 });
    }
  }
  return rows;
}

export default function TempFuturePath({ grid, place, onRun, busy, error }) {
  const [rate, setRate] = useState('2.5');
  const [until, setUntil] = useState(grid ? String(grid.lastYear + 25) : '');
  const [formError, setFormError] = useState({});
  if (!grid || !place) return null;

  const run = (e) => {
    e.preventDefault();
    const errs = {};
    const r = Number(rate);
    const u = Number(until);
    if (rate === '' || Number.isNaN(r) || r < -5 || r > 10) errs.rate = 'Change must be between −5 and 10 ppm a year.';
    if (!Number.isInteger(u) || u <= grid.lastYear || u > 2100) errs.until = `End year must be ${grid.lastYear + 1} to 2100.`;
    if (!errs.rate && !errs.until) {
      const endCo2 = grid.lastCo2 + r * (u - grid.lastYear);
      if (endCo2 < 250 || endCo2 > 1000) errs.rate = `That path ends at ${endCo2.toFixed(0)} ppm, outside the API's 250–1000 ppm.`;
      else onRun(futureRows(place, grid.lastYear, grid.lastCo2, r, u));
    }
    setFormError(errs);
  };

  return (
    <div>
      <h3 className="font-serif text-2xl text-forest font-semibold">A future path for {place.name}</h3>
      <ul className="mt-2 space-y-1 text-sm text-soil max-w-3xl">
        <li>
          CO₂ starts at the {grid.lastYear} level ({grid.lastCo2.toFixed(1)} ppm) and changes by the same amount every year.
        </li>
        <li>El Niño is kept neutral: nobody can know it years ahead, so single years will swing around this line.</li>
      </ul>
      <form onSubmit={run} noValidate className="mt-5 flex flex-col sm:flex-row sm:items-end gap-6">
        <NumberField id="m3-rate" label="CO₂ change per year" unit="ppm" min={-5} max={10} value={rate} onChange={setRate}
          hint="e.g. 2.5 = 2.5 ppm more every year; 0 = CO₂ stops rising." error={formError.rate} />
        <NumberField id="m3-until" label="Up to year" step={1} min={grid.lastYear + 1} max={2100} value={until}
          onChange={setUntil} hint={`${grid.lastYear + 1} to 2100.`} error={formError.until} />
        <button
          type="submit"
          disabled={busy}
          className="self-start sm:self-auto px-5 py-2.5 rounded-organic text-sm font-medium bg-moss text-cream hover:bg-forest disabled:opacity-45 transition-colors"
        >
          {busy ? 'Working…' : 'Show future path'}
        </button>
      </form>
      {error && (
        <div className="mt-4">
          <AlertBanner variant="error" title="Future path">{error}</AlertBanner>
        </div>
      )}
    </div>
  );
}
