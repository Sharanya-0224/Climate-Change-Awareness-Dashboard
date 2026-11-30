import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';
import AlertBanner from '../common/AlertBanner';

const MAX_EMISSIONS_API = 30;     // src/api/limits.py

/**
 * Future path for Model 2: start from the last real year's emissions, change them by
 * the same % every year, and ask the served model for each year's CO2 rise.
 * El Nino is kept neutral: nobody can know it years ahead.
 * Points come from POST /m2/split (not logged).
 */
export function buildFutureRows(lastYear, ratePct, untilYear) {
  const rows = [];
  for (let y = lastYear.year + 1; y <= untilYear; y += 1) {
    const k = y - lastYear.year;
    const e = lastYear.total_emissions_gtc * (1 + ratePct / 100) ** k;
    rows.push({ year: y, total_emissions_gtc: Math.round(e * 10000) / 10000, nino34: 0, nino34_lag1: 0 });
  }
  return rows;
}

export default function FuturePath({ years, onRun, busy, error }) {
  const last = years?.[years.length - 1];
  const [rate, setRate] = useState('1');
  const [until, setUntil] = useState(last ? String(last.year + 10) : '');
  const [formError, setFormError] = useState({});
  if (!last) return null;

  const record = years.reduce((a, b) => (b.total_emissions_gtc > a.total_emissions_gtc ? b : a));
  const maxUntil = last.year + 30;

  const run = (e) => {
    e.preventDefault();
    const errs = {};
    const r = Number(rate);
    const u = Number(until);
    if (rate === '' || Number.isNaN(r) || r < -10 || r > 10) errs.rate = 'Yearly change must be between −10 and 10 %.';
    if (!Number.isInteger(u) || u <= last.year || u > maxUntil) errs.until = `End year must be ${last.year + 1} to ${maxUntil}.`;
    if (!errs.rate && !errs.until) {
      const rows = buildFutureRows(last, r, u);
      if (rows.some((row) => row.total_emissions_gtc > MAX_EMISSIONS_API)) {
        errs.rate = `That path goes above ${MAX_EMISSIONS_API} GtC a year, the API's limit. Choose a smaller change.`;
      } else {
        onRun(rows, { beyondRecord: rows.some((row) => row.total_emissions_gtc > record.total_emissions_gtc), record });
      }
    }
    setFormError(errs);
  };

  return (
    <div>
      <h3 className="font-serif text-2xl text-forest font-semibold">A future path</h3>
      <ul className="mt-2 space-y-1 text-sm text-soil max-w-3xl">
        <li>
          Starts from the real {last.year} emissions ({last.total_emissions_gtc.toFixed(2)} GtC) and changes them by the same % every
          year.
        </li>
        <li>El Niño is kept neutral, because nobody can know it years ahead. A strong El Niño year would sit above this line.</li>
      </ul>
      <form onSubmit={run} noValidate className="mt-5 flex flex-col sm:flex-row sm:items-end gap-6">
        <NumberField id="m2-rate" label="Emissions change per year" unit="%" hint="e.g. 1 = 1% more every year, −3 = cutting 3% a year."
          min={-10} max={10} value={rate} onChange={setRate} error={formError.rate} />
        <NumberField id="m2-until" label="Up to year" step={1} hint={`${last.year + 1} to ${maxUntil}.`}
          min={last.year + 1} max={maxUntil} value={until} onChange={setUntil} error={formError.until} />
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
