import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';
import { MONTHS, NINO_KEYS } from './m3Data';

/**
 * M3 what-if form: year, month, CO2 and El Niño. The page keeps the values and fills
 * in the measured CO2 and El Niño whenever a real year and month are chosen.
 * Limits copy src/api/limits.py; the API checks them again (422 if outside).
 */
export const M3_LIMITS = { year: [1951, 2100], co2: [250, 1000], nino: [-4, 4] };

const NINO_LABELS = {
  nino_lag1: 'El Niño 1 month before',
  nino_lag3: 'El Niño 3 months before',
  nino_lag6: 'El Niño 6 months before',
  nino_prev12_mean: 'El Niño, average of the last 12 months',
};

function check(values) {
  const errors = {};
  const range = (k, [lo, hi], label, required = true) => {
    const v = values[k];
    if (v === '' || v == null) {
      if (required) errors[k] = `${label} is required.`;
      return;
    }
    const n = Number(v);
    if (Number.isNaN(n)) errors[k] = `${label} must be a number.`;
    else if (n < lo || n > hi) errors[k] = `${label} must be between ${lo} and ${hi}.`;
  };
  range('year', M3_LIMITS.year, 'Year');
  if (!errors.year && !Number.isInteger(Number(values.year))) errors.year = 'Year must be a whole number.';
  range('co2_ppm', M3_LIMITS.co2, 'CO₂');
  NINO_KEYS.forEach((k) => range(k, M3_LIMITS.nino, NINO_LABELS[k], false));
  return errors;
}

export default function TempForm({ values, onChange, onSubmit, busy, disabled, filledNote }) {
  const [errors, setErrors] = useState({});
  const set = (k) => (v) => onChange({ ...values, [k]: v });

  const submit = (e) => {
    e.preventDefault();
    const found = check(values);
    setErrors(found);
    if (Object.keys(found).length) return;
    const num = (k) => (values[k] === '' ? 0 : Number(values[k]));   // empty El Niño = neutral, as in the API
    onSubmit({
      year: Number(values.year),
      month: Number(values.month),
      co2_ppm: Number(values.co2_ppm),
      ...Object.fromEntries(NINO_KEYS.map((k) => [k, num(k)])),
    });
  };

  return (
    <form onSubmit={submit} noValidate className="space-y-6">
      <div className="flex flex-col sm:flex-row gap-6">
        <NumberField id="m3-year" label="Year" step={1} min={M3_LIMITS.year[0]} max={M3_LIMITS.year[1]}
          hint="1951 to 2100" value={values.year} onChange={set('year')} error={errors.year} />
        <div>
          <label htmlFor="m3-month" className="block text-sm font-semibold text-forest">Month</label>
          <select
            id="m3-month"
            value={values.month}
            onChange={(e) => set('month')(e.target.value)}
            className="mt-1.5 px-3 py-2 rounded-organic bg-cream text-soil border border-earth/30 focus:border-river"
          >
            {MONTHS.map((m, i) => (
              <option key={m} value={String(i + 1)}>
                {m}
              </option>
            ))}
          </select>
        </div>
      </div>

      <NumberField id="m3-co2" label="CO₂ in the air" unit="ppm" min={M3_LIMITS.co2[0]} max={M3_LIMITS.co2[1]}
        hint="Filled in for real years. For a future year, type the level you expect."
        value={values.co2_ppm} onChange={set('co2_ppm')} error={errors.co2_ppm} />

      {filledNote && <p className="text-sm text-river">{filledNote}</p>}

      <details className="text-soil">
        <summary className="cursor-pointer text-sm text-rust hover:text-forest">
          El Niño values (filled in for real years; 0 = neutral)
        </summary>
        <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-6">
          {NINO_KEYS.map((k) => (
            <NumberField key={k} id={`m3-${k}`} label={NINO_LABELS[k]} min={M3_LIMITS.nino[0]} max={M3_LIMITS.nino[1]}
              value={values[k]} onChange={set(k)} error={errors[k]} required={false} />
          ))}
        </div>
      </details>

      <button
        type="submit"
        disabled={busy || disabled}
        className="px-5 py-2.5 rounded-organic text-sm font-medium bg-rust text-cream hover:bg-earth disabled:opacity-45 transition-colors"
      >
        {busy ? 'Predicting…' : 'Predict temperature'}
      </button>
    </form>
  );
}
