import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';

/**
 * M2 what-if form. The page keeps the values (so the year picker can fill them).
 * The limits copy src/api/limits.py; the API checks them again (422 if outside).
 */
export const M2_LIMITS = { emissions: [0, 30], nino: [-4, 4] };

// A plausible starting point (the API's own example), not a real year.
export const M2_START = { total_emissions_gtc: '11', nino34: '0.5', nino34_lag1: '0' };

function check(values) {
  const errors = {};
  const inRange = (k, [lo, hi], label, required) => {
    const v = values[k];
    if (v === '' || v == null) {
      if (required) errors[k] = `${label} is required.`;
      return;
    }
    const n = Number(v);
    if (Number.isNaN(n)) errors[k] = `${label} must be a number.`;
    else if (n < lo || n > hi) errors[k] = `${label} must be between ${lo} and ${hi}.`;
  };
  inRange('total_emissions_gtc', M2_LIMITS.emissions, 'World emissions', true);
  inRange('nino34', M2_LIMITS.nino, 'El Niño this year', false);
  inRange('nino34_lag1', M2_LIMITS.nino, 'El Niño last year', false);
  return errors;
}

const NINO_HINT = 'Niño 3.4 index: 0 = neutral, above +0.5 = El Niño, below −0.5 = La Niña.';

export default function Co2GrowthForm({ values, onChange, onSubmit, busy }) {
  const [errors, setErrors] = useState({});
  const set = (k) => (v) => onChange({ ...values, [k]: v });

  const submit = (e) => {
    e.preventDefault();
    const found = check(values);
    setErrors(found);
    if (Object.keys(found).length) return;
    const num = (k) => (values[k] === '' ? 0 : Number(values[k]));   // empty El Nino = neutral, as in the API
    onSubmit({ total_emissions_gtc: num('total_emissions_gtc'), nino34: num('nino34'), nino34_lag1: num('nino34_lag1') });
  };

  return (
    <form onSubmit={submit} noValidate className="space-y-6">
      <NumberField
        id="m2-emissions"
        label="World emissions this year"
        unit="GtC / year"
        hint="All human CO₂ emissions, in billion tonnes of carbon (1 GtC ≈ 3.67 billion tonnes of CO₂)."
        min={M2_LIMITS.emissions[0]}
        max={M2_LIMITS.emissions[1]}
        value={values.total_emissions_gtc}
        onChange={set('total_emissions_gtc')}
        error={errors.total_emissions_gtc}
      />
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
        <NumberField
          id="m2-nino"
          label="El Niño this year"
          hint={NINO_HINT}
          min={M2_LIMITS.nino[0]}
          max={M2_LIMITS.nino[1]}
          value={values.nino34}
          onChange={set('nino34')}
          error={errors.nino34}
          required={false}
        />
        <NumberField
          id="m2-nino-lag"
          label="El Niño last year"
          hint="Same index, one year earlier: the ocean's effect on CO₂ uptake lingers."
          min={M2_LIMITS.nino[0]}
          max={M2_LIMITS.nino[1]}
          value={values.nino34_lag1}
          onChange={set('nino34_lag1')}
          error={errors.nino34_lag1}
          required={false}
        />
      </div>
      <button
        type="submit"
        disabled={busy}
        className="px-5 py-2.5 rounded-organic text-sm font-medium bg-river text-cream hover:bg-deep-teal disabled:opacity-45 transition-colors"
      >
        {busy ? 'Predicting…' : 'Predict CO₂ rise'}
      </button>
    </form>
  );
}
