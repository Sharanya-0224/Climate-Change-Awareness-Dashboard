import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';

/**
 * M1 what-if form. The page keeps the values (so the country picker can fill them).
 * The limits copy src/api/limits.py, so the user hears about a bad value at once;
 * the API checks the same limits again (422 if outside).
 */
export const M1_LIMITS = {
  co2LastMt: [0.001, 50000],
  pctChange: [-50, 300],
  yearsAhead: [1, 30],
  testedYearsAhead: 12,
};

// A plausible starting point, not a real country: the user changes it.
export const M1_START = { co2_last_mt: '2800', population_change_pct: '8', income_change_pct: '60', years_ahead: '10' };

function check(values) {
  const errors = {};
  const num = (k) => Number(values[k]);
  const inRange = (k, [lo, hi], label) => {
    if (values[k] === '' || Number.isNaN(num(k))) errors[k] = `${label} is required.`;
    else if (num(k) < lo || num(k) > hi) errors[k] = `${label} must be between ${lo} and ${hi}.`;
  };
  inRange('co2_last_mt', M1_LIMITS.co2LastMt, 'Last known emissions');
  inRange('population_change_pct', M1_LIMITS.pctChange, 'Population change');
  inRange('income_change_pct', M1_LIMITS.pctChange, 'Income change');
  inRange('years_ahead', M1_LIMITS.yearsAhead, 'Years ahead');
  if (!errors.years_ahead && !Number.isInteger(num('years_ahead'))) errors.years_ahead = 'Years ahead must be a whole number.';
  return errors;
}

export default function EmissionsForm({ values, onChange, onSubmit, busy }) {
  const [errors, setErrors] = useState({});
  const set = (k) => (v) => onChange({ ...values, [k]: v });

  const submit = (e) => {
    e.preventDefault();
    const found = check(values);
    setErrors(found);
    if (Object.keys(found).length) return;
    onSubmit({
      co2_last_mt: Number(values.co2_last_mt),
      population_change_pct: Number(values.population_change_pct),
      income_change_pct: Number(values.income_change_pct),
      years_ahead: Number(values.years_ahead),
    });
  };

  const beyond = Number(values.years_ahead) > M1_LIMITS.testedYearsAhead;

  return (
    <form onSubmit={submit} noValidate className="space-y-6">
      <NumberField
        id="m1-co2-last"
        label="Last known emissions"
        unit="Mt CO₂ / year"
        hint="The country's most recent yearly emissions, in million tonnes."
        min={M1_LIMITS.co2LastMt[0]}
        max={M1_LIMITS.co2LastMt[1]}
        value={values.co2_last_mt}
        onChange={set('co2_last_mt')}
        error={errors.co2_last_mt}
      />
      <NumberField
        id="m1-years"
        label="Years ahead"
        unit="years"
        step={1}
        hint={`1 to 30. The model was tested up to ${M1_LIMITS.testedYearsAhead} years ahead${
          beyond ? ': this answer will be marked as a rough what-if.' : '.'
        }`}
        min={M1_LIMITS.yearsAhead[0]}
        max={M1_LIMITS.yearsAhead[1]}
        value={values.years_ahead}
        onChange={set('years_ahead')}
        error={errors.years_ahead}
      />
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
        <NumberField
          id="m1-pop"
          label="Population change"
          unit="% in total"
          hint="Over the whole period, e.g. 8 = 8% more people."
          min={M1_LIMITS.pctChange[0]}
          max={M1_LIMITS.pctChange[1]}
          value={values.population_change_pct}
          onChange={set('population_change_pct')}
          error={errors.population_change_pct}
        />
        <NumberField
          id="m1-income"
          label="Income per person change"
          unit="% in total"
          hint="Over the whole period, e.g. 60 = 60% richer."
          min={M1_LIMITS.pctChange[0]}
          max={M1_LIMITS.pctChange[1]}
          value={values.income_change_pct}
          onChange={set('income_change_pct')}
          error={errors.income_change_pct}
        />
      </div>
      <button
        type="submit"
        disabled={busy}
        className="px-5 py-2.5 rounded-organic text-sm font-medium bg-terracotta text-cream hover:bg-rust disabled:opacity-45 transition-colors"
      >
        {busy ? 'Predicting…' : 'Predict emissions'}
      </button>
    </form>
  );
}
