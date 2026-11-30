import React from 'react';
import { ownTrend } from './m1Data';

const fmt = (v) => Number(v).toLocaleString('en-US', { maximumFractionDigits: 1 });

/**
 * Optional country choice. It only FILLS the form with real numbers from our data;
 * the model itself has no country input (one rule learned from all countries).
 */
export default function CountryPicker({ data, loadError, selected, onSelect, yearsAhead, onUseTrend }) {
  const trend = ownTrend(selected, Number(yearsAhead));

  return (
    <div className="space-y-3">
      <label htmlFor="m1-country" className="block text-sm font-semibold text-forest">
        Country <span className="font-normal text-river-soft">(optional: fills in real numbers)</span>
      </label>
      <select
        id="m1-country"
        value={selected?.iso || ''}
        disabled={!data}
        onChange={(e) => onSelect(data.countries.find((c) => c.iso === e.target.value) || null)}
        className="w-full max-w-sm px-3 py-2 rounded-organic bg-cream text-soil border border-earth/30 focus:border-river"
      >
        <option value="">My own numbers</option>
        {data?.countries.map((c) => (
          <option key={c.iso} value={c.iso}>
            {c.country}
          </option>
        ))}
      </select>

      {loadError && <p className="text-xs font-medium text-alert-error">{loadError}</p>}

      {selected && (
        <div className="text-sm text-soil space-y-2">
          <p>
            Last known emissions: <span className="font-semibold">{fmt(selected.co2_last_mt)} Mt</span> in{' '}
            {selected.last_year} <span className="text-river-soft">(Our World in Data)</span>
          </p>
          {trend ? (
            <button
              type="button"
              onClick={() => onUseTrend(trend)}
              className="text-sm font-medium text-rust hover:text-forest underline underline-offset-4"
            >
              Use {selected.country}&rsquo;s own change from {trend.from} to {trend.to}: population{' '}
              {trend.population_change_pct > 0 ? '+' : ''}
              {trend.population_change_pct}%, income {trend.income_change_pct > 0 ? '+' : ''}
              {trend.income_change_pct}%
            </button>
          ) : (
            <p className="text-xs text-river-soft">
              Our data for {selected.country} does not go back {yearsAhead} years, so there is no own trend to copy.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
