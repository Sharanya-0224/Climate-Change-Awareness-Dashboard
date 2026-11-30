import React from 'react';

/** Optional real year: fills the form with that year's emissions and El Niño values. */
export default function YearPicker({ data, loadError, selected, onSelect }) {
  const years = data?.years || [];
  return (
    <div className="space-y-2">
      <label htmlFor="m2-year" className="block text-sm font-semibold text-forest">
        Year <span className="font-normal text-river-soft">(a real year fills in its measured values)</span>
      </label>
      <select
        id="m2-year"
        value={selected?.year ?? ''}
        disabled={!data}
        onChange={(e) => onSelect(years.find((y) => String(y.year) === e.target.value) || null)}
        className="w-full max-w-xs px-3 py-2 rounded-organic bg-cream text-soil border border-earth/30 focus:border-river"
      >
        <option value="">A future year (type your own values)</option>
        {[...years].reverse().map((y) => (
          <option key={y.year} value={y.year}>
            {y.year}
          </option>
        ))}
      </select>
      {loadError && <p className="text-xs font-medium text-alert-error">{loadError}</p>}
      {selected && (
        <p className="text-sm text-soil">
          Measured rise in {selected.year}: <span className="font-semibold">{selected.growth_ppm.toFixed(2)} ppm</span>{' '}
          <span className="text-river-soft">(Global Carbon Budget)</span>
        </p>
      )}
    </div>
  );
}
