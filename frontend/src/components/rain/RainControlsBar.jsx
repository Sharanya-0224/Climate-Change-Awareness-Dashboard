import React, { useEffect, useState } from 'react';
import {
  ANOMALY_SCALE,
  INDIA_MAP_CONFIG,
  QUICK_CITIES,
  formatOriginLabel,
} from './rainUtils';

/**
 * Controls Bar for Part B (Rainfall Outlook):
 *  - Dynamic origin month selector (populated from GET /rain/model-info)
 *  - Quick-jump buttons for major Indian cities
 *  - Manual latitude / longitude input form with grid range validation
 *  - Flat palette legend for standardized anomaly (pred_z)
 */
export default function RainControlsBar({
  versions = [],
  championVersion = '',
  selectedVersion = '',
  onVersionChange,
  origins = [],
  selectedOrigin = '',
  onOriginChange,
  lat,
  lon,
  onSelectLocation,
  loading = false,
}) {
  const [latInput, setLatInput] = useState(lat != null ? String(lat) : '');
  const [lonInput, setLonInput] = useState(lon != null ? String(lon) : '');
  const [coordError, setCoordError] = useState('');

  // Keep manual coordinate inputs synced when user clicks the map or a city quick-jump
  useEffect(() => {
    if (lat != null) setLatInput(Number(lat).toFixed(2));
    if (lon != null) setLonInput(Number(lon).toFixed(2));
    setCoordError('');
  }, [lat, lon]);

  function handleManualSubmit(e) {
    e.preventDefault();
    const parsedLat = parseFloat(latInput);
    const parsedLon = parseFloat(lonInput);

    if (!Number.isFinite(parsedLat) || !Number.isFinite(parsedLon)) {
      setCoordError('Enter valid numeric latitude and longitude values.');
      return;
    }
    if (
      parsedLat < INDIA_MAP_CONFIG.latMin ||
      parsedLat > INDIA_MAP_CONFIG.latMax ||
      parsedLon < INDIA_MAP_CONFIG.lonMin ||
      parsedLon > INDIA_MAP_CONFIG.lonMax
    ) {
      setCoordError(
        `Coordinates must stay within India bounds (Lat ${INDIA_MAP_CONFIG.latMin}–${INDIA_MAP_CONFIG.latMax}°N, Lon ${INDIA_MAP_CONFIG.lonMin}–${INDIA_MAP_CONFIG.lonMax}°E).`
      );
      return;
    }

    setCoordError('');
    onSelectLocation?.({
      lat: Number(parsedLat.toFixed(4)),
      lon: Number(parsedLon.toFixed(4)),
    });
  }

  return (
    <section
      aria-label="Rainfall forecast controls"
      className="bg-stone/75 rounded-organic p-5 sm:p-6 space-y-5 border border-earth/15"
    >
      {/* Top row: Model Version + Origin Month Selector + Manual Lat/Lon Form */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
        {/* Model Version Selector */}
        <div className="lg:col-span-2 space-y-1.5">
          <label
            htmlFor="rain-version-select"
            className="block text-xs uppercase tracking-wider font-semibold text-earth"
          >
            Model Version
          </label>
          <select
            id="rain-version-select"
            value={selectedVersion}
            disabled={versions.length === 0 || loading}
            onChange={(e) => onVersionChange?.(e.target.value)}
            className="w-full px-3 py-2.5 rounded-organic bg-cream text-forest text-sm font-medium border border-earth/25 disabled:opacity-50"
          >
            {versions.length === 0 ? (
              <option value="">Champion</option>
            ) : (
              versions.map((ver) => {
                const isChamp = String(ver) === String(championVersion);
                return (
                  <option key={ver} value={ver}>
                    v{ver}{isChamp ? ' (Champion)' : ''}
                  </option>
                );
              })
            )}
          </select>
        </div>

        {/* Origin Month Selector */}
        <div className="lg:col-span-3 space-y-1.5">
          <label
            htmlFor="rain-origin-select"
            className="block text-xs uppercase tracking-wider font-semibold text-earth"
          >
            Forecast Origin Month (t)
          </label>
          <select
            id="rain-origin-select"
            value={selectedOrigin}
            disabled={origins.length === 0 || loading}
            onChange={(e) => onOriginChange?.(e.target.value)}
            className="w-full px-3 py-2.5 rounded-organic bg-cream text-forest text-sm font-medium border border-earth/25 disabled:opacity-50"
          >
            {origins.length === 0 ? (
              <option value="">Loading origins...</option>
            ) : (
              origins.map((origin) => (
                <option key={origin} value={origin}>
                  {formatOriginLabel(origin)}
                </option>
              ))
            )}
          </select>
        </div>

        {/* Manual Latitude & Longitude Inputs */}
        <form
          onSubmit={handleManualSubmit}
          className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-12 gap-3 items-end"
        >
          <div className="col-span-1 sm:col-span-4 space-y-1.5">
            <label
              htmlFor="rain-lat-input"
              className="block text-xs uppercase tracking-wider font-semibold text-earth"
            >
              Latitude (°N)
            </label>
            <input
              id="rain-lat-input"
              type="number"
              step="any"
              min={INDIA_MAP_CONFIG.latMin}
              max={INDIA_MAP_CONFIG.latMax}
              value={latInput}
              onChange={(e) => setLatInput(e.target.value)}
              placeholder="e.g. 12.97"
              className="w-full px-3.5 py-2 rounded-organic bg-cream text-forest text-sm font-mono border border-earth/25"
            />
          </div>

          <div className="col-span-1 sm:col-span-4 space-y-1.5">
            <label
              htmlFor="rain-lon-input"
              className="block text-xs uppercase tracking-wider font-semibold text-earth"
            >
              Longitude (°E)
            </label>
            <input
              id="rain-lon-input"
              type="number"
              step="any"
              min={INDIA_MAP_CONFIG.lonMin}
              max={INDIA_MAP_CONFIG.lonMax}
              value={lonInput}
              onChange={(e) => setLonInput(e.target.value)}
              placeholder="e.g. 77.59"
              className="w-full px-3.5 py-2 rounded-organic bg-cream text-forest text-sm font-mono border border-earth/25"
            />
          </div>

          <div className="col-span-2 sm:col-span-4">
            <button
              type="submit"
              disabled={loading}
              className="w-full px-4 py-2.5 rounded-organic bg-forest text-cream text-sm font-medium hover:bg-river disabled:opacity-50 transition-colors"
            >
              {loading ? 'Loading...' : 'Get Forecast'}
            </button>
          </div>
        </form>
      </div>

      {coordError && (
        <p
          role="alert"
          className="text-xs font-medium"
          style={{ color: 'var(--alert-error)' }}
        >
          {coordError}
        </p>
      )}

      {/* Middle row: Quick-Jump Cities */}
      <div className="pt-3 border-t border-earth/15 flex flex-wrap items-center gap-2">
        <span className="text-xs uppercase tracking-wider font-semibold text-earth mr-1">
          Quick-Jump Cities
        </span>
        {QUICK_CITIES.map((city) => {
          const isSelected =
            lat != null &&
            lon != null &&
            Math.abs(city.lat - Number(lat)) < 0.05 &&
            Math.abs(city.lon - Number(lon)) < 0.05;

          return (
            <button
              key={city.name}
              type="button"
              onClick={() =>
                onSelectLocation?.({ lat: city.lat, lon: city.lon, label: city.name })
              }
              className={`px-3 py-1.5 rounded-pill text-xs font-medium transition-colors ${
                isSelected
                  ? 'bg-terracotta text-cream'
                  : 'bg-cream text-forest hover:bg-sand border border-earth/20'
              }`}
            >
              {city.name}
            </button>
          );
        })}
      </div>

      {/* Bottom row: Anomaly Scale Legend */}
      <div className="pt-3 border-t border-earth/15 flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className="text-xs uppercase tracking-wider font-semibold text-earth">
          Anomaly Scale (pred_z)
        </span>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          {ANOMALY_SCALE.map((bin) => (
            <div key={bin.id} className="inline-flex items-center gap-1.5 text-xs text-soil">
              <span
                className="inline-block w-3 h-3 rounded-sm shrink-0 border border-soil/20"
                style={{ backgroundColor: bin.cssVar }}
                aria-hidden="true"
              />
              <span>{bin.label}</span>
              <span className="text-earth/80 font-mono text-[11px]">({bin.shortLabel})</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}