import React, { useMemo } from 'react';
import { MapContainer, Rectangle, TileLayer, Tooltip } from 'react-leaflet';
import { TEMP_BINS, binFor, cssVar, signedC } from './colors';

/**
 * India heat map: one rectangle per 1-degree square, coloured by the chosen view.
 * Click a square to choose it as the place. Same map setup as the Rainfall page.
 *
 * views: { key, label, values: Map(cell -> number|null), caption }
 */
export default function IndiaTempMap({ grid, views, view, onView, selectedCell, onSelectSquare, loading }) {
  const current = views.find((v) => v.key === view) || views[0];
  const style = useMemo(() => {
    const out = new Map();
    grid.squares.forEach((s) => {
      const v = current?.values?.get(s.cell);
      const bin = binFor(v);
      out.set(s.cell, bin ? cssVar(bin.token) : null);
    });
    return out;
  }, [grid, current]);
  const outline = cssVar('--forest');

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2" role="tablist" aria-label="Map view">
        {views.map((v) => (
          <button
            key={v.key}
            type="button"
            role="tab"
            aria-selected={v.key === current.key}
            disabled={!v.values}
            onClick={() => onView(v.key)}
            className={`px-3.5 py-1.5 rounded-pill text-sm font-medium transition-colors disabled:opacity-40 ${
              v.key === current.key ? 'bg-forest text-cream' : 'bg-stone text-soil hover:bg-sand'
            }`}
          >
            {v.label}
          </button>
        ))}
      </div>
      <p className="text-sm text-soil">{current.caption}</p>

      <div className="relative rounded-organic overflow-hidden">
        {loading && (
          <div role="status" className="absolute top-3 right-3 z-[1000] px-3 py-1.5 rounded-pill bg-deep-teal text-cream text-xs font-medium">
            Updating map…
          </div>
        )}
        <MapContainer center={[22.5, 82.5]} zoom={5} minZoom={4} maxZoom={9} preferCanvas scrollWheelZoom={false}
          className="w-full h-[520px] sm:h-[600px] z-0">
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            opacity={0.6}
          />
          {grid.squares.map((s) => {
            const fill = style.get(s.cell);
            const selected = s.cell === selectedCell;
            const v = current?.values?.get(s.cell);
            return (
              <Rectangle
                key={s.cell}
                bounds={[[s.lat - 0.5, s.lon - 0.5], [s.lat + 0.5, s.lon + 0.5]]}
                pathOptions={{
                  fillColor: fill || '#000000',
                  fillOpacity: fill ? 0.78 : 0,
                  color: selected ? outline : fill || outline,
                  weight: selected ? 2.5 : 0.4,
                  opacity: selected ? 1 : fill ? 0.6 : 0.25,
                }}
                eventHandlers={{ click: () => onSelectSquare(s) }}
              >
                <Tooltip sticky>
                  {s.cell}: {v == null ? 'no value' : signedC(v)}
                </Tooltip>
              </Rectangle>
            );
          })}
        </MapContainer>
      </div>

      <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-soil" aria-label="Colour key, °C">
        {TEMP_BINS.map((b) => (
          <li key={b.token} className="flex items-center gap-1.5">
            <span className="inline-block w-4 h-3 rounded-sm" style={{ backgroundColor: `var(${b.token})` }} aria-hidden="true" />
            {b.label} °C
          </li>
        ))}
      </ul>
    </div>
  );
}
