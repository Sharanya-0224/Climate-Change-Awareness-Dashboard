import React, { useState } from 'react';
import NumberField from '../model-page/NumberField';
import { squareOf } from './m3Data';

const label = (p) => `${p.name}, ${p.state}`;

/**
 * Choose a place by name (searchable list of cities and state capitals), or open
 * "latitude and longitude" for any other point. Clicking the map also sets the place.
 */
export default function PlacePicker({ grid, place, onPlace }) {
  const [text, setText] = useState(place ? label(place) : '');
  const [lat, setLat] = useState('');
  const [lon, setLon] = useState('');
  const [error, setError] = useState('');
  const places = grid?.places || [];

  // keep the text box in step when the place changes from outside (map click)
  const [shown, setShown] = useState(place);
  if (place !== shown) {
    setShown(place);
    if (place?.state) setText(label(place));
    else if (place) setText('');
  }

  const typed = (value) => {
    setText(value);
    const v = value.trim().toLowerCase();
    const found = places.find((p) => label(p).toLowerCase() === v || p.name.toLowerCase() === v);
    if (found) onPlace(found);
  };

  const usePoint = () => {
    const a = Number(lat);
    const b = Number(lon);
    if (lat === '' || lon === '' || Number.isNaN(a) || Number.isNaN(b) || a < 6 || a > 38 || b < 66 || b > 100) {
      setError('Latitude must be 6 to 38 and longitude 66 to 100 (India).');
      return;
    }
    setError('');
    const sq = squareOf(a, b);
    onPlace({ name: `${a.toFixed(2)} N, ${b.toFixed(2)} E`, lat: a, lon: b, cell: sq.cell,
      own_square: grid?.squareByCell.has(sq.cell) ?? false, custom: true });
  };

  const inData = place && grid?.squareByCell.has(place.cell);

  return (
    <div className="space-y-3">
      <label htmlFor="m3-place" className="block text-sm font-semibold text-forest">
        Place <span className="font-normal text-river-soft">(type a city or state capital, or click the map)</span>
      </label>
      <input
        id="m3-place"
        list="m3-place-list"
        value={text}
        onChange={(e) => typed(e.target.value)}
        placeholder="e.g. Jaipur"
        disabled={!grid}
        autoComplete="off"
        className="w-full max-w-sm px-3 py-2 rounded-organic bg-cream text-soil border border-earth/30 focus:border-river"
      />
      <datalist id="m3-place-list">
        {places.map((p) => (
          <option key={p.name} value={label(p)} />
        ))}
      </datalist>

      {place && (
        <p className="text-sm text-soil">
          <span className="font-semibold">{place.name}</span> → grid square{' '}
          <span className="font-mono text-river">{place.cell}</span>
          {place.own_square === false && !place.custom && (
            <span className="block text-xs text-river-soft">
              The city’s own square has no IMD temperature data (coast or island), so the nearest square is used.
            </span>
          )}
          {!inData && (
            <span className="block text-xs text-river-soft">
              This square has no IMD data: the model still answers, but there is no measured line to compare.
            </span>
          )}
        </p>
      )}

      <details className="text-sm text-soil">
        <summary className="cursor-pointer text-rust hover:text-forest">Use latitude and longitude instead</summary>
        <div className="mt-3 flex flex-col sm:flex-row sm:items-end gap-4">
          <NumberField id="m3-lat" label="Latitude" unit="° N" min={6} max={38} value={lat} onChange={setLat} />
          <NumberField id="m3-lon" label="Longitude" unit="° E" min={66} max={100} value={lon} onChange={setLon} />
          <button
            type="button"
            onClick={usePoint}
            className="self-start sm:self-auto px-4 py-2 rounded-organic text-sm font-medium bg-river text-cream hover:bg-deep-teal"
          >
            Use this point
          </button>
        </div>
        {error && <p className="mt-1 text-xs font-medium text-alert-error">{error}</p>}
      </details>
    </div>
  );
}
