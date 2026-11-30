import React from 'react';
import AlertBanner from '../common/AlertBanner';
import { SunHillsDoodle } from '../common/Doodles';
import { MONTHS } from './m3Data';
import { signedC } from './colors';

/** M3 answer: the anomaly, its grid square, and the split into the natural part and CO₂'s part. */
export default function TempResult({ request, result, split, error, splitError, placeName }) {
  if (error) {
    return (
      <AlertBanner variant="error" title="No prediction">
        {error}
      </AlertBanner>
    );
  }
  if (!result) {
    return (
      <div className="flex flex-col items-start gap-4 text-river">
        <SunHillsDoodle className="w-32 h-24" />
        <p className="max-w-xs">Choose a place, a month and a CO₂ level. The temperature anomaly appears here.</p>
      </div>
    );
  }
  const a = result.anomaly_degc;
  return (
    <div className="space-y-5" aria-live="polite">
      <div>
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">
          {placeName} · {MONTHS[request.month - 1]} {request.year}
        </p>
        <p className={`font-serif text-5xl font-semibold mt-1 ${a >= 0 ? 'text-rust' : 'text-river'}`}>{signedC(a)}</p>
        <p className="mt-1 text-soil">
          {a >= 0 ? 'warmer' : 'cooler'} than this square’s 1961–1990 normal for {MONTHS[request.month - 1]}
        </p>
      </div>

      {split ? (
        <dl className="space-y-1.5 text-soil">
          <div className="flex justify-between gap-6 max-w-sm">
            <dt>Natural part (El Niño, CO₂ kept at 1951’s {split.natural_co2_ppm.toFixed(0)} ppm)</dt>
            <dd className="font-semibold shrink-0">{signedC(split.natural[0])}</dd>
          </div>
          <div className="flex justify-between gap-6 max-w-sm">
            <dt>CO₂’s part (rise since 1951)</dt>
            <dd className="font-semibold text-rust shrink-0">{signedC(split.co2_part[0])}</dd>
          </div>
        </dl>
      ) : (
        splitError && <p className="text-sm text-river-soft">Natural vs CO₂ split unavailable: {splitError}</p>
      )}

      {result.beyond_training_range && (
        <AlertBanner variant="caution" title="Beyond the training range">
          {result.note}
        </AlertBanner>
      )}
      <p className="text-xs text-river-soft">
        Grid square {result.grid_square} · CO₂ forcing {result.co2_forcing_wm2} W/m² · answered by {result.served_model}{' '}
        {result.served_version}
      </p>
    </div>
  );
}
