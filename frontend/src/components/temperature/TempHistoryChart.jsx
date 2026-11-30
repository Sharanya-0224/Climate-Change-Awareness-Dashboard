import React from 'react';
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import AlertBanner from '../common/AlertBanner';
import { signedC } from './colors';

/**
 * One grid square, year by year (yearly averages): measured (IMD), the model with real
 * CO₂ and El Niño, the model with CO₂ kept at 1951's level (natural only), and the future path.
 * Model points come from POST /m3/split (not logged).
 */
export default function TempHistoryChart({ grid, place, history, loading, error, future, selectedYear }) {
  if (!grid || !place) return null;

  const measured = grid.measured[place.cell];
  const points = grid.years.map((y, i) => ({
    year: y,
    measured: measured ? measured[i] : null,
    withCo2: history?.withCo2.get(y) ?? null,
    natural: history?.natural.get(y) ?? null,
  }));
  if (future) {
    const last = points[points.length - 1];
    last.future = last.withCo2;                            // the future line starts where the past ends
    future.years.forEach((y, i) => points.push({ year: y, future: future.withCo2[i] }));
  }

  return (
    <div>
      <h3 className="font-serif text-2xl text-forest font-semibold">
        {place.name}: natural vs CO₂, {grid.firstYear} to {future ? future.years[future.years.length - 1] : grid.lastYear}
      </h3>
      <ul className="mt-2 space-y-1 text-sm text-soil max-w-3xl">
        <li>Yearly averages of grid square {place.cell}, in °C compared with its 1961–1990 normal.</li>
        <li>
          The dashed line keeps CO₂ at its 1951 level ({grid.natural_co2_ppm.toFixed(0)} ppm): only El Niño and the seasons
          change. The gap up to the red line is the warming the model gives to CO₂.
        </li>
        {future && <li>Right of the {grid.lastYear} line is a what-if: CO₂ as you chose it, El Niño neutral.</li>}
      </ul>
      {error && <p className="mt-3 text-sm text-river-soft">Model lines unavailable: {error}</p>}
      {loading && <p className="mt-3 text-sm text-river-soft">Working out every year for this square…</p>}
      <div className="h-80 mt-4" role="img" aria-label={`Line chart of yearly temperature anomaly for ${place.name}`}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={points} margin={{ top: 12, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid stroke="var(--stone)" vertical={false} />
            <XAxis dataKey="year" type="number" domain={['dataMin', 'dataMax']} allowDecimals={false}
              tick={{ fill: 'var(--soil)', fontSize: 12 }} axisLine={{ stroke: 'var(--stone)' }} tickLine={false} />
            <YAxis tickFormatter={(v) => v.toFixed(1)} width={56} tick={{ fill: 'var(--soil)', fontSize: 12 }}
              axisLine={false} tickLine={false}
              label={{ value: '°C vs 1961–1990', angle: -90, position: 'insideLeft', fill: 'var(--earth)', fontSize: 12 }} />
            <Tooltip formatter={(v) => signedC(v)}
              contentStyle={{ background: 'var(--cream)', border: '1px solid var(--stone)', borderRadius: 12 }} />
            <Legend wrapperStyle={{ fontSize: 13, color: 'var(--soil)' }} />
            <ReferenceLine y={0} stroke="var(--earth)" strokeOpacity={0.4} />
            {future && <ReferenceLine x={grid.lastYear} stroke="var(--earth)" strokeDasharray="3 3"
              label={{ value: 'measured | what-if', position: 'insideTopLeft', fill: 'var(--earth)', fontSize: 12 }} />}
            {selectedYear && selectedYear <= grid.lastYear && (
              <ReferenceLine x={selectedYear} stroke="var(--clay)" strokeDasharray="4 4" />
            )}
            {measured && (
              <Line dataKey="measured" name="Measured (IMD)" stroke="var(--chart-deep)" strokeWidth={1.75}
                dot={false} connectNulls={false} isAnimationActive={false} />
            )}
            <Line dataKey="withCo2" name="Model, real CO₂ and El Niño" stroke="var(--rust)" strokeWidth={2.25}
              dot={false} isAnimationActive={false} />
            <Line dataKey="natural" name="Model, CO₂ kept at 1951 (natural only)" stroke="var(--moss)" strokeWidth={2}
              strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            {future && (
              <Line dataKey="future" name="Future path (El Niño neutral)" stroke="var(--terracotta)" strokeWidth={2.5}
                strokeDasharray="2 3" dot={false} connectNulls isAnimationActive={false} />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      {future?.beyond && (
        <div className="mt-3">
          <AlertBanner variant="caution" title="Beyond what the model learned from">
            The path goes above {future.trainedMax.toFixed(1)} ppm, the highest CO₂ in the training data. Treat those years
            as a rough what-if.
          </AlertBanner>
        </div>
      )}
      <p className="mt-2 text-xs text-river-soft">
        The served model learned from the measured years, so up to {grid.lastYear} this shows how well it fits them, not a
        test. Its honest test was the walk-forward exams on years it had not seen.
        {history ? ` Answered by ${history.servedModel} v${history.servedVersion}.` : ''}
      </p>
    </div>
  );
}
