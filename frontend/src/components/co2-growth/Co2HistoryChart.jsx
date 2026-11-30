import React from 'react';
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import AlertBanner from '../common/AlertBanner';

const fmt = (v) => (v == null ? '' : Number(v).toFixed(2));

/**
 * Every real year since 1960 (measured rise, model with that year's El Niño, model with
 * El Niño neutral), then the future: the user's what-if as two points, and the
 * future path (El Niño neutral). Model points come from POST /m2/split (not logged).
 */
export default function Co2HistoryChart({ years, split, error, selectedYear, whatIf, future }) {
  if (error) return <p className="text-sm text-river-soft">Chart unavailable: {error}</p>;
  if (!years || !split) return null;

  const byYear = new Map();
  const row = (y) => {
    if (!byYear.has(y)) byYear.set(y, { year: y });
    return byYear.get(y);
  };
  years.forEach((y, i) =>
    Object.assign(row(y.year), { measured: y.growth_ppm, withNino: split.with_el_nino[i], humanOnly: split.neutral_el_nino[i] })
  );
  const last = years[years.length - 1];

  if (future) {
    row(last.year).future = split.neutral_el_nino[years.length - 1];   // joins the past line
    future.years.forEach((y, i) => (row(y).future = future.humanOnly[i]));
  }
  if (whatIf) Object.assign(row(whatIf.year), { whatIfWith: whatIf.withNino, whatIfHuman: whatIf.humanOnly });

  const points = [...byYear.values()].sort((a, b) => a.year - b.year);

  return (
    <div>
      <h3 className="font-serif text-2xl text-forest font-semibold">
        Natural vs human, {years[0].year} to now{future || whatIf ? ', and your future' : ''}
      </h3>
      <ul className="mt-2 space-y-1 text-sm text-soil max-w-3xl">
        <li>The dashed line sets El Niño to neutral in every year: the rise the model expects from human emissions alone.</li>
        <li>The gap between the two model lines is El Niño’s part. It explains most of the year-to-year jumps.</li>
        <li>Everything right of the {last.year} line is a what-if: values you chose, not measurements.</li>
      </ul>
      <div className="h-80 mt-4" role="img" aria-label="Line chart of measured and predicted CO2 rise for every year, plus the future what-if">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={points} margin={{ top: 12, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid stroke="var(--stone)" vertical={false} />
            <XAxis dataKey="year" type="number" domain={['dataMin', 'dataMax']} tick={{ fill: 'var(--soil)', fontSize: 12 }}
              axisLine={{ stroke: 'var(--stone)' }} tickLine={false} allowDecimals={false} />
            <YAxis tickFormatter={(v) => v.toFixed(1)} width={56} tick={{ fill: 'var(--soil)', fontSize: 12 }}
              axisLine={false} tickLine={false}
              label={{ value: 'ppm per year', angle: -90, position: 'insideLeft', fill: 'var(--earth)', fontSize: 12 }} />
            <Tooltip formatter={(v) => `${fmt(v)} ppm`}
              contentStyle={{ background: 'var(--cream)', border: '1px solid var(--stone)', borderRadius: 12 }} />
            <Legend wrapperStyle={{ fontSize: 13, color: 'var(--soil)' }} />
            {(future || whatIf) && (
              <ReferenceLine x={last.year} stroke="var(--earth)" strokeDasharray="3 3"
                label={{ value: 'measured | what-if', position: 'insideTopLeft', fill: 'var(--earth)', fontSize: 12 }} />
            )}
            {selectedYear && <ReferenceLine x={selectedYear} stroke="var(--clay)" strokeDasharray="4 4" />}
            <Line dataKey="measured" name="Measured (Global Carbon Budget)" stroke="var(--chart-deep)" strokeWidth={2}
              dot={false} isAnimationActive={false} />
            <Line dataKey="withNino" name="Model, with that year's El Niño" stroke="var(--terracotta)" strokeWidth={2}
              dot={false} isAnimationActive={false} />
            <Line dataKey="humanOnly" name="Model, El Niño neutral (human part)" stroke="var(--moss)" strokeWidth={2}
              strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            {future && (
              <Line dataKey="future" name="Future path (El Niño neutral)" stroke="var(--river-soft)" strokeWidth={2.5}
                strokeDasharray="2 3" dot={false} connectNulls isAnimationActive={false} />
            )}
            {whatIf && <Scatter dataKey="whatIfWith" name="Your what-if, with El Niño" fill="var(--rust)" isAnimationActive={false} />}
            {whatIf && <Scatter dataKey="whatIfHuman" name="Your what-if, El Niño neutral" fill="var(--pine-sage)" isAnimationActive={false} />}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      {future?.beyondRecord && (
        <div className="mt-3">
          <AlertBanner variant="caution" title="Beyond what the model learned from">
            This path goes above the highest emissions in the training years ({future.record.total_emissions_gtc.toFixed(2)} GtC in{' '}
            {future.record.year}). Treat those years as a rough what-if.
          </AlertBanner>
        </div>
      )}
      <p className="mt-2 text-xs text-river-soft">
        The served model learned from the measured years, so up to {last.year} this shows how well it fits them, not a test. Its
        honest test was the walk-forward exams on years it had not seen. Answered by {split.served_model} v{split.served_version}.
      </p>
    </div>
  );
}
