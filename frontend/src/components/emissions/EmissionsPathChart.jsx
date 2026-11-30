import React from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const fmt = (v) => (v == null ? '' : Number(v).toLocaleString('en-US', { maximumFractionDigits: 0 }));
const HISTORY_YEARS = 15;   // real past shown before the projection

/**
 * Year-by-year line chart for Model 1:
 *   real past (when a country is chosen), your scenario, income flat, no change.
 * The projected points come from POST /m1/path (the served model, not logged).
 */
export default function EmissionsPathChart({ request, path, country, error }) {
  if (error) {
    return <p className="text-sm text-river-soft">Year-by-year chart unavailable: {error}</p>;
  }
  if (!path || !request) return null;

  // x axis: calendar years when we know the country's last year, else "years from now"
  const start = country ? country.last_year : 0;
  const label = (x) => (country ? String(x) : x === 0 ? 'now' : `+${x}`);

  const points = [];
  if (country) {
    country.history
      .filter((r) => r[0] > start - HISTORY_YEARS)
      .forEach((r) => points.push({ x: r[0], actual: r[1] }));
  }
  // the three lines start from today's level, so they join the real past
  const now = points.find((p) => p.x === start) || { x: start };
  Object.assign(now, { scenario: request.co2_last_mt, incomeFlat: request.co2_last_mt, noChange: request.co2_last_mt });
  if (!points.includes(now)) points.push(now);
  path.years_ahead.forEach((k, i) =>
    points.push({
      x: start + k,
      scenario: path.your_scenario[i],
      incomeFlat: path.income_flat[i],
      noChange: path.no_change[i],
    })
  );

  const tested = start + path.tested_years_ahead;
  const showTested = path.years_ahead.length > path.tested_years_ahead;

  return (
    <div>
      <h3 className="font-serif text-2xl text-forest font-semibold">Year by year</h3>
      <p className="mt-1 text-sm text-soil max-w-2xl">
        The dashed line keeps income per person where it is, so the gap between it and your scenario is what
        income growth adds.
      </p>
      <div className="h-80 mt-4" role="img" aria-label="Line chart of emissions year by year for three cases">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 12, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid stroke="var(--stone)" vertical={false} />
            <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tickFormatter={label}
              tick={{ fill: 'var(--soil)', fontSize: 12 }} axisLine={{ stroke: 'var(--stone)' }} tickLine={false} />
            <YAxis tickFormatter={fmt} width={64} tick={{ fill: 'var(--soil)', fontSize: 12 }}
              axisLine={false} tickLine={false}
              label={{ value: 'Mt CO₂ / year', angle: -90, position: 'insideLeft', fill: 'var(--earth)', fontSize: 12 }} />
            <Tooltip formatter={(v) => `${fmt(v)} Mt`} labelFormatter={label}
              contentStyle={{ background: 'var(--cream)', border: '1px solid var(--stone)', borderRadius: 12 }} />
            <Legend wrapperStyle={{ fontSize: 13, color: 'var(--soil)' }} />
            {showTested && (
              <ReferenceLine x={tested} stroke="var(--clay)" strokeDasharray="4 4"
                label={{ value: 'tested up to here', position: 'insideTopRight', fill: 'var(--earth)', fontSize: 12 }} />
            )}
            {country && (
              <Line dataKey="actual" name="Real past (OWID)" stroke="var(--chart-deep)" strokeWidth={2.5}
                dot={false} connectNulls isAnimationActive={false} />
            )}
            <Line dataKey="scenario" name="Your scenario" stroke="var(--terracotta)" strokeWidth={2.5}
              dot={false} connectNulls isAnimationActive={false} />
            <Line dataKey="incomeFlat" name="Income stays flat" stroke="var(--moss)" strokeWidth={2}
              strokeDasharray="6 4" dot={false} connectNulls isAnimationActive={false} />
            <Line dataKey="noChange" name="Nothing changes" stroke="var(--earth)" strokeWidth={1.5}
              strokeDasharray="2 4" dot={false} connectNulls isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-river-soft">{path.assumption} Answered by {path.served_model} v{path.served_version}.</p>
    </div>
  );
}
