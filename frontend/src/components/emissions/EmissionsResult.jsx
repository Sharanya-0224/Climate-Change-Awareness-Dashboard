import React from 'react';
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from 'recharts';
import AlertBanner from '../common/AlertBanner';
import { StoneStackDoodle } from '../common/Doodles';

const fmt = (v) => Number(v).toLocaleString('en-US', { maximumFractionDigits: 1 });

/** M1 answer: the projected emissions, the change, and a two-bar picture. */
export default function EmissionsResult({ request, result, error }) {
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
        <StoneStackDoodle className="w-28 h-24" />
        <p className="max-w-xs">Fill in the what-if on the left. The projected emissions appear here.</p>
      </div>
    );
  }

  const up = result.change_pct >= 0;
  const data = [
    { name: 'Last known', value: request.co2_last_mt, fill: 'var(--chart-slate)' },
    { name: `In ${request.years_ahead} years`, value: result.co2_mt, fill: up ? 'var(--terracotta)' : 'var(--pine-sage)' },
  ];

  return (
    <div className="space-y-5" aria-live="polite">
      <div>
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">
          Projected emissions in {request.years_ahead} years
        </p>
        <p className="font-serif text-5xl font-semibold text-forest mt-1">
          {fmt(result.co2_mt)} <span className="text-2xl text-earth">Mt CO₂</span>
        </p>
        <p className={`mt-1 text-lg font-medium ${up ? 'text-rust' : 'text-pine-sage'}`}>
          {up ? '+' : ''}
          {fmt(result.change_pct)}% compared with today
        </p>
      </div>

      <div className="h-56" role="img" aria-label={`Bar chart: ${fmt(request.co2_last_mt)} Mt now, ${fmt(result.co2_mt)} Mt in ${request.years_ahead} years`}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 24, right: 8, bottom: 0, left: 8 }}>
            <XAxis dataKey="name" tickLine={false} axisLine={{ stroke: 'var(--stone)' }} tick={{ fill: 'var(--soil)', fontSize: 13 }} />
            <YAxis hide domain={[0, 'auto']} />
            <Bar dataKey="value" radius={[8, 8, 0, 0]} isAnimationActive={false}>
              {data.map((d) => (
                <Cell key={d.name} fill={d.fill} />
              ))}
              <LabelList dataKey="value" position="top" formatter={fmt} fill="var(--soil)" fontSize={13} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {result.beyond_tested_horizon && (
        <AlertBanner variant="caution" title="Beyond the tested horizon">
          The model was only tested up to 12 years ahead. Treat this as a rough what-if.
        </AlertBanner>
      )}
      {result.note && !result.beyond_tested_horizon && <p className="text-sm text-river">{result.note}</p>}
      <p className="text-xs text-river-soft">
        Answered by {result.served_model} {result.served_version}
      </p>
    </div>
  );
}
