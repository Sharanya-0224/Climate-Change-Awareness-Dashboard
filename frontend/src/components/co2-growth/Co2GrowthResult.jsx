import React from 'react';
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from 'recharts';
import AlertBanner from '../common/AlertBanner';
import { MonsteraBlobDoodle } from '../common/Doodles';

const ppm = (v) => `${Number(v).toFixed(2)}`;
const signed = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;

/** M2 answer: the predicted rise, split into the emissions part and El Niño's part. */
export default function Co2GrowthResult({ result, split, year, error, splitError }) {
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
        <MonsteraBlobDoodle className="w-28 h-28" />
        <p className="max-w-xs">Choose a year or type your own values. The predicted CO₂ rise appears here.</p>
      </div>
    );
  }

  const neutral = split?.neutral_el_nino?.[0];
  const nino = split?.el_nino_part?.[0];
  const bars = [
    split && { name: 'Emissions alone', value: neutral, fill: 'var(--chart-slate)' },
    { name: 'With El Niño', value: result.co2_growth_ppm, fill: 'var(--terracotta)' },
    year && { name: `Measured ${year.year}`, value: year.growth_ppm, fill: 'var(--chart-deep)' },
  ].filter(Boolean);

  return (
    <div className="space-y-5" aria-live="polite">
      <div>
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">Predicted rise of CO₂ in the air</p>
        <p className="font-serif text-5xl font-semibold text-forest mt-1">
          {ppm(result.co2_growth_ppm)} <span className="text-2xl text-earth">ppm this year</span>
        </p>
      </div>

      {split ? (
        <dl className="space-y-1.5 text-soil">
          <div className="flex justify-between gap-6 max-w-sm">
            <dt>From human emissions (El Niño neutral)</dt>
            <dd className="font-semibold">{ppm(neutral)} ppm</dd>
          </div>
          <div className="flex justify-between gap-6 max-w-sm">
            <dt>El Niño this year and last (natural)</dt>
            <dd className={`font-semibold ${nino >= 0 ? 'text-rust' : 'text-pine-sage'}`}>{signed(nino)} ppm</dd>
          </div>
        </dl>
      ) : (
        splitError && <p className="text-sm text-river-soft">Natural vs human split unavailable: {splitError}</p>
      )}

      <div className="h-44" role="img" aria-label="Bar chart comparing the emissions-only rise, the rise with El Niño, and the measured rise">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={bars} layout="vertical" margin={{ top: 0, right: 48, bottom: 0, left: 8 }}>
            <XAxis type="number" hide domain={[0, 'auto']} />
            <YAxis type="category" dataKey="name" width={120} tickLine={false} axisLine={false}
              tick={{ fill: 'var(--soil)', fontSize: 13 }} />
            <Bar dataKey="value" radius={[0, 8, 8, 0]} isAnimationActive={false} barSize={22}>
              {bars.map((b) => (
                <Cell key={b.name} fill={b.fill} />
              ))}
              <LabelList dataKey="value" position="right" formatter={ppm} fill="var(--soil)" fontSize={13} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {result.note && <p className="text-sm text-river">{result.note}</p>}
      <p className="text-xs text-river-soft">
        Answered by {result.served_model} {result.served_version}
      </p>
    </div>
  );
}
