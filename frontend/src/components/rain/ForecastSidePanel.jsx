import React, { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import AlertBanner from '../common/AlertBanner';
import {
  clamp,
  formatSigned,
  getAnomalyBin,
  resolveThemeColor,
} from './rainUtils';

/**
 * Location Forecast Side Panel for Part B (Rainfall Outlook):
 *  - Explicit caveat banners (has_skill, clipped_at_zero, beyond_test_period)
 *  - Standardized anomaly (pred_z) horizontal gauge with plain-English label
 *  - Recharts bar chart comparing 1901–2002 normal_total_mm vs. pred_total_mm
 *  - Snapped coordinate, region, season, cell_id, and served model metadata
 */
export default function ForecastSidePanel({
  forecast,
  loading = false,
  error = null,
  locationLabel = '',
}) {
  const chartColors = useMemo(
    () => ({
      normal: resolveThemeColor('--river-soft'),
      forecast: resolveThemeColor('--terracotta'),
      axis: resolveThemeColor('--soil'),
      grid: resolveThemeColor('--stone'),
      tooltipBg: resolveThemeColor('--cream'),
      tooltipBorder: resolveThemeColor('--earth'),
    }),
    []
  );

  if (error) {
    return (
      <aside aria-label="Location rainfall forecast" className="space-y-4">
        <h2 className="font-serif text-2xl sm:text-3xl text-forest font-semibold">
          Location Forecast
        </h2>
        <AlertBanner variant="error" title="Forecast unavailable for this point">
          {error}
        </AlertBanner>
        <p className="text-xs text-soil leading-relaxed">
          Select one of the quick-jump cities or click inside the gridded landmass of India
          (within 0.25° of a grid cell).
        </p>
      </aside>
    );
  }

  if (loading && !forecast) {
    return (
      <aside
        aria-label="Location rainfall forecast"
        className="bg-stone/60 rounded-organic p-6 border border-earth/15 space-y-3"
      >
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">
          Fetching Forecast
        </p>
        <h2 className="font-serif text-2xl text-forest font-semibold">
          Loading 3-month rainfall outlook...
        </h2>
      </aside>
    );
  }

  if (!forecast) {
    return (
      <aside
        aria-label="Location rainfall forecast"
        className="bg-stone/60 rounded-organic p-6 border border-earth/15 space-y-3"
      >
        <h2 className="font-serif text-2xl text-forest font-semibold">
          Select a Location
        </h2>
        <p className="text-sm text-soil">
          Click any point on the India grid, choose a city quick-jump, or enter coordinates
          above to inspect the 3-month rainfall forecast.
        </p>
      </aside>
    );
  }

  const bin = getAnomalyBin(forecast.pred_z);
  // Map pred_z from [-2.0, +2.0] onto [0%, 100%] for the flat gauge marker
  const gaugePct = ((clamp(Number(forecast.pred_z), -2, 2) + 2) / 4) * 100;

  const chartData = [
    {
      name: '1901–2002 Normal',
      mm: Number(forecast.normal_total_mm) || 0,
      fill: chartColors.normal,
    },
    {
      name: '3-Month Forecast',
      mm: Number(forecast.pred_total_mm) || 0,
      fill: chartColors.forecast,
    },
  ];

  return (
    <aside
      aria-label="Location rainfall forecast"
      className={`bg-stone/65 rounded-organic p-5 sm:p-6 border border-earth/20 space-y-6 transition-opacity ${
        loading ? 'opacity-70' : 'opacity-100'
      }`}
    >
      {/* Header */}
      <div className="border-b border-earth/15 pb-4">
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">
          {forecast.months_covered} · {forecast.season} ({forecast.season_label})
        </p>
        <h2 className="font-serif text-2xl sm:text-3xl text-forest font-semibold mt-1">
          {locationLabel ? `${locationLabel} — ` : ''}
          {forecast.state}
        </h2>
        <p className="text-xs text-river mt-1">
          IMD Region: <span className="font-medium text-soil">{forecast.region}</span> · Snapped{' '}
          <span className="font-mono">
            {Number(forecast.point_lat).toFixed(2)}°N, {Number(forecast.point_lon).toFixed(2)}°E
          </span>{' '}
          ({forecast.distance_deg}° away)
        </p>
      </div>

      {/* Explicit Caveat Banners (always visible when triggered) */}
      {(forecast.has_skill === false ||
        forecast.clipped_at_zero === true ||
        forecast.beyond_test_period === true) && (
        <div className="space-y-2.5">
          {forecast.has_skill === false && (
            <AlertBanner variant="warning" title="Low seasonal predictability">
              Low seasonal predictability for this region/season (region skill:{' '}
              {forecast.has_skill_region ? 'yes' : 'no'}, season skill:{' '}
              {forecast.has_skill_season ? 'yes' : 'no'})—treat as exploratory only.
            </AlertBanner>
          )}
          {forecast.clipped_at_zero === true && (
            <AlertBanner variant="info" title="Clipped at 0 mm">
              Dry-season forecast clipped at 0 mm (rainfall cannot be negative).
            </AlertBanner>
          )}
          {forecast.beyond_test_period === true && (
            <AlertBanner variant="caution" title="Beyond tested period">
              Forecast origin is beyond the 2014–2025 unseen test period.
            </AlertBanner>
          )}
        </div>
      )}

      {/* Headline Totals */}
      <div className="grid grid-cols-3 gap-3 bg-cream rounded-organic p-4 border border-earth/15">
        <div>
          <p className="text-[11px] uppercase tracking-wider text-earth font-semibold">
            Forecast Total
          </p>
          <p className="font-serif text-2xl sm:text-3xl font-semibold text-forest mt-0.5">
            {forecast.pred_total_mm} <span className="text-sm font-sans font-normal">mm</span>
          </p>
        </div>
        <div>
          <p className="text-[11px] uppercase tracking-wider text-earth font-semibold">
            Normal (1901–2002)
          </p>
          <p className="font-serif text-2xl sm:text-3xl font-semibold text-river mt-0.5">
            {forecast.normal_total_mm} <span className="text-sm font-sans font-normal">mm</span>
          </p>
        </div>
        <div>
          <p className="text-[11px] uppercase tracking-wider text-earth font-semibold">
            Departure
          </p>
          <p className="font-serif text-2xl sm:text-3xl font-semibold text-rust mt-0.5">
            {formatSigned(forecast.pred_anom_mm, 1)}{' '}
            <span className="text-sm font-sans font-normal">mm</span>
          </p>
        </div>
      </div>

      {/* Standardized Anomaly Gauge (pred_z) */}
      <div className="space-y-2">
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-xs uppercase tracking-wider font-semibold text-earth">
            Standardized Anomaly (pred_z)
          </span>
          <span className="text-sm font-mono font-semibold text-forest">
            {formatSigned(forecast.pred_z, 3, 'σ')}
          </span>
        </div>

        <div className="relative h-4 rounded-pill bg-cream border border-earth/25 overflow-hidden">
          {/* Center 0.0σ normal tick */}
          <div
            aria-hidden="true"
            className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-soil/50 z-10"
          />
          {/* Active indicator bar from center to pred_z */}
          <div
            aria-hidden="true"
            className="absolute top-0 bottom-0 transition-all duration-300"
            style={{
              backgroundColor: bin.cssVar,
              left: gaugePct >= 50 ? '50%' : `${gaugePct}%`,
              width: `${Math.abs(gaugePct - 50)}%`,
            }}
          />
        </div>

        <div className="flex items-center justify-between text-[11px] text-earth">
          <span>-2.0σ (Drier)</span>
          <span className="font-semibold text-forest">{bin.label}</span>
          <span>+2.0σ (Wetter)</span>
        </div>
      </div>

      {/* Recharts Comparison Bar Chart */}
      <div className="space-y-2">
        <p className="text-xs uppercase tracking-wider font-semibold text-earth">
          3-Month Rainfall Comparison (mm)
        </p>
        <div className="h-48 w-full bg-cream rounded-organic p-3 border border-earth/15">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              margin={{ top: 10, right: 16, left: 0, bottom: 4 }}
              barSize={44}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={chartColors.grid} vertical={false} />
              <XAxis
                dataKey="name"
                tick={{ fill: chartColors.axis, fontSize: 12 }}
                axisLine={{ stroke: chartColors.grid }}
                tickLine={false}
              />
              <YAxis
                tick={{ fill: chartColors.axis, fontSize: 11 }}
                axisLine={false}
                tickLine={false}
                unit=" mm"
                width={58}
              />
              <Tooltip
                formatter={(value) => [`${Number(value).toFixed(1)} mm`, '3-Month Total']}
                contentStyle={{
                  backgroundColor: chartColors.tooltipBg,
                  borderColor: chartColors.tooltipBorder,
                  borderRadius: '0.75rem',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="mm" radius={[6, 6, 0, 0]}>
                {chartData.map((entry, idx) => (
                  <Cell key={`bar-${idx}`} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Metadata Footer */}
      <div className="pt-4 border-t border-earth/15 space-y-2 text-xs text-soil">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1">
          <p>
            <span className="text-earth">Shared 1° cell_id:</span>{' '}
            <code className="font-mono text-forest">{forecast.cell_id}</code>
          </p>
          <p>
            <span className="text-earth">Origin:</span>{' '}
            <span className="font-mono text-forest">
              {forecast.origin_year
                ? `${forecast.origin_year}-${String(forecast.origin_month).padStart(2, '0')}`
                : `Month ${forecast.origin_month} (custom)`}
            </span>
          </p>
          <p>
            <span className="text-earth">Model:</span>{' '}
            <span className="font-mono text-forest">{forecast.served_model}</span>
          </p>
          <p>
            <span className="text-earth">Version:</span>{' '}
            <span className="font-mono text-forest">v{forecast.served_version}</span>
          </p>
        </div>
        {forecast.note && (
          <p className="text-[11px] text-river leading-relaxed pt-1">{forecast.note}</p>
        )}
      </div>
    </aside>
  );
}