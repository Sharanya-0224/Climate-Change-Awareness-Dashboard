import React, { useEffect, useState } from 'react';
import { postRainPredict } from '../../api/client';
import AlertBanner from '../common/AlertBanner';
import {
  INDIA_MAP_CONFIG,
  RAIN_TIME_FEATURE_FIELDS,
  formatSigned,
  getAnomalyBin,
} from './rainUtils';

const ORIGIN_MONTH_OPTIONS = [
  { value: 'all', label: 'All regions & seasons' },
  { value: 'regions', label: 'Regions only' },
  { value: 'seasons', label: 'Seasons only' },
  { value: '1', label: 'Origin Month: Jan (DJF)', season: 'DJF' },
  { value: '2', label: 'Origin Month: Feb (DJF)', season: 'DJF' },
  { value: '3', label: 'Origin Month: Mar (MAM)', season: 'MAM' },
  { value: '4', label: 'Origin Month: Apr (MAM)', season: 'MAM' },
  { value: '5', label: 'Origin Month: May (MAM)', season: 'MAM' },
  { value: '6', label: 'Origin Month: Jun (JJA)', season: 'JJA' },
  { value: '7', label: 'Origin Month: Jul (JJA)', season: 'JJA' },
  { value: '8', label: 'Origin Month: Aug (JJA)', season: 'JJA' },
  { value: '9', label: 'Origin Month: Sep (SON)', season: 'SON' },
  { value: '10', label: 'Origin Month: Oct (SON)', season: 'SON' },
  { value: '11', label: 'Origin Month: Nov (SON)', season: 'SON' },
  { value: '12', label: 'Origin Month: Dec (DJF)', season: 'DJF' },
];

function buildDefaultFeatures() {
  const initial = {};
  RAIN_TIME_FEATURE_FIELDS.forEach((f) => {
    initial[f.key] = f.defaultVal;
  });
  return initial;
}

function formatMetric(val) {
  if (val === null || val === undefined || val === '') return '—';
  const num = Number(val);
  return Number.isFinite(num) ? num.toFixed(4) : String(val);
}

function formatCI(low, high) {
  if (low === null || low === undefined || high === null || high === undefined) {
    return '—';
  }
  const lo = Number(low);
  const hi = Number(high);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return '—';
  return `[${lo.toFixed(4)}, ${hi.toFixed(4)}]`;
}

/**
 * Secondary section on the Rain tab:
 *  1. Live Regional & Seasonal Skill Table from GET /rain/model-info
 *  2. Collapsible Custom What-If Predictor wired to POST /rain/predict
 */
export default function RainModelDetails({
  modelInfo,
  selectedVersion = '',
  selectedLat,
  selectedLon,
  onCustomForecast,
}) {
  const skillRows = Array.isArray(modelInfo?.skill_table) ? modelInfo.skill_table : [];
  const [skillFilter, setSkillFilter] = useState('all');

  const [whatIfOpen, setWhatIfOpen] = useState(false);
  const [lat, setLat] = useState(selectedLat ?? 12.97);
  const [lon, setLon] = useState(selectedLon ?? 77.59);
  const [month, setMonth] = useState(6);
  const [features, setFeatures] = useState(buildDefaultFeatures);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState(null);
  const [customResult, setCustomResult] = useState(null);

  useEffect(() => {
    if (Number.isFinite(Number(selectedLat))) setLat(Number(selectedLat));
    if (Number.isFinite(Number(selectedLon))) setLon(Number(selectedLon));
  }, [selectedLat, selectedLon]);

  const filteredSkillRows = skillRows.filter((row) => {
    const group = String(row.group || '');
    if (skillFilter === 'all') return true;
    if (skillFilter === 'regions') return group.startsWith('region_');
    if (skillFilter === 'seasons') return group.startsWith('season_');
    const opt = ORIGIN_MONTH_OPTIONS.find((o) => o.value === skillFilter);
    if (!opt?.season) return true;
    return (
      group === 'overall' ||
      group.startsWith('region_') ||
      group === `season_${opt.season}`
    );
  });

  function handleFeatureChange(key, rawValue) {
    setFeatures((prev) => ({
      ...prev,
      [key]: rawValue === '' ? '' : Number(rawValue),
    }));
  }

  function handleResetFeatures() {
    setFeatures(buildDefaultFeatures());
    setCustomResult(null);
    setPredictError(null);
  }

  async function handleCustomPredict(e) {
    e.preventDefault();
    setPredicting(true);
    setPredictError(null);

    const payload = {
      lat: Number(lat),
      lon: Number(lon),
      month: Number(month),
    };
    RAIN_TIME_FEATURE_FIELDS.forEach((f) => {
      const val = features[f.key];
      payload[f.key] = val === '' || !Number.isFinite(Number(val)) ? 0.0 : Number(val);
    });

    try {
      const res = await postRainPredict(payload, {
        version: selectedVersion || undefined,
      });
      setCustomResult(res);
      onCustomForecast?.(res);
    } catch (err) {
      setPredictError(err.message || 'Custom prediction failed.');
      setCustomResult(null);
    } finally {
      setPredicting(false);
    }
  }

  return (
    <div className="space-y-10 pt-8 border-t border-earth/20">
      {/* 1. Live Regional & Seasonal Skill Table */}
      <section aria-label="Regional and seasonal validation skill" className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <p className="text-xs uppercase tracking-wider font-semibold text-earth">
              Validation Transparency
            </p>
            <h3 className="font-serif text-2xl sm:text-3xl text-forest font-semibold mt-0.5">
              Regional &amp; Seasonal Skill Breakdown
            </h3>
          </div>

          <div className="flex flex-wrap items-end gap-4">
            {modelInfo?.test_skill !== undefined && modelInfo?.test_skill !== null && (
              <p className="text-xs font-mono text-river pb-2">
                Overall test MSE skill: {formatMetric(modelInfo.test_skill)}
              </p>
            )}

            <div className="space-y-1">
              <label
                htmlFor="skill-filter-select"
                className="block text-[11px] uppercase tracking-wider font-semibold text-earth"
              >
                Filter by Origin Month / Group
              </label>
              <select
                id="skill-filter-select"
                value={skillFilter}
                onChange={(e) => setSkillFilter(e.target.value)}
                className="px-3 py-1.5 rounded-organic bg-cream text-forest text-xs font-medium border border-earth/25"
              >
                {ORIGIN_MONTH_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {modelInfo?.evaluation_status && (
          <AlertBanner variant="info" title="Package Evaluation Status">
            {modelInfo.evaluation_status}
          </AlertBanner>
        )}

        <p className="text-sm text-soil max-w-3xl">
          A group is marked <strong className="text-forest">Validated</strong> only when both
          validation skill is positive and the 95% test confidence interval stays above zero.
          Otherwise, predictions display the low-skill warning banner.
        </p>

        {filteredSkillRows.length === 0 ? (
          <p className="text-sm text-river">
            Skill table will populate automatically once <code className="font-mono">/rain/model-info</code> loads.
          </p>
        ) : (
          <div className="overflow-x-auto rounded-organic border border-earth/20 bg-stone/45">
            <table className="w-full text-left border-collapse text-xs sm:text-sm">
              <thead>
                <tr className="bg-stone text-earth uppercase tracking-wider text-[11px] border-b border-earth/20">
                  <th className="py-3 px-4 font-semibold">Group</th>
                  <th className="py-3 px-4 font-semibold">Covers</th>
                  <th className="py-3 px-4 font-semibold">Val Skill</th>
                  <th className="py-3 px-4 font-semibold">Test Skill</th>
                  <th className="py-3 px-4 font-semibold">95% Test CI</th>
                  <th className="py-3 px-4 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-earth/15 text-soil">
                {filteredSkillRows.map((row, idx) => {
                  const hasSkill = Boolean(row.has_skill);
                  return (
                    <tr key={`${row.group}-${idx}`} className="hover:bg-cream/60">
                      <td className="py-2.5 px-4 font-mono text-forest font-medium">
                        {row.group}
                      </td>
                      <td className="py-2.5 px-4 text-soil">{row.covers || '—'}</td>
                      <td className="py-2.5 px-4 font-mono">{formatMetric(row.val_skill)}</td>
                      <td className="py-2.5 px-4 font-mono">{formatMetric(row.test_skill)}</td>
                      <td className="py-2.5 px-4 font-mono">
                        {formatCI(row.test_lower_95, row.test_upper_95)}
                      </td>
                      <td className="py-2.5 px-4">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-pill text-xs font-medium ${
                            hasSkill
                              ? 'bg-moss text-cream'
                              : 'bg-sand text-soil border border-earth/25'
                          }`}
                        >
                          {hasSkill ? 'Validated' : 'Exploratory'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 2. Collapsible What-If Predictor (POST /rain/predict) */}
      <section aria-label="Custom climate scenario predictor" className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-stone/60 rounded-organic p-5 border border-earth/15">
          <div>
            <p className="text-xs uppercase tracking-wider font-semibold text-earth">
              Custom Scenario Explorer
            </p>
            <h3 className="font-serif text-2xl text-forest font-semibold mt-0.5">
              What-If Climate Feature Predictor
            </h3>
            <p className="text-xs sm:text-sm text-soil mt-1">
              Test custom antecedent rainfall, Nino 3.4, and Indian Ocean Dipole (DMI) anomalies
              via <code className="font-mono text-earth">POST /rain/predict</code>.
            </p>
          </div>

          <button
            type="button"
            aria-expanded={whatIfOpen}
            onClick={() => setWhatIfOpen((prev) => !prev)}
            className="px-4 py-2.5 rounded-organic bg-river text-cream text-sm font-medium hover:bg-deep-teal transition-colors shrink-0"
          >
            {whatIfOpen ? 'Hide Custom Form' : 'Open Custom Form'}
          </button>
        </div>

        {whatIfOpen && (
          <form
            onSubmit={handleCustomPredict}
            className="bg-stone/45 rounded-organic p-5 sm:p-6 border border-earth/20 space-y-6"
          >
            {/* Location & Origin Month */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="space-y-1">
                <label
                  htmlFor="whatif-lat"
                  className="block text-xs uppercase tracking-wider font-semibold text-earth"
                >
                  Latitude (°N)
                </label>
                <input
                  id="whatif-lat"
                  type="number"
                  step="any"
                  required
                  min={INDIA_MAP_CONFIG.latMin}
                  max={INDIA_MAP_CONFIG.latMax}
                  value={lat}
                  onChange={(e) => setLat(e.target.value)}
                  className="w-full px-3 py-2 rounded-organic bg-cream text-forest text-sm font-mono border border-earth/25"
                />
              </div>

              <div className="space-y-1">
                <label
                  htmlFor="whatif-lon"
                  className="block text-xs uppercase tracking-wider font-semibold text-earth"
                >
                  Longitude (°E)
                </label>
                <input
                  id="whatif-lon"
                  type="number"
                  step="any"
                  required
                  min={INDIA_MAP_CONFIG.lonMin}
                  max={INDIA_MAP_CONFIG.lonMax}
                  value={lon}
                  onChange={(e) => setLon(e.target.value)}
                  className="w-full px-3 py-2 rounded-organic bg-cream text-forest text-sm font-mono border border-earth/25"
                />
              </div>

              <div className="space-y-1">
                <label
                  htmlFor="whatif-month"
                  className="block text-xs uppercase tracking-wider font-semibold text-earth"
                >
                  Origin Month (1–12)
                </label>
                <input
                  id="whatif-month"
                  type="number"
                  required
                  min={1}
                  max={12}
                  value={month}
                  onChange={(e) => setMonth(e.target.value)}
                  className="w-full px-3 py-2 rounded-organic bg-cream text-forest text-sm font-mono border border-earth/25"
                />
              </div>
            </div>

            {/* 15 Climate & Antecedent Rain Features */}
            <div className="space-y-2">
              <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                15 Model Input Features (observed 1901–2025 bounds enforced)
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
                {RAIN_TIME_FEATURE_FIELDS.map((field) => (
                  <div key={field.key} className="space-y-1">
                    <label
                      htmlFor={`feat-${field.key}`}
                      className="block text-[11px] font-medium text-soil"
                    >
                      {field.label}
                    </label>
                    <input
                      id={`feat-${field.key}`}
                      type="number"
                      step={field.step}
                      min={field.min}
                      max={field.max}
                      required
                      value={features[field.key]}
                      onChange={(e) => handleFeatureChange(field.key, e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-cream text-forest text-xs font-mono border border-earth/25"
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="submit"
                disabled={predicting}
                className="px-5 py-2.5 rounded-organic bg-terracotta text-cream text-sm font-medium hover:bg-rust disabled:opacity-50 transition-colors"
              >
                {predicting ? 'Running Prediction...' : 'Run Custom Prediction'}
              </button>
              <button
                type="button"
                onClick={handleResetFeatures}
                className="px-4 py-2.5 rounded-organic bg-cream text-forest text-sm font-medium hover:bg-sand border border-earth/25 transition-colors"
              >
                Reset to 0.0
              </button>
            </div>

            {predictError && (
              <AlertBanner variant="error" title="Validation or prediction error">
                {predictError}
              </AlertBanner>
            )}

            {customResult && (
              <div className="bg-cream rounded-organic p-5 border border-earth/20 space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <p className="font-serif text-2xl text-forest font-semibold">
                    Custom Result — {customResult.state} ({customResult.months_covered})
                  </p>
                  <span className="text-xs font-mono text-river">
                    {getAnomalyBin(customResult.pred_z).label} (
                    {formatSigned(customResult.pred_z, 3, 'σ')})
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-4 text-sm">
                  <div>
                    <span className="text-xs text-earth block">Predicted Total</span>
                    <strong className="font-serif text-xl text-forest">
                      {customResult.pred_total_mm} mm
                    </strong>
                  </div>
                  <div>
                    <span className="text-xs text-earth block">1901–2002 Normal</span>
                    <strong className="font-serif text-xl text-river">
                      {customResult.normal_total_mm} mm
                    </strong>
                  </div>
                  <div>
                    <span className="text-xs text-earth block">Departure</span>
                    <strong className="font-serif text-xl text-rust">
                      {formatSigned(customResult.pred_anom_mm, 1, 'mm')}
                    </strong>
                  </div>
                </div>

                {customResult.has_skill === false && (
                  <AlertBanner variant="warning" title="Low seasonal predictability">
                    Low seasonal predictability for this region/season—treat as exploratory only.
                  </AlertBanner>
                )}
                {customResult.clipped_at_zero === true && (
                  <AlertBanner variant="info" title="Clipped at 0 mm">
                    Dry-season forecast clipped at 0 mm.
                  </AlertBanner>
                )}
              </div>
            )}
          </form>
        )}
      </section>
    </div>
  );
}