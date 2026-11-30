/**
 * Single source of truth for all four models served by src/api/main.py.
 * Keeps navigation, health status strip, overview, and model stubs in sync.
 */
export const MODELS = [
  {
    key: 'rain',
    code: 'Rain',
    label: 'Rainfall Outlook',
    shortLabel: 'Rainfall',
    route: '/rain',
    owner: 'Sharanya',
    endpoint: 'GET /rain/forecast',
    secondaryEndpoint: 'GET /rain/map',
    algorithm: 'LightGBM (rain_v2_3month_lgbm)',
    summary:
      'Three-month rainfall anomaly across the 0.25-degree India grid, measured against 1901–2002 normals.',
    highlights: [
      '4,927 grid points across India with 0.25-degree snapping',
      'Reports anomaly z-score, total mm, normal mm, and seasonal skill flags',
      'Read-only grid heatmap plus click-to-forecast lookup',
    ],
    supportsFrontendDemo: false,
    accentToken: 'river',
  },
  {
    key: 'm1',
    code: 'M1',
    label: 'Country Emissions',
    shortLabel: 'Country Emissions',
    route: '/country-emissions',
    owner: 'Sara',
    endpoint: 'POST /predict/country_emissions',
    algorithm: 'm1_country_emissions',
    summary:
      'Projects national CO2 emissions (Mt) from baseline emissions, population change, and per-capita income change.',
    highlights: [
      'Takes numeric baseline emissions (co2_last_mt) rather than a country selector',
      'Flags predictions extending beyond the tested forecast horizon (beyond_tested_horizon)',
      'Logs every inference to the shared Prometheus & Loki pipeline',
    ],
    contract: {
      request: [
        'co2_last_mt (float, required — e.g. 2800.0)',
        'population_change_pct (float, required — e.g. 8.0)',
        'income_change_pct (float, required — e.g. 60.0)',
        'years_ahead (int, required — e.g. 10)',
      ],
      response: ['co2_mt', 'change_pct', 'beyond_tested_horizon', 'note', 'served_model', 'served_version'],
      warningFlag: 'beyond_tested_horizon (caution banner when true)',
    },
    supportsFrontendDemo: true,
    accentToken: 'terracotta',
  },
  {
    key: 'm2',
    code: 'M2',
    label: 'CO₂ Growth',
    shortLabel: 'CO₂ Growth',
    route: '/co2-growth',
    owner: 'Sara',
    endpoint: 'POST /predict/co2_growth',
    algorithm: 'm2_co2_growth',
    summary:
      'Estimates annual atmospheric CO2 concentration rise (ppm) from global emissions and El Nino conditions.',
    highlights: [
      'Captures year-on-year atmospheric carbon accumulation (co2_growth_ppm)',
      'Supports optional ENSO drivers (nino34, nino34_lag1, defaulting to 0.0)',
      'Version-tracked through the shared model registry',
    ],
    contract: {
      request: [
        'total_emissions_gtc (float, required — e.g. 11.0)',
        'nino34 (float, optional, default 0.0)',
        'nino34_lag1 (float, optional, default 0.0)',
      ],
      response: ['co2_growth_ppm', 'note', 'served_model', 'served_version'],
      warningFlag: 'None (no boolean warning flags returned by M2)',
    },
    supportsFrontendDemo: true,
    accentToken: 'moss',
  },
  {
    key: 'm3',
    code: 'M3',
    label: 'India Temperature',
    shortLabel: 'India Temp',
    route: '/india-temperature',
    owner: 'Sara',
    endpoint: 'POST /predict/india_temperature',
    algorithm: 'm3_india_temperature',
    summary:
      'Predicts regional temperature anomaly (deg C) for a location in India, calendar month, and CO2 level.',
    highlights: [
      'Returns grid_square (e.g. "26.5_75.5"), matching rain\'s 1-degree cell_id',
      'Flags inputs exceeding trained CO2 levels (beyond_training_range)',
      'Supports optional ENSO lags and cumulative emissions (cum_emissions_gtco2)',
    ],
    contract: {
      request: [
        'lat, lon (float, required — e.g. 26.9, 75.8)',
        'year (int, required — e.g. 2030), month (int 1..12, required)',
        'co2_ppm (float, required — e.g. 440.0)',
        'nino_lag1, nino_lag3, nino_lag6, nino_prev12_mean (optional, default 0.0)',
        'cum_emissions_gtco2 (optional >= 0; required if a future champion needs it)',
      ],
      response: [
        'anomaly_degc',
        'grid_square',
        'co2_forcing_wm2',
        'beyond_training_range',
        'note',
        'served_model',
        'served_version',
      ],
      warningFlag: 'beyond_training_range (caution banner when true)',
    },
    supportsFrontendDemo: true,
    accentToken: 'rust',
  },
];

export const MODEL_BY_KEY = Object.fromEntries(MODELS.map((m) => [m.key, m]));

export const NAV_ITEMS = [
  { label: 'Overview', route: '/' },
  ...MODELS.map((m) => ({
    label: m.key === 'rain' ? m.label : `${m.label} (${m.code})`,
    shortLabel: m.shortLabel,
    route: m.route,
    key: m.key,
  })),
];
