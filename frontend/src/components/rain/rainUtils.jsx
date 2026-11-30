/**
 * Shared constants and pure helpers for Part B (Rainfall Outlook).
 * All colors reference :root CSS variables from src/styles/theme.css — no hardcoded hex values.
 */

export const INDIA_MAP_CONFIG = {
  center: [22.2, 80.5],
  zoom: 5,
  minZoom: 4,
  maxZoom: 10,
  latMin: 6,
  latMax: 38,
  lonMin: 66,
  lonMax: 100,
};

export const QUICK_CITIES = [
  { name: 'Bengaluru', lat: 12.97, lon: 77.59 },
  { name: 'Mumbai', lat: 19.08, lon: 72.88 },
  { name: 'Delhi', lat: 28.61, lon: 77.21 },
  { name: 'Chennai', lat: 13.08, lon: 80.27 },
  { name: 'Kolkata', lat: 22.57, lon: 88.36 },
  { name: 'Guwahati', lat: 26.14, lon: 91.74 },
];

export const ANOMALY_SCALE = [
  {
    id: 'much-drier',
    label: 'Much drier than normal',
    shortLabel: '< -1.0σ',
    min: -Infinity,
    max: -1.0,
    token: '--rust',
    cssVar: 'var(--rust)',
  },
  {
    id: 'drier',
    label: 'Drier than normal',
    shortLabel: '-1.0 to -0.5σ',
    min: -1.0,
    max: -0.5,
    token: '--terracotta',
    cssVar: 'var(--terracotta)',
  },
  {
    id: 'slightly-drier',
    label: 'Slightly drier',
    shortLabel: '-0.5 to -0.15σ',
    min: -0.5,
    max: -0.15,
    token: '--clay',
    cssVar: 'var(--clay)',
  },
  {
    id: 'near-normal',
    label: 'Near normal',
    shortLabel: '-0.15 to +0.15σ',
    min: -0.15,
    max: 0.15,
    token: '--sage-light',
    cssVar: 'var(--sage-light)',
  },
  {
    id: 'slightly-wetter',
    label: 'Slightly wetter',
    shortLabel: '+0.15 to +0.5σ',
    min: 0.15,
    max: 0.5,
    token: '--pine-sage',
    cssVar: 'var(--pine-sage)',
  },
  {
    id: 'wetter',
    label: 'Wetter than normal',
    shortLabel: '+0.5 to +1.0σ',
    min: 0.5,
    max: 1.0,
    token: '--river',
    cssVar: 'var(--river)',
  },
  {
    id: 'much-wetter',
    label: 'Much wetter than normal',
    shortLabel: '> +1.0σ',
    min: 1.0,
    max: Infinity,
    token: '--deep-teal',
    cssVar: 'var(--deep-teal)',
  },
];

const _cssCache = new Map();

/**
 * Resolves a :root CSS custom property (e.g. "--terracotta") to its computed color
 * for Canvas/SVG libraries like Leaflet and Recharts without hardcoding hex codes.
 */
export function resolveThemeColor(token) {
  if (typeof window === 'undefined') return `var(${token})`;
  if (_cssCache.has(token)) return _cssCache.get(token);
  const value = getComputedStyle(document.documentElement).getPropertyValue(token).trim();
  const resolved = value || `var(${token})`;
  if (value) _cssCache.set(token, resolved);
  return resolved;
}

export function getAnomalyBin(predZ) {
  const z = Number(predZ);
  if (!Number.isFinite(z)) return ANOMALY_SCALE[3];
  for (const bin of ANOMALY_SCALE) {
    if (z >= bin.min && z < bin.max) return bin;
  }
  return z < 0 ? ANOMALY_SCALE[0] : ANOMALY_SCALE[ANOMALY_SCALE.length - 1];
}

export function getAnomalyColor(predZ) {
  return resolveThemeColor(getAnomalyBin(predZ).token);
}

const MONTH_ABBR = [
  'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
];

export function parseOrigin(originStr) {
  if (!originStr || typeof originStr !== 'string') return { year: undefined, month: undefined };
  const [y, m] = originStr.split('-').map(Number);
  if (!Number.isInteger(y) || !Number.isInteger(m)) return { year: undefined, month: undefined };
  return { year: y, month: m };
}

export function formatOriginLabel(originStr) {
  const { year, month } = parseOrigin(originStr);
  if (!year || !month || month < 1 || month > 12) return originStr || '';
  return `${MONTH_ABBR[month - 1]} ${year} (${originStr})`;
}

export function formatSigned(value, decimals = 1, unit = '') {
  const num = Number(value);
  if (!Number.isFinite(num)) return '—';
  const sign = num > 0 ? '+' : '';
  return `${sign}${num.toFixed(decimals)}${unit ? ` ${unit}` : ''}`;
}

export function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

/**
 * Exact 15 time features and validation bounds from RainPredictRequest in src/api/rain_router.py.
 */
export const RAIN_TIME_FEATURE_FIELDS = [
  { key: 'rain_z_t', label: 'Rain z (month t)', min: -5, max: 80, step: 0.1, defaultVal: 0.0 },
  { key: 'rain_z_lag1', label: 'Rain z (lag 1)', min: -5, max: 80, step: 0.1, defaultVal: 0.0 },
  { key: 'rain_z_roll3', label: 'Rain z (3m roll)', min: -4, max: 30, step: 0.1, defaultVal: 0.0 },
  { key: 'rain_z_roll6', label: 'Rain z (6m roll)', min: -4, max: 15, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_t', label: 'Nino 3.4 (t)', min: -3.5, max: 3.5, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_lag1', label: 'Nino 3.4 (lag 1)', min: -3.5, max: 3.5, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_lag2', label: 'Nino 3.4 (lag 2)', min: -3.5, max: 3.5, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_lag3', label: 'Nino 3.4 (lag 3)', min: -3.5, max: 3.5, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_mean3', label: 'Nino 3.4 (3m mean)', min: -3.5, max: 3.5, step: 0.1, defaultVal: 0.0 },
  { key: 'nino34_chg3', label: 'Nino 3.4 (3m change)', min: -3, max: 3, step: 0.1, defaultVal: 0.0 },
  { key: 'dmi_t', label: 'DMI (t)', min: -2.5, max: 2.5, step: 0.1, defaultVal: 0.0 },
  { key: 'dmi_lag1', label: 'DMI (lag 1)', min: -2.5, max: 2.5, step: 0.1, defaultVal: 0.0 },
  { key: 'dmi_lag2', label: 'DMI (lag 2)', min: -2.5, max: 2.5, step: 0.1, defaultVal: 0.0 },
  { key: 'dmi_lag3', label: 'DMI (lag 3)', min: -2.5, max: 2.5, step: 0.1, defaultVal: 0.0 },
  { key: 'dmi_mean3', label: 'DMI (3m mean)', min: -2.5, max: 2.5, step: 0.1, defaultVal: 0.0 },
];