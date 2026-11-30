/**
 * Flat, stepped colour scale for temperature anomalies (degC), palette colours only.
 * Leaflet draws on a canvas, which cannot read CSS variables, so the palette values
 * are read once from :root.
 */
export const TEMP_BINS = [
  { max: -1.0, token: '--chart-deep', label: 'below −1.0' },
  { max: -0.5, token: '--chart-slate', label: '−1.0 to −0.5' },
  { max: -0.2, token: '--chart-mist', label: '−0.5 to −0.2' },
  { max: 0.2, token: '--stone', label: '−0.2 to +0.2' },
  { max: 0.5, token: '--sand', label: '+0.2 to +0.5' },
  { max: 1.0, token: '--clay', label: '+0.5 to +1.0' },
  { max: 1.5, token: '--terracotta', label: '+1.0 to +1.5' },
  { max: 2.5, token: '--rust', label: '+1.5 to +2.5' },
  { max: Infinity, token: '--earth', label: 'above +2.5' },
];

const cache = new Map();
export function cssVar(token) {
  if (!cache.has(token)) {
    const v = typeof window === 'undefined' ? '' : getComputedStyle(document.documentElement).getPropertyValue(token).trim();
    cache.set(token, v || '#999999');
  }
  return cache.get(token);
}

export function binFor(value) {
  if (value == null || Number.isNaN(value)) return null;
  return TEMP_BINS.find((b) => value <= b.max);
}

export const signedC = (v, digits = 2) =>
  v == null ? '–' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)} °C`;
