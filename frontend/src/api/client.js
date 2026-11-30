/**
 * Centralized API client for the Climate Change Awareness FastAPI service.
 * Uses VITE_API_BASE_URL when set (e.g. Render), falling back to the Vite
 * dev proxy (/api -> http://localhost:8000) so local dev never hits CORS issues.
 */

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
export const API_BASE_URL = RAW_BASE || '/api';
export const GRAFANA_URL = (import.meta.env.VITE_GRAFANA_URL || '').trim();

export class ApiError extends Error {
  constructor(message, { status = 0, detail = null, endpoint = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.endpoint = endpoint;
  }
}

function buildQuery(params = {}) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') {
      qs.set(key, String(value));
    }
  });
  const str = qs.toString();
  return str ? `?${str}` : '';
}

function extractErrorDetail(payload, status) {
  if (!payload) return `Request failed with status ${status}`;
  if (typeof payload.detail === 'string') return payload.detail;
  if (Array.isArray(payload.detail)) {
    return payload.detail
      .map((item) => {
        const loc = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : '';
        return loc ? `${loc}: ${item.msg}` : item.msg;
      })
      .join('; ');
  }
  return `Request failed with status ${status}`;
}

export async function apiRequest(path, { method = 'GET', params, body, headers = {}, signal } = {}) {
  const url = `${API_BASE_URL}${path}${buildQuery(params)}`;
  const reqHeaders = { Accept: 'application/json', ...headers };

  const options = { method, headers: reqHeaders, signal };
  if (body !== undefined) {
    reqHeaders['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new ApiError(
      'Unable to reach the Climate API server. Check that FastAPI is running on port 8000.',
      { status: 0, endpoint: path }
    );
  }

  let payload = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    const detail = extractErrorDetail(payload, response.status);
    const friendly =
      response.status === 503
        ? `Model temporarily unavailable: ${detail}`
        : response.status === 422
          ? `Invalid input: ${detail}`
          : detail;
    throw new ApiError(friendly, {
      status: response.status,
      detail,
      endpoint: path,
    });
  }

  return payload;
}

/**
 * Normalizes GET /health from src/api/main.py.
 * Note: main.py reports each model with { name, version, source } where
 * source === "not loaded" indicates an unloaded model.
 */
export async function fetchHealth(signal) {
  const raw = await apiRequest('/health', { signal });
  const rawModels = raw?.models || {};

  const normalized = {};
  Object.entries(rawModels).forEach(([key, entry]) => {
    const source = entry?.source || 'unknown';
    const loaded =
      typeof entry?.loaded === 'boolean'
        ? entry.loaded
        : source.toLowerCase() !== 'not loaded';
    normalized[key] = {
      name: entry?.name || key,
      version: entry?.version ?? null,
      source,
      loaded,
    };
  });

  return {
    status: raw?.status || 'unknown',
    models: normalized,
    checkedAt: new Date().toISOString(),
  };
}

// ---------------------------------------------------------------------------
// Rain model endpoints (Sharanya — Part B uses these directly)
// ---------------------------------------------------------------------------
export function fetchRainForecast({ lat, lon, year, month, version, scenario } = {}, signal) {
  const headers = scenario ? { 'X-Scenario': scenario } : {};
  return apiRequest('/rain/forecast', {
    params: { lat, lon, year, month, version },
    headers,
    signal,
  });
}

export function fetchRainMap({ year, month, stride = 2, version } = {}, signal) {
  return apiRequest('/rain/map', {
    params: { year, month, stride, version },
    signal,
  });
}

export function fetchRainModelInfo({ version } = {}, signal) {
  return apiRequest('/rain/model-info', {
    params: { version },
    signal,
  });
}

export function postRainPredict(payload, { version, scenario } = {}, signal) {
  const headers = scenario ? { 'X-Scenario': scenario } : {};
  return apiRequest('/rain/predict', {
    method: 'POST',
    params: { version },
    body: payload,
    headers,
    signal,
  });
}

// ---------------------------------------------------------------------------
// M1–M3 endpoints (ready for Sara's tabs)
// ---------------------------------------------------------------------------
export function postCountryEmissions(payload, { scenario } = {}, signal) {
  const headers = scenario ? { 'X-Scenario': scenario } : {};
  return apiRequest('/predict/country_emissions', {
    method: 'POST',
    body: payload,
    headers,
    signal,
  });
}

export function postCo2Growth(payload, { scenario } = {}, signal) {
  const headers = scenario ? { 'X-Scenario': scenario } : {};
  return apiRequest('/predict/co2_growth', {
    method: 'POST',
    body: payload,
    headers,
    signal,
  });
}

export function postIndiaTemperature(payload, { scenario } = {}, signal) {
  const headers = scenario ? { 'X-Scenario': scenario } : {};
  return apiRequest('/predict/india_temperature', {
    method: 'POST',
    body: payload,
    headers,
    signal,
  });
}
