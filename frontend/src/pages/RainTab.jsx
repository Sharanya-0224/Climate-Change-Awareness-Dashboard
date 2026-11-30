import React, { useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import {
  fetchRainForecast,
  fetchRainMap,
  fetchRainModelInfo,
} from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import AlertBanner from '../components/common/AlertBanner';
import DemoTriggerPanel from '../components/common/DemoTriggerPanel';
import RainControlsBar from '../components/rain/RainControlsBar';
import RainAnomalyMap from '../components/rain/RainAnomalyMap';
import ForecastSidePanel from '../components/rain/ForecastSidePanel';
import RainModelDetails from '../components/rain/RainModelDetails';
import { QUICK_CITIES, parseOrigin } from '../components/rain/rainUtils';

function findNearbyCityLabel(lat, lon) {
  const match = QUICK_CITIES.find(
    (c) => Math.abs(c.lat - Number(lat)) < 0.15 && Math.abs(c.lon - Number(lon)) < 0.15
  );
  return match ? match.name : '';
}

/**
 * Rain Tab — Part B (Complete Rainfall Outlook):
 *  - Dynamic origin selector, quick-jump Indian cities, and manual Lat/Lon inputs
 *  - Interactive India 0.25-degree anomaly map (GET /rain/map?stride=2)
 *  - Location forecast side panel with caveat banners, pred_z gauge, and Recharts bars
 *  - Live regional/seasonal skill table and collapsible POST /rain/predict what-if form
 */
export default function RainTab() {
  const { health } = useOutletContext();
  const model = MODEL_BY_KEY.rain;
  const rainHealth = health?.models?.rain;

  // Package metadata & available origins from GET /rain/model-info
  const [modelInfo, setModelInfo] = useState(null);
  const [infoError, setInfoError] = useState(null);
  const [infoReady, setInfoReady] = useState(false);

  // Active inputs: origin month ("YYYY-MM") and target location (defaults to Bengaluru)
  const [selectedOrigin, setSelectedOrigin] = useState('');
  const [location, setLocation] = useState(() => ({
    lat: QUICK_CITIES[0].lat,
    lon: QUICK_CITIES[0].lon,
    label: QUICK_CITIES[0].name,
  }));

  // Map grid state (GET /rain/map?stride=2)
  const [mapData, setMapData] = useState(null);
  const [mapLoading, setMapLoading] = useState(false);
  const [mapError, setMapError] = useState(null);

  // Location forecast state (GET /rain/forecast)
  const [forecast, setForecast] = useState(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState(null);

  // 1. Load live model metadata and available origins on mount
  useEffect(() => {
    const controller = new AbortController();
    fetchRainModelInfo(controller.signal)
      .then((res) => {
        setModelInfo(res);
        setInfoError(null);
        const origins = res?.available_origins || [];
        if (origins.length > 0) {
          setSelectedOrigin(origins[origins.length - 1]);
        }
        setInfoReady(true);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setInfoError(err.message);
        setInfoReady(true);
      });
    return () => controller.abort();
  }, []);

  // 2. Fetch India 0.25-degree grid anomalies whenever the selected origin changes
  useEffect(() => {
    if (!infoReady) return undefined;
    const controller = new AbortController();
    const { year, month } = parseOrigin(selectedOrigin);

    setMapLoading(true);
    setMapError(null);

    fetchRainMap({ year, month, stride: 2 }, controller.signal)
      .then((res) => {
        setMapData(res);
        if (!selectedOrigin && res?.origin_year && res?.origin_month) {
          setSelectedOrigin(
            `${res.origin_year}-${String(res.origin_month).padStart(2, '0')}`
          );
        }
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setMapError(err.message || 'Could not load India rainfall grid.');
      })
      .finally(() => {
        setMapLoading(false);
      });

    return () => controller.abort();
  }, [infoReady, selectedOrigin]);

  // 3. Fetch point forecast whenever location or selected origin changes
  useEffect(() => {
    if (!infoReady) return undefined;
    const controller = new AbortController();
    const { year, month } = parseOrigin(selectedOrigin);

    setForecastLoading(true);
    setForecastError(null);

    fetchRainForecast({ lat: location.lat, lon: location.lon, year, month }, controller.signal)
      .then((res) => {
        setForecast(res);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setForecastError(err.message || 'Could not fetch rainfall forecast.');
      })
      .finally(() => {
        setForecastLoading(false);
      });

    return () => controller.abort();
  }, [infoReady, selectedOrigin, location.lat, location.lon]);

  function handleSelectLocation({ lat, lon, label }) {
    setLocation({
      lat,
      lon,
      label: label !== undefined ? label : findNearbyCityLabel(lat, lon),
    });
  }

  const origins = modelInfo?.available_origins || mapData?.available_origins || [];

  return (
    <div className="reveal-soft">
      {/* Header band */}
      <SectionBand mood="river" innerClassName="py-10 sm:py-14">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div className="max-w-2xl">
            <p className="text-xs uppercase tracking-widest text-sand font-semibold">
              3-Month Seasonal Outlook · India 0.25° Grid
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-semibold text-cream mt-2">
              {model.label}
            </h1>
            <p className="mt-3 text-cream/90 text-base sm:text-lg leading-relaxed">
              {model.summary}
            </p>
          </div>

          <div className="text-sm text-sand space-y-1 shrink-0">
            <p>
              <span className="text-cream/75">Served Model:</span>{' '}
              <span className="font-medium text-cream">
                {modelInfo?.served_model || rainHealth?.name || 'rain_v2_3month_lgbm'}
              </span>
            </p>
            <p>
              <span className="text-cream/75">Version:</span>{' '}
              <span className="font-medium text-cream">
                {modelInfo?.served_version ?? rainHealth?.version ?? 'pending'}
              </span>
            </p>
            <p>
              <span className="text-cream/75">Active Window:</span>{' '}
              <span className="font-medium text-cream">
                {forecast?.months_covered || mapData?.months_covered || 'Latest available'}
              </span>
            </p>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="river-to-cream" />

      {/* Main Interactive Workspace */}
      <SectionBand mood="cream" innerClassName="py-10 sm:py-14 space-y-8">
        {infoError && (
          <AlertBanner variant="error" title="Could not fetch /rain/model-info">
            {infoError}
          </AlertBanner>
        )}

        {/* Controls Bar: Origin selector, manual Lat/Lon, quick-jump cities, legend */}
        <RainControlsBar
          origins={origins}
          selectedOrigin={selectedOrigin}
          onOriginChange={setSelectedOrigin}
          lat={location.lat}
          lon={location.lon}
          onSelectLocation={handleSelectLocation}
          loading={forecastLoading}
        />

        {/* Split View: Interactive Leaflet Map (7 cols) + Location Forecast Panel (5 cols) */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-7">
            <RainAnomalyMap
              mapData={mapData}
              mapLoading={mapLoading}
              mapError={mapError}
              selectedLat={location.lat}
              selectedLon={location.lon}
              forecast={forecast}
              onSelectLocation={handleSelectLocation}
            />
          </div>

          <div className="lg:col-span-5">
            <ForecastSidePanel
              forecast={forecast}
              loading={forecastLoading}
              error={forecastError}
              locationLabel={location.label}
            />
          </div>
        </div>

        {/* Live Skill Table + Collapsible POST /rain/predict What-If Predictor */}
        <RainModelDetails
          modelInfo={modelInfo}
          selectedLat={location.lat}
          selectedLon={location.lon}
          onCustomForecast={setForecast}
        />

        {/* Read-only terminal monitoring note (from Part A) */}
        <DemoTriggerPanel modelKey="rain" modelLabel={model.label} />
      </SectionBand>

      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}