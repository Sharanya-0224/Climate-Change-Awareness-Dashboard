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
 * Rain Tab — Part B (Multi-Version Rainfall Outlook):
 *  - Dynamic Model Version selector (v1, v2, @champion)
 *  - Origin month selector, quick-jump Indian cities, and manual Lat/Lon inputs
 *  - Interactive India 0.25-degree anomaly map (GET /rain/map?stride=2&version=...)
 *  - Location forecast side panel with caveat banners, pred_z gauge, and Recharts bars
 *  - Live regional/seasonal skill table and collapsible POST /rain/predict what-if form
 */
export default function RainTab() {
  const { health } = useOutletContext();
  const model = MODEL_BY_KEY.rain;
  const rainHealth = health?.models?.rain;

  // Package metadata, available versions, and available origins from GET /rain/model-info
  const [modelInfo, setModelInfo] = useState(null);
  const [infoError, setInfoError] = useState(null);
  const [infoReady, setInfoReady] = useState(false);

  // Active inputs: model version ("1", "2"), origin month ("YYYY-MM"), and location
  const [selectedVersion, setSelectedVersion] = useState('');
  const [selectedOrigin, setSelectedOrigin] = useState('');
  const [location, setLocation] = useState(() => ({
    lat: QUICK_CITIES[0].lat,
    lon: QUICK_CITIES[0].lon,
    label: QUICK_CITIES[0].name,
  }));

  // Map grid state (GET /rain/map?stride=2&version=...)
  const [mapData, setMapData] = useState(null);
  const [mapLoading, setMapLoading] = useState(false);
  const [mapError, setMapError] = useState(null);

  // Location forecast state (GET /rain/forecast?version=...)
  const [forecast, setForecast] = useState(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState(null);

  // 1. Load metadata, skill_table, and origins for the active version (defaults to @champion)
  useEffect(() => {
    const controller = new AbortController();
    fetchRainModelInfo({ version: selectedVersion || undefined }, controller.signal)
      .then((res) => {
        setModelInfo(res);
        setInfoError(null);

        const resolvedVer =
          res?.served_version !== undefined && res?.served_version !== null
            ? String(res.served_version)
            : res?.champion_version || '';
        if (!selectedVersion && resolvedVer) {
          setSelectedVersion(resolvedVer);
        }

        const origins = res?.available_origins || [];
        setSelectedOrigin((prev) => {
          if (prev && origins.includes(prev)) return prev;
          return origins.length > 0 ? origins[origins.length - 1] : '';
        });
        setInfoReady(true);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setInfoError(err.message);
        setInfoReady(true);
      });
    return () => controller.abort();
  }, [selectedVersion]);

  // 2. Fetch India 0.25-degree grid anomalies whenever version or origin changes
  useEffect(() => {
    if (!infoReady || !selectedOrigin) return undefined;
    const controller = new AbortController();
    const { year, month } = parseOrigin(selectedOrigin);

    setMapLoading(true);
    setMapError(null);

    fetchRainMap(
      { year, month, stride: 2, version: selectedVersion || undefined },
      controller.signal
    )
      .then((res) => {
        setMapData(res);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setMapError(err.message || 'Could not load India rainfall grid.');
      })
      .finally(() => {
        setMapLoading(false);
      });

    return () => controller.abort();
  }, [infoReady, selectedVersion, selectedOrigin]);

  // 3. Fetch point forecast whenever version, origin, or location changes
  useEffect(() => {
    if (!infoReady || !selectedOrigin) return undefined;
    const controller = new AbortController();
    const { year, month } = parseOrigin(selectedOrigin);

    setForecastLoading(true);
    setForecastError(null);

    fetchRainForecast(
      {
        lat: location.lat,
        lon: location.lon,
        year,
        month,
        version: selectedVersion || undefined,
      },
      controller.signal
    )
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
  }, [infoReady, selectedVersion, selectedOrigin, location.lat, location.lon]);

  function handleVersionChange(nextVersion) {
    setInfoReady(false);
    setSelectedVersion(nextVersion);
  }

  function handleSelectLocation({ lat, lon, label }) {
    setLocation({
      lat,
      lon,
      label: label !== undefined ? label : findNearbyCityLabel(lat, lon),
    });
  }

  const origins = modelInfo?.available_origins || mapData?.available_origins || [];
  const versions = modelInfo?.available_versions || mapData?.available_versions || [];
  const championVersion =
    modelInfo?.champion_version || mapData?.champion_version || '';
  const activeVersionLabel =
    modelInfo?.served_version ?? rainHealth?.version ?? 'pending';
  const isChampionSelected =
    championVersion && String(activeVersionLabel) === String(championVersion);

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
              <span className="text-cream/75">Viewing Version:</span>{' '}
              <span className="font-medium text-cream">
                v{activeVersionLabel}
                {isChampionSelected ? ' (Champion)' : ''}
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

        {/* Controls Bar: Version selector, Origin selector, manual Lat/Lon, quick-jump cities */}
        <RainControlsBar
          versions={versions}
          championVersion={championVersion}
          selectedVersion={selectedVersion}
          onVersionChange={handleVersionChange}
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
          selectedVersion={selectedVersion}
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