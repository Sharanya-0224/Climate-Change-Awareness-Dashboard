import React, { useEffect, useMemo } from 'react';
import {
  CircleMarker,
  MapContainer,
  TileLayer,
  Tooltip,
  useMap,
  useMapEvents,
} from 'react-leaflet';
import AlertBanner from '../common/AlertBanner';
import {
  INDIA_MAP_CONFIG,
  formatSigned,
  getAnomalyBin,
  getAnomalyColor,
  resolveThemeColor,
} from './rainUtils';

function MapClickHandler({ onSelectLocation }) {
  useMapEvents({
    click(e) {
      const lat = Number(e.latlng.lat.toFixed(4));
      const lon = Number(e.latlng.lng.toFixed(4));
      onSelectLocation?.({ lat, lon });
    },
  });
  return null;
}

function MapViewportSync({ targetLat, targetLon }) {
  const map = useMap();

  useEffect(() => {
    if (!Number.isFinite(targetLat) || !Number.isFinite(targetLon)) return;
    const nextZoom = Math.max(map.getZoom(), 6);
    map.setView([targetLat, targetLon], nextZoom, { animate: true });
  }, [map, targetLat, targetLon]);

  return null;
}

/**
 * Interactive India 0.25-degree anomaly map powered by GET /rain/map?stride=2.
 * Uses Canvas-backed CircleMarkers so ~2,464 grid cells render smoothly and
 * avoids broken default marker PNG paths in Vite.
 */
export default function RainAnomalyMap({
  mapData,
  mapLoading = false,
  mapError = null,
  selectedLat,
  selectedLon,
  forecast,
  onSelectLocation,
}) {
  const points = mapData?.points || [];

  const markerStyles = useMemo(() => {
    const forest = resolveThemeColor('--forest');
    const cream = resolveThemeColor('--cream');
    const rust = resolveThemeColor('--rust');
    return { forest, cream, rust };
  }, []);

  const activeLat = forecast?.point_lat ?? selectedLat;
  const activeLon = forecast?.point_lon ?? selectedLon;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="font-serif text-2xl sm:text-3xl text-forest font-semibold">
            India 0.25° Seasonal Anomaly Grid
          </h2>
          <p className="text-xs sm:text-sm text-soil">
            Click anywhere on the landmass to snap to the nearest grid point and inspect its
            3-month forecast.
          </p>
        </div>

        {mapData && (
          <p className="text-xs font-mono text-river">
            {mapData.months_covered} · {points.length.toLocaleString()} plotted points
          </p>
        )}
      </div>

      {mapError && (
        <AlertBanner variant="error" title="Could not load rainfall grid">
          {mapError}
        </AlertBanner>
      )}

      <div className="relative rounded-organic overflow-hidden border border-earth/25 bg-stone">
        {mapLoading && (
          <div
            role="status"
            className="absolute top-3 right-3 z-[1000] px-3 py-1.5 rounded-pill bg-deep-teal text-cream text-xs font-medium"
          >
            Updating grid...
          </div>
        )}

        <MapContainer
          center={[22.5, 82.5]}
          zoom={INDIA_MAP_CONFIG.zoom}
          minZoom={INDIA_MAP_CONFIG.minZoom}
          maxZoom={INDIA_MAP_CONFIG.maxZoom}
          preferCanvas={true}
          scrollWheelZoom={true}
          className="w-full h-[540px] sm:h-[660px] lg:h-[720px] z-0"
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            opacity={0.72}
          />

          <MapClickHandler onSelectLocation={onSelectLocation} />
          <MapViewportSync targetLat={selectedLat} targetLon={selectedLon} />

          {points.map((pt, idx) => {
            const fillColor = getAnomalyColor(pt.pred_z);
            const bin = getAnomalyBin(pt.pred_z);

            return (
              <CircleMarker
                key={`${pt.lat}-${pt.lon}-${idx}`}
                center={[pt.lat, pt.lon]}
                radius={4.5}
                pathOptions={{
                  fillColor,
                  fillOpacity: 0.86,
                  color: fillColor,
                  weight: 0.5,
                }}
                eventHandlers={{
                  click: (e) => {
                    if (e.originalEvent) {
                      e.originalEvent.stopPropagation();
                    }
                    onSelectLocation?.({ lat: pt.lat, lon: pt.lon });
                  },
                }}
              >
                <Tooltip direction="top" offset={[0, -4]}>
                  <div className="text-xs leading-snug space-y-0.5">
                    <p className="font-semibold">
                      {pt.state} ({pt.region})
                    </p>
                    <p>
                      {pt.lat.toFixed(2)}°N, {pt.lon.toFixed(2)}°E
                    </p>
                    <p>
                      Anomaly: <strong>{formatSigned(pt.pred_z, 2, 'σ')}</strong> ({bin.label})
                    </p>
                    <p>
                      Forecast: <strong>{pt.pred_total_mm} mm</strong> (normal{' '}
                      {pt.normal_total_mm} mm)
                    </p>
                  </div>
                </Tooltip>
              </CircleMarker>
            );
          })}

          {/* Selected / snapped location ring */}
          {Number.isFinite(activeLat) && Number.isFinite(activeLon) && (
            <CircleMarker
              center={[activeLat, activeLon]}
              radius={8.5}
              pathOptions={{
                color: markerStyles.forest,
                weight: 2.5,
                fillColor: markerStyles.cream,
                fillOpacity: 0.92,
              }}
            >
              <Tooltip direction="top" offset={[0, -6]}>
                <span className="text-xs font-medium">
                  Selected: {Number(activeLat).toFixed(2)}°N, {Number(activeLon).toFixed(2)}°E
                </span>
              </Tooltip>
            </CircleMarker>
          )}
        </MapContainer>
      </div>
    </div>
  );
}