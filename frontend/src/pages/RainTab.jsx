import React, { useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import { fetchRainModelInfo } from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import AlertBanner from '../components/common/AlertBanner';
import DemoTriggerPanel from '../components/common/DemoTriggerPanel';
import { BotanicalSprigDoodle } from '../components/common/Doodles';

/**
 * Rain Tab — Part A Foundation.
 * Connects to GET /rain/model-info to verify live origins and metadata.
 * Part B will mount the Controls Bar, Leaflet 0.25-deg heatmap, and Forecast Side Panel here.
 */
export default function RainTab() {
  const { health } = useOutletContext();
  const model = MODEL_BY_KEY.rain;
  const rainHealth = health?.models?.rain;

  const [modelInfo, setModelInfo] = useState(null);
  const [infoError, setInfoError] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchRainModelInfo(controller.signal)
      .then((res) => {
        setModelInfo(res);
        setInfoError(null);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setInfoError(err.message);
      });
    return () => controller.abort();
  }, []);

  const origins = modelInfo?.available_origins || [];

  return (
    <div className="reveal-soft">
      {/* Header band */}
      <SectionBand mood="river" innerClassName="py-12 sm:py-16">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-8">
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
              <span className="text-cream/75">Available Origins:</span>{' '}
              <span className="font-medium text-cream">
                {origins.length > 0 ? origins.join(', ') : 'Connect API to load'}
              </span>
            </p>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="river-to-cream" />

      {/* Workspace shell ready for Part B */}
      <SectionBand mood="cream" innerClassName="py-12 sm:py-16">
        {infoError && (
          <div className="mb-8">
            <AlertBanner variant="error" title="Could not fetch /rain/model-info">
              {infoError}
            </AlertBanner>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
          {/* Left 8 cols: Part B Map & Controls mount area */}
          <div className="lg:col-span-8 space-y-6">
            <div>
              <p className="text-xs uppercase tracking-widest text-earth font-semibold">
                Part B Workspace Slot
              </p>
              <h2 className="font-serif text-3xl text-forest font-semibold mt-1">
                Interactive Rainfall Anomaly Map &amp; Forecast Card
              </h2>
              <p className="mt-2 text-sm text-soil leading-relaxed">
                This shell is ready for Part B: origin selector, quick-jump Indian cities
                (Bengaluru, Mumbai, Delhi, Chennai, Kolkata, Guwahati), Leaflet{' '}
                <code className="font-mono text-earth">/rain/map?stride=2</code> heatmap, and
                click-to-forecast side panel with Recharts comparison bars.
              </p>
            </div>

            <div className="space-y-3 pt-2">
              <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                Caveat Banner Styles (Wired for Part B)
              </p>
              <AlertBanner variant="warning" title="Low seasonal predictability">
                Triggered when <code>has_skill === false</code> — treat as exploratory only.
              </AlertBanner>
              <AlertBanner variant="info" title="Clipped at 0 mm">
                Triggered when <code>clipped_at_zero === true</code> during dry-season months.
              </AlertBanner>
              <AlertBanner variant="caution" title="Beyond tested period">
                Triggered when <code>beyond_test_period === true</code> (after Sep 2025).
              </AlertBanner>
            </div>

            <DemoTriggerPanel modelKey="rain" modelLabel={model.label} />
          </div>

          {/* Right 4 cols: Botanical visual + endpoint checklist */}
          <aside className="lg:col-span-4 space-y-6 lg:pl-6 lg:border-l lg:border-earth/15">
            <BotanicalSprigDoodle
              className="w-36 h-40"
              stroke="var(--forest)"
              blobPrimary="var(--sage)"
              blobSecondary="var(--clay)"
            />
            <div>
              <h3 className="font-serif text-2xl text-forest font-semibold">
                Wired Rain Endpoints
              </h3>
              <ul className="mt-3 space-y-2 text-sm text-river font-mono">
                <li>GET /rain/model-info</li>
                <li>GET /rain/map?stride=2</li>
                <li>GET /rain/forecast</li>
                <li>POST /rain/predict</li>
              </ul>
            </div>
          </aside>
        </div>
      </SectionBand>

      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}
