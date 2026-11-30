import React from 'react';
import { Link, useOutletContext } from 'react-router-dom';
import { MODELS } from '../config/models';
import { GRAFANA_URL } from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import AlertBanner from '../components/common/AlertBanner';
import { BotanicalSprigDoodle, MountainRiverDoodle } from '../components/common/Doodles';

export default function OverviewPage() {
  const { health, healthError } = useOutletContext();

  const loadedCount = health
    ? Object.values(health.models).filter((m) => m.loaded).length
    : 0;

  return (
    <div className="reveal-soft">
      {/* 1. HERO BAND: deep-teal + sage/river waves + cream text + terracotta accent */}
      <SectionBand mood="deep-teal" innerClassName="py-16 sm:py-24">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-7 space-y-6">
            <p className="text-xs uppercase tracking-widest text-sage font-semibold">
              India &amp; Global Climate Intelligence
            </p>
            <h1 className="font-serif text-4xl sm:text-6xl font-semibold text-cream leading-tight">
              Reading rainfall, carbon, and warming on one living canvas.
            </h1>
            <p className="text-base sm:text-lg text-sand/95 max-w-xl leading-relaxed">
              Four climate models, one shared view : explore seasonal 
              rainfall across India alongside national carbon emissions, 
              global CO₂ rise, and local warming trends.
            </p>

            <div className="flex flex-wrap items-center gap-4 pt-2">
              <a
                href="#models"
                className="px-6 py-3 rounded-organic bg-river text-cream text-sm font-medium hover:bg-pine-sage transition-colors"
              >
                Explore All Models
              </a>
            </div>
          </div>  

          <div className="lg:col-span-5 flex flex-col items-center lg:items-end gap-6">
            <MountainRiverDoodle className="w-72 sm:w-80 h-auto" />
            <div className="grid grid-cols-3 gap-6 text-left border-t border-river pt-5 w-full max-w-sm">
              <div>
                <p className="font-serif text-3xl font-semibold text-cream">
                  {health ? `${loadedCount}/4` : '4'}
                </p>
                <p className="text-xs text-sage mt-0.5">Models loaded</p>
              </div>
              <div>
                <p className="font-serif text-3xl font-semibold text-cream">India + Global</p>
                <p className="text-xs text-sage mt-0.5">Forecast scope</p>
              </div>
              <div>
                <p className="font-serif text-3xl font-semibold text-cream">Live</p>
                <p className="text-xs text-sage mt-0.5">Champion versions</p>
              </div>
            </div>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="teal-to-cream" />

      {/* 2. INTRO BAND: cream + moss headings + sand accents + botanical doodle */}
      <SectionBand mood="cream" innerClassName="py-14 sm:py-20">
        {healthError && (
          <div className="mb-10">
            <AlertBanner variant="error" title="Backend API not connected">
              {healthError} Start FastAPI locally with{' '}
              <code>uvicorn api.main:app --app-dir src --port 8000</code>.
            </AlertBanner>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-4 flex justify-center lg:justify-start">
            <BotanicalSprigDoodle
              className="w-44 h-48"
              stroke="var(--forest)"
              blobPrimary="var(--sage)"
              blobSecondary="var(--sand)"
            />
          </div>

          <div className="lg:col-span-8 space-y-5">
            <p className="text-xs uppercase tracking-widest text-earth font-semibold">
              Honest Forecasting Principles
            </p>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-moss">
              Every number carries its context, baseline, and limits.
            </h2>
            <ul className="space-y-3 text-soil text-base">
              <li className="flex items-start gap-3">
                <span className="font-serif text-xl font-bold text-terracotta leading-none mt-0.5">
                  01
                </span>
                <span>
                  <strong className="text-forest">Explicit skill caveats:</strong> low-skill
                  seasons, clipped dry-season totals, and post-2025 origins surface clear banners
                  instead of silent numbers.
                </span>
              </li>
              <li className="flex items-start gap-3">
                <span className="font-serif text-xl font-bold text-terracotta leading-none mt-0.5">
                  02
                </span>
                <span>
                  <strong className="text-forest">Shared spatial grid:</strong> both India
                  rainfall and India temperature align on the same 1-degree{' '}
                  <code className="font-mono text-earth">cell_id</code> convention.
                </span>
              </li>
              <li className="flex items-start gap-3">
                <span className="font-serif text-xl font-bold text-terracotta leading-none mt-0.5">
                  03
                </span>
                <span>
                  <strong className="text-forest">Traceable versions:</strong> every API response
                  stamps its champion model name and registry version.
                </span>
              </li>
            </ul>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="cream-to-sand" />

      {/* 3. MODELS BAND: sand + river & earth typography + clay accents (no boxed card grid) */}
      <SectionBand id="models" mood="sand" innerClassName="py-14 sm:py-20">
        <div className="max-w-2xl mb-12">
          <p className="text-xs uppercase tracking-widest text-earth font-semibold">
            Four Serving Pipelines
          </p>
          <h2 className="font-serif text-3xl sm:text-5xl font-semibold text-deep-teal mt-2">
            Explore each climate model
          </h2>
        </div>

        <div className="divide-y divide-earth/25">
          {MODELS.map((model, idx) => {
            const info = health?.models?.[model.key];
            const versionLabel = info?.version ? `v${info.version}` : 'pending';
            const btnStyle =
              idx % 2 === 0
                ? 'bg-forest text-cream hover:bg-river'
                : 'bg-river text-cream hover:bg-deep-teal';

            return (
              <div
                key={model.key}
                className="py-8 first:pt-2 last:pb-2 grid grid-cols-1 md:grid-cols-12 gap-6 items-start"
              >
                <div className="md:col-span-4 space-y-1">
                  <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                    {model.code} · {versionLabel}
                  </p>
                  <h3 className="font-serif text-2xl sm:text-3xl font-semibold text-forest">
                    {model.label}
                  </h3>
                  <p className="text-xs font-mono text-river">{model.endpoint}</p>
                </div>

                <div className="md:col-span-5 space-y-2">
                  <p className="text-soil text-sm sm:text-base leading-relaxed">
                    {model.summary}
                  </p>
                  <p className="text-xs text-earth">
                    Maintained by {model.owner} · {model.algorithm}
                  </p>
                </div>

                <div className="md:col-span-3 md:text-right">
                  <Link
                    to={model.route}
                    className={`inline-block px-5 py-2.5 rounded-organic text-sm font-medium transition-colors ${btnStyle}`}
                  >
                    Open {model.shortLabel}
                  </Link>
                </div>
              </div>
            );
          })}
        </div>
      </SectionBand>

      <WaveDivider preset="sand-to-terracotta" />

      {/* 4. HIGHLIGHTS BAND: terracotta + cream text + rust & sage accents */}
      <SectionBand mood="terracotta" innerClassName="py-14 sm:py-20">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-7 space-y-4">
            <p className="text-xs uppercase tracking-widest text-sand font-semibold">
              Phase 3 Monitoring &amp; Governance
            </p>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-cream">
              Built for drift checks, promotion gates, and live telemetry.
            </h2>
            <ul className="space-y-2.5 text-cream/95 text-sm sm:text-base">
              <li>• Every forecast logs structured inputs, outputs, flags, and latency.</li>
              <li>• Prometheus scrapes request metrics; Loki aggregates prediction events.</li>
              <li>• Evidently drift reports gate model promotion before new versions serve.</li>
            </ul>
          </div>

          <div className="lg:col-span-5 lg:border-l lg:border-cream/25 lg:pl-10 space-y-4">
            <p className="font-serif text-2xl text-cream">
              Standardized Warning Vocabulary
            </p>
            <div className="space-y-3">
              <AlertBanner variant="warning" title="Low seasonal predictability">
                Amber banner when regional or seasonal validation skill is absent.
              </AlertBanner>
              <AlertBanner variant="caution" title="Beyond test period">
                Rust-accented caution when forecasting past the tested horizon.
              </AlertBanner>
            </div>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="terracotta-to-sage" />

      {/* 5. COLLABORATION BAND: sage-light + forest text */}
      <SectionBand mood="sage-light" innerClassName="py-14 sm:py-18">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-center">
          <div className="md:col-span-8 space-y-3">
            <p className="text-xs uppercase tracking-widest text-forest/80 font-semibold">
              Modular Architecture
            </p>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-forest">
              One shared shell, independent model workspaces.
            </h2>
            <p className="text-forest/90 text-sm sm:text-base max-w-2xl leading-relaxed">
              Part A establishes the navigation, API client, live health strip, alert banners,
              and demo trigger slot. Part B fills in the interactive Leaflet rainfall map and
              forecast breakdown while M1–M3 plug cleanly into their dedicated tabs.
            </p>
          </div>
          <div className="md:col-span-4 md:text-right">
            <a
              href="#models"
              className="inline-block px-6 py-3 rounded-organic bg-forest text-cream text-sm font-medium hover:bg-deep-teal transition-colors"
            >
              View Model Directory
            </a>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset="sage-to-soil" />
    </div>
  );
}
