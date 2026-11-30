import React from 'react';
import { Link } from 'react-router-dom';
import SectionBand from './SectionBand';
import WaveDivider from './WaveDivider';
import AlertBanner from './AlertBanner';
import DemoTriggerPanel from './DemoTriggerPanel';
import { StoneStackDoodle } from './Doodles';

/**
 * Reusable plug-and-play page scaffold for M1–M3 tabs so Sara can drop in
 * interactive inputs, charts, and results without modifying the shared shell.
 */
export default function ModelPageStub({
  model,
  healthEntry,
  predictionMeta = null,
  headerMood = 'forest',
  wavePreset = 'forest-to-cream',
  doodle,
  children,
}) {
  const isLoaded = Boolean(healthEntry?.loaded);
  const displayModel = predictionMeta?.served_model || healthEntry?.name || model.algorithm;
  const displayVersion =
    predictionMeta?.served_version ||
    (healthEntry?.version ? `v${healthEntry.version}` : 'Waiting for API');

  return (
    <div className="reveal-soft">
      <SectionBand mood={headerMood} innerClassName="py-12 sm:py-16">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-8">
          <div className="max-w-2xl">
            <p className="text-xs uppercase tracking-widest text-sand font-semibold">
              {model.code} · Managed by {model.owner}
            </p>
            <h1 className="font-serif text-4xl sm:text-5xl font-semibold text-cream mt-2">
              {model.label}
            </h1>
            <p className="mt-4 text-cream/90 text-base sm:text-lg leading-relaxed">
              {model.summary}
            </p>
          </div>

          <div className="text-sm text-sand space-y-1 shrink-0">
            <p>
              <span className="text-cream/75">Served Model:</span>{' '}
              <span className="font-medium text-cream">{displayModel}</span>
            </p>
            <p>
              <span className="text-cream/75">Served Version:</span>{' '}
              <span className="font-medium text-cream">{displayVersion}</span>
            </p>
            <p>
              <span className="text-cream/75">Source / Status:</span>{' '}
              <span className="font-medium text-cream">
                {healthEntry
                  ? `${healthEntry.source} (${isLoaded ? 'Loaded' : 'Not loaded'})`
                  : 'Offline'}
              </span>
            </p>
          </div>
        </div>
      </SectionBand>

      <WaveDivider preset={wavePreset} />

      <SectionBand mood="cream" innerClassName="py-12 sm:py-16">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
          <div className="lg:col-span-8 space-y-6">
            {predictionMeta?.note && (
              <AlertBanner variant="info" title="Model Note">
                {predictionMeta.note}
              </AlertBanner>
            )}

            <div>
              <h2 className="font-serif text-3xl text-forest font-semibold">
                Model Scope
              </h2>
              <ul className="mt-4 space-y-2.5 text-soil">
                {model.highlights.map((item, idx) => (
                  <li key={idx} className="flex items-start gap-3">
                    <span
                      className="inline-block w-2 h-2 rounded-full mt-2.5 shrink-0 bg-terracotta"
                      aria-hidden="true"
                    />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            {children}

            <DemoTriggerPanel modelKey={model.key} modelLabel={model.label} />
          </div>

          <aside className="lg:col-span-4 space-y-6 lg:pl-6 lg:border-l lg:border-earth/15">
            {doodle || <StoneStackDoodle className="w-28 h-24" />}

            {model.contract && (
              <div className="space-y-4">
                <div>
                  <h3 className="font-serif text-2xl text-forest font-semibold">
                    API Contract
                  </h3>
                  <p className="text-xs font-mono text-river mt-1">{model.endpoint}</p>
                </div>

                <div>
                  <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                    Request Inputs
                  </p>
                  <ul className="mt-1.5 space-y-1 text-xs font-mono text-soil">
                    {model.contract.request.map((field, idx) => (
                      <li key={idx}>• {field}</li>
                    ))}
                  </ul>
                </div>

                <div>
                  <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                    Response Fields
                  </p>
                  <p className="mt-1 text-xs font-mono text-river">
                    {model.contract.response.join(', ')}
                  </p>
                </div>

                <div>
                  <p className="text-xs uppercase tracking-wider font-semibold text-earth">
                    Warning Flag
                  </p>
                  <p className="mt-1 text-xs text-soil">{model.contract.warningFlag}</p>
                </div>
              </div>
            )}

            <Link
              to="/"
              className="inline-block text-sm font-medium text-rust hover:text-forest underline underline-offset-4 transition-colors"
            >
              Return to Overview
            </Link>
          </aside>
        </div>
      </SectionBand>
    </div>
  );
}