import React from 'react';
import SectionBand from '../common/SectionBand';

/**
 * Header band for the M1–M3 pages (Sara). Same look as Sharanya's ModelPageStub
 * header, so all tabs match, but kept in our own folder so her shared file
 * stays untouched. Shows which model version is serving, from GET /health,
 * or from the latest prediction once one has been made.
 */
export default function ModelHeader({ model, healthEntry, prediction = null, mood = 'forest', doodle = null }) {
  const loaded = Boolean(healthEntry?.loaded);
  const servedModel = prediction?.served_model || healthEntry?.name || model.algorithm;
  const servedVersion =
    prediction?.served_version || (healthEntry?.version ? `v${healthEntry.version}` : 'Waiting for API');

  return (
    <SectionBand mood={mood} innerClassName="py-12 sm:py-16">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-8">
        <div className="max-w-2xl">
          <p className="text-xs uppercase tracking-widest text-sand font-semibold">
            {model.code} · Managed by {model.owner}
          </p>
          <h1 className="font-serif text-4xl sm:text-5xl font-semibold text-cream mt-2">{model.label}</h1>
          <p className="mt-4 text-cream/90 text-base sm:text-lg leading-relaxed">{model.summary}</p>
        </div>

        <div className="flex items-end gap-6 shrink-0">
          {doodle}
          <dl className="text-sm text-sand space-y-1">
            <div>
              <dt className="inline text-cream/75">Served model: </dt>
              <dd className="inline font-medium text-cream">{servedModel}</dd>
            </div>
            <div>
              <dt className="inline text-cream/75">Served version: </dt>
              <dd className="inline font-medium text-cream">{servedVersion}</dd>
            </div>
            <div>
              <dt className="inline text-cream/75">Source / status: </dt>
              <dd className="inline font-medium text-cream">
                {healthEntry ? `${healthEntry.source} (${loaded ? 'Loaded' : 'Not loaded'})` : 'Offline'}
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </SectionBand>
  );
}
