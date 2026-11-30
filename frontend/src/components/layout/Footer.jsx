import React from 'react';
import { Link } from 'react-router-dom';
import { MODELS } from '../../config/models';
import { GRAFANA_URL } from '../../api/client';
import { RiverWaveIcon } from '../common/Doodles';

export default function Footer() {
  return (
    <footer className="bg-soil text-cream">
      <div className="max-w-6xl mx-auto px-5 sm:px-8 py-14 grid grid-cols-1 md:grid-cols-12 gap-10 items-start">
        <div className="md:col-span-5 space-y-3">
          <RiverWaveIcon className="w-16 h-8" stroke="var(--sand)" />
          <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-cream">
            Climate Change Awareness Dashboard
          </h2>
          <p className="text-sm text-sand/90 leading-relaxed max-w-md">
            Open, version-tracked climate forecasting across India rainfall, national emissions,
            atmospheric CO2 growth, and regional temperature anomalies.
          </p>
        </div>

        <div className="md:col-span-4 space-y-2.5">
          <p className="text-xs uppercase tracking-widest text-clay font-semibold">
            Model Views
          </p>
          <ul className="space-y-2 text-sm">
            {MODELS.map((m) => (
              <li key={m.key}>
                <Link
                  to={m.route}
                  className="text-cream/90 hover:text-sand transition-colors"
                >
                  {m.key === 'rain' ? m.label : `${m.label} (${m.code})`}
                </Link>
              </li>
            ))}
          </ul>
        </div>

        <div className="md:col-span-3 space-y-2.5">
          <p className="text-xs uppercase tracking-widest text-clay font-semibold">
            Observability
          </p>
          <ul className="space-y-2 text-sm text-cream/90">
            <li>
              {GRAFANA_URL ? (
                <a
                  href={GRAFANA_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:text-sand underline underline-offset-4 transition-colors"
                >
                  Grafana Cloud
                </a>
              ) : (
                <span className="text-sand/70">Grafana Cloud (env not set)</span>
              )}
            </li>
            <li className="text-sand/80">Branch: india-climate</li>
            <li className="text-sand/80">FastAPI + Prometheus + Loki</li>
          </ul>
        </div>
      </div>

      <div className="border-t border-earth">
        <div className="max-w-6xl mx-auto px-5 sm:px-8 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-sand/80">
          <span>Every prediction reports its served model name and version.</span>
          <span>Shared Shell · Part A</span>
        </div>
      </div>
    </footer>
  );
}
