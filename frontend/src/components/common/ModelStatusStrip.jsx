import React from 'react';
import { Link } from 'react-router-dom';
import { MODELS } from '../../config/models';

/**
 * Compact live status strip showing loaded state & served_version for all 4 models
 * from GET /health. Sits seamlessly on the river/stone palette without boxed cards.
 */
export default function ModelStatusStrip({ health, loading, error, onRefresh }) {
  return (
    <div
      aria-label="Live model serving status"
      className="bg-stone text-soil border-b border-earth/15"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8 py-2.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-xs sm:text-sm">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
          <span className="font-semibold uppercase tracking-wider text-earth text-[11px]">
            Model Status
          </span>

          {MODELS.map((model) => {
            const info = health?.models?.[model.key];
            const isLoaded = Boolean(info?.loaded);
            const versionText = info?.version ? `v${info.version}` : 'unloaded';

            let dotColor = 'var(--river-soft)';
            let statusWord = 'checking';
            if (!loading) {
              if (error || !info) {
                dotColor = 'var(--alert-error)';
                statusWord = 'offline';
              } else if (isLoaded) {
                dotColor = 'var(--moss)';
                statusWord = versionText;
              } else {
                dotColor = 'var(--alert-warning)';
                statusWord = 'not loaded';
              }
            }

            return (
              <Link
                key={model.key}
                to={model.route}
                className="inline-flex items-center gap-2 text-forest hover:text-rust transition-colors"
              >
                <span
                  className="inline-block w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: dotColor }}
                  aria-hidden="true"
                />
                <span className="font-medium">{model.shortLabel}</span>
                <span className="text-earth/85 text-xs">({statusWord})</span>
              </Link>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          {error && (
            <span className="text-xs font-medium" style={{ color: 'var(--alert-error)' }}>
              API unreachable
            </span>
          )}
          <button
            type="button"
            onClick={() => onRefresh?.()}
            disabled={loading}
            className="text-xs font-medium text-river hover:text-rust underline underline-offset-4 disabled:opacity-50 transition-colors"
          >
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>
      </div>
    </div>
  );
}
