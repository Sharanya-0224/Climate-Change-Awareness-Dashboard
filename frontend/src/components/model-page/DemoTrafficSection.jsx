import React from 'react';
import DemoTriggerPanel from '../common/DemoTriggerPanel';
import AlertBanner from '../common/AlertBanner';
import useDemoTraffic, { DEMO_CONTROLS_ON } from './useDemoTraffic';

/**
 * Sharanya's DemoTriggerPanel, wired to the demo traffic files.
 * Renders nothing unless VITE_DEMO_CONTROLS=true.
 */
export default function DemoTrafficSection({ model, send }) {
  const demo = useDemoTraffic(model.key, send);
  if (!DEMO_CONTROLS_ON) return null;

  const p = demo.progress;
  const pct = p && p.total ? Math.round((p.done / p.total) * 100) : 0;

  return (
    <div>
      <DemoTriggerPanel
        modelKey={model.key}
        modelLabel={model.label}
        busy={demo.busy}
        statusMessage={demo.message}
        onTriggerNormal={() => demo.run('normal')}
        onTriggerDrift={() => demo.run('drift')}
      />

      {demo.busy && p && (
        <div className="mt-2 space-y-2" aria-live="polite">
          <div className="flex items-center justify-between text-sm text-soil">
            <span>
              Sending {p.scenario} traffic: {p.done.toLocaleString()} of {p.total.toLocaleString()}
              {p.failed ? ` (${p.failed} failed)` : ''}
            </span>
            <button
              type="button"
              onClick={demo.stop}
              className="text-sm font-medium text-rust hover:text-forest underline underline-offset-4"
            >
              Stop
            </button>
          </div>
          <div
            className="h-2 w-full rounded-pill bg-stone overflow-hidden"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pct}
            aria-label={`${p.scenario} traffic sent`}
          >
            <div
              className={`h-full ${p.scenario === 'drift' ? 'bg-terracotta' : 'bg-pine-sage'}`}
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      )}

      {demo.error && (
        <div className="mt-4">
          <AlertBanner variant="error" title="Demo traffic">
            {demo.error}
          </AlertBanner>
        </div>
      )}
    </div>
  );
}
