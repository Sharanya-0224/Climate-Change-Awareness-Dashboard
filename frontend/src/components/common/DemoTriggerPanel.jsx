import React from 'react';
import AlertBanner from './AlertBanner';

/**
 * Reusable demo / simulation trigger slot for M1–M3 tabs.
 * Per project rules, Rain does NOT expose frontend trigger buttons because
 * rain's simulate.py and retrain_trigger.py operate on a 7.3M-row dataset
 * and are executed manually via terminal.
 */
export default function DemoTriggerPanel({
  modelKey,
  modelLabel,
  onTriggerNormal,
  onTriggerDrift,
  busy = false,
  statusMessage = '',
}) {
  if (modelKey === 'rain') {
    return (
      <div className="py-6 border-t border-earth/20">
        <h3 className="font-serif text-2xl text-forest font-semibold">
          Monitoring &amp; Retraining Workflow
        </h3>
        <p className="mt-2 text-sm text-soil max-w-2xl">
          Because the rainfall model trains on 7.3 million historical grid rows, traffic
          simulation and drift-triggered retraining are run manually from the terminal rather
          than from the browser.
        </p>
        <ul className="mt-3 space-y-1.5 text-sm text-river list-disc list-inside">
          <li>
            Live predictions from <code className="font-mono text-earth">/rain/forecast</code> and{' '}
            <code className="font-mono text-earth">/rain/predict</code> are logged automatically
            to the monitoring pipeline.
          </li>
          <li>
            Grid heatmap calls (<code className="font-mono text-earth">/rain/map</code>) remain
            read-only and do not pollute drift logs.
          </li>
          <li>
            Run <code className="font-mono text-earth">simulate.py</code> and{' '}
            <code className="font-mono text-earth">retrain_trigger.py</code> via terminal to
            demonstrate drift and champion promotion.
          </li>
        </ul>
      </div>
    );
  }

  const wired = Boolean(onTriggerNormal || onTriggerDrift);

  return (
    <div className="py-6 border-t border-earth/20">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <p className="text-xs uppercase tracking-wider font-semibold text-earth">
            MLOps Demo Controls
          </p>
          <h3 className="font-serif text-2xl text-forest font-semibold mt-1">
            {modelLabel} — Traffic &amp; Drift Simulation
          </h3>
          <p className="mt-1.5 text-sm text-soil max-w-xl">
            Send tagged requests (<code className="font-mono text-earth">X-Scenario</code>) to
            observe Prometheus latency, prediction logs, and drift checks in Grafana.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!onTriggerNormal || busy}
            onClick={onTriggerNormal}
            className="px-4 py-2.5 rounded-organic text-sm font-medium bg-forest text-cream hover:bg-river disabled:opacity-45 transition-colors"
          >
            Run Normal Traffic
          </button>
          <button
            type="button"
            disabled={!onTriggerDrift || busy}
            onClick={onTriggerDrift}
            className="px-4 py-2.5 rounded-organic text-sm font-medium bg-terracotta text-cream hover:bg-rust disabled:opacity-45 transition-colors"
          >
            Simulate Drift Batch
          </button>
        </div>
      </div>

      {!wired && (
        <div className="mt-4">
          <AlertBanner variant="info" title="Ready for wiring">
            Pass <code>onTriggerNormal</code> and <code>onTriggerDrift</code> callbacks into{' '}
            <code>DemoTriggerPanel</code> when implementing this model tab.
          </AlertBanner>
        </div>
      )}

      {statusMessage && (
        <div className="mt-4">
          <AlertBanner variant="success">{statusMessage}</AlertBanner>
        </div>
      )}
    </div>
  );
}
