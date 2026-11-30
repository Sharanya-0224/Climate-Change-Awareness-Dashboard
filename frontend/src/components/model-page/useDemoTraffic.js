import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * The two demo buttons (Sara's M1–M3 pages).
 *
 * Replays frontend/public/demo/<model>_<scenario>.json, made by
 *   python3 src/monitoring/export_demo_traffic.py
 * which uses the same generator as src/monitoring/simulate.py. Every request
 * goes through the normal client.js helper with X-Scenario: normal|drift, so the
 * API logs it to Loki exactly like simulate.py traffic.
 *
 * Shown only when VITE_DEMO_CONTROLS=true (set in your own .env.local), so
 * visitors of the deployed site cannot fill the logs with demo traffic.
 */
export const DEMO_CONTROLS_ON = import.meta.env.VITE_DEMO_CONTROLS === 'true';

const CONCURRENCY = 6;        // requests in flight at once: quick, but gentle on the free API plan
const GIVE_UP_AFTER = 12;     // this many failures before any success = the API is not reachable

export default function useDemoTraffic(modelKey, send) {
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const controllerRef = useRef(null);

  useEffect(() => () => controllerRef.current?.abort(), []);   // leaving the page stops the batch

  const stop = useCallback(() => controllerRef.current?.abort(), []);

  const run = useCallback(
    async (scenario) => {
      const controller = new AbortController();
      controllerRef.current = controller;
      setBusy(true);
      setMessage('');
      setError('');
      setProgress(null);

      const file = `demo/${modelKey}_${scenario}.json`;
      try {
        const res = await fetch(`${import.meta.env.BASE_URL}${file}`, { signal: controller.signal });
        const isJson = (res.headers.get('content-type') || '').includes('json');
        if (!res.ok || !isJson) {
          throw new Error(
            `${file} is missing. Run python3 src/monitoring/export_demo_traffic.py from the repo root.`
          );
        }
        const requests = (await res.json()).requests || [];
        const total = requests.length;
        let next = 0;
        let ok = 0;
        let failed = 0;
        let lastError = '';
        setProgress({ scenario, total, done: 0, ok: 0, failed: 0 });

        const worker = async () => {
          while (next < total && !controller.signal.aborted) {
            const body = requests[next];
            next += 1;
            try {
              await send(body, { scenario }, controller.signal);
              ok += 1;
            } catch (e) {
              if (e.name === 'AbortError') return;
              failed += 1;
              lastError = e.message;
              if (ok === 0 && failed >= GIVE_UP_AFTER) controller.abort();
            }
            setProgress({ scenario, total, done: ok + failed, ok, failed });
          }
        };
        await Promise.all(Array.from({ length: CONCURRENCY }, worker));

        if (ok === 0 && failed >= GIVE_UP_AFTER) {
          setError(`Stopped: the API did not answer (${lastError}).`);
        } else if (controller.signal.aborted) {
          setMessage(`Stopped after ${ok + failed} of ${total} ${scenario} requests (${ok} answered).`);
        } else {
          setMessage(
            `Sent ${total} ${scenario} requests: ${ok} answered${failed ? `, ${failed} failed` : ''}. ` +
              'Run the drift check (Actions → Weekly monitoring) to see the result in Grafana.'
          );
          if (failed) setError(`${failed} requests failed. Last error: ${lastError}`);
        }
      } catch (e) {
        if (e.name !== 'AbortError') setError(e.message);
      } finally {
        setBusy(false);
      }
    },
    [modelKey, send]
  );

  return { busy, progress, message, error, run, stop };
}
