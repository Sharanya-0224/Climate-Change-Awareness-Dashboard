import { useCallback, useEffect, useState } from 'react';
import { fetchHealth } from '../api/client';

/**
 * Fetches and caches GET /health with manual refresh support.
 */
export function useHealth({ autoFetch = true } = {}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(autoFetch);
  const [error, setError] = useState(null);

  const refresh = useCallback(async (signal) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchHealth(signal);
      setData(res);
    } catch (err) {
      if (err.name === 'AbortError') return;
      setError(err.message || 'Could not load model health.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!autoFetch) return undefined;
    const controller = new AbortController();
    refresh(controller.signal);
    return () => controller.abort();
  }, [autoFetch, refresh]);

  return { health: data, loading, error, refresh };
}
