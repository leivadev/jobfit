import { useCallback, useEffect, useState } from 'react';

export type ServerStatus = 'checking' | 'waking' | 'ready' | 'failed';

export type WaitForServer = (signal?: AbortSignal, onWaking?: () => void) => Promise<void>;

export interface ServerState {
  status: ServerStatus;
  elapsedSeconds: number;
  retry: () => void;
}

/** Pings the backend once on mount; status stays 'checking' (silent) until the first miss. */
export function useServerStatus(waitForServer: WaitForServer): ServerState {
  const [status, setStatus] = useState<ServerStatus>('checking');
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    waitForServer(controller.signal, () => setStatus('waking')).then(
      () => setStatus('ready'),
      () => {
        if (controller.signal.aborted) return;
        setStatus('failed');
      },
    );
    return () => controller.abort();
  }, [waitForServer, attempt]);

  useEffect(() => {
    if (status !== 'waking') return;
    const started = Date.now();
    const id = setInterval(() => setElapsedSeconds(Math.round((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(id);
  }, [status]);

  const retry = useCallback(() => {
    setStatus('checking');
    setElapsedSeconds(0);
    setAttempt((n) => n + 1);
  }, []);
  return { status, elapsedSeconds, retry };
}
