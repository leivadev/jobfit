import type { ServerStatus } from '../hooks/useServerStatus';

interface ServerBannerProps {
  status: ServerStatus;
  elapsedSeconds: number;
  onRetry: () => void;
}

export function ServerBanner({ status, elapsedSeconds, onRetry }: ServerBannerProps) {
  if (status === 'checking') return null;

  if (status === 'failed') {
    return (
      <div role="alert" className="fixed inset-x-4 bottom-4 z-10 sm:left-auto sm:max-w-sm flex items-center justify-between gap-3 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 shadow-lg">
        <span>The server did not start in time.</span>
        <button type="button" onClick={onRetry} className="font-medium underline">
          Retry
        </button>
      </div>
    );
  }

  if (status === 'ready') return null;

  return (
    <div role="status" className="fixed inset-x-4 bottom-4 z-10 sm:left-auto sm:max-w-sm rounded-md border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800 shadow-lg">
      <p className="font-medium">Waking up the server…</p>
      <p>
        The demo server sleeps when idle and takes about a minute to start. You can pick your CV meanwhile.
        {' '}Elapsed: {elapsedSeconds}s
      </p>
    </div>
  );
}
