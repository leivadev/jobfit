import { useState, type FormEvent } from 'react';
import {
  recommend as defaultRecommend,
  waitForServer as defaultWaitForServer,
  RateLimitError,
  ServerStartupTimeoutError,
  type Recommendation,
  type RecommendOptions,
  type RecommendResponse,
  type RecommendStage,
} from './api/client';
import { Consent } from './components/Consent';
import { Dropzone } from './components/Dropzone';
import { EmptyState } from './components/EmptyState';
import { ErrorBanner, type ErrorVariant } from './components/ErrorBanner';
import { Header } from './components/Header';
import { Limits } from './components/Limits';
import { RecommendButton } from './components/RecommendButton';
import { RecommendationsView } from './components/RecommendationsView';
import { ServerBanner } from './components/ServerBanner';
import { useServerStatus, type WaitForServer } from './hooks/useServerStatus';

const LOADING_TEXT: Record<RecommendStage, string> = {
  checking: 'Checking server status…',
  waking: 'Waking up the server, this can take up to a minute…',
  processing: 'Finding recommendations…',
  slow: 'Still finding recommendations, reranking can take a few extra seconds…',
};

type ViewState =
  | { kind: 'idle' }
  | { kind: 'loading'; stage: RecommendStage }
  | { kind: 'recommendations'; fileName: string; recommendations: Recommendation[] }
  | { kind: 'empty' }
  | { kind: 'error'; variant: ErrorVariant };

interface AppProps {
  recommend?: (file: File, options?: RecommendOptions) => Promise<RecommendResponse>;
  waitForServer?: WaitForServer;
}

function App({ recommend = defaultRecommend, waitForServer = defaultWaitForServer }: AppProps) {
  const server = useServerStatus(waitForServer);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [hasConsented, setHasConsented] = useState(false);
  const [view, setView] = useState<ViewState>({ kind: 'idle' });

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile || !hasConsented || view.kind === 'loading') {
      return;
    }

    setView({ kind: 'loading', stage: 'checking' });
    try {
      const response = await recommend(selectedFile, {
        onStage: (stage) => setView({ kind: 'loading', stage }),
      });
      setView(
        response.results.length === 0
          ? { kind: 'empty' }
          : { kind: 'recommendations', fileName: selectedFile.name, recommendations: response.results },
      );
    } catch (error) {
      let variant: ErrorVariant = 'generic';
      if (error instanceof RateLimitError) {
        variant = 'rate-limit';
      } else if (error instanceof ServerStartupTimeoutError) {
        variant = 'timeout';
      }
      setView({ kind: 'error', variant });
    }
  }

  function handleUploadNew() {
    setSelectedFile(null);
    setView({ kind: 'idle' });
  }

  if (view.kind === 'recommendations') {
    return (
      <RecommendationsView fileName={view.fileName} recommendations={view.recommendations} onUploadNew={handleUploadNew} />
    );
  }

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main className="mx-auto flex w-full max-w-2xl flex-col gap-6 px-6 py-10">
        <h1 className="text-3xl font-semibold text-gray-900">Find the jobs that fit your CV</h1>
        <ServerBanner status={server.status} elapsedSeconds={server.elapsedSeconds} onRetry={server.retry} />
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <Dropzone selectedFile={selectedFile} onSelectFile={setSelectedFile} onClear={() => setSelectedFile(null)} />
          <Consent checked={hasConsented} onChange={setHasConsented} />
          <RecommendButton
            disabled={!selectedFile || !hasConsented}
            loadingText={view.kind === 'loading' ? LOADING_TEXT[view.stage] : null}
          />
        </form>
        {view.kind === 'empty' && <EmptyState />}
        {view.kind === 'error' && <ErrorBanner variant={view.variant} />}
        <div className="border-t border-gray-200 pt-4">
          <Limits />
        </div>
      </main>
    </div>
  );
}

export default App;
