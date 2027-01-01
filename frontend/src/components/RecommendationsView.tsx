import { useRef, useState, type ComponentProps } from 'react';
import { flushSync } from 'react-dom';
import type { Recommendation } from '../api/client';
import { normalizeScores } from '../lib/normalizeScores';
import { JobDetail } from './JobDetail';
import { RecommendationList } from './RecommendationList';

interface RecommendationsViewProps {
  fileName: string;
  recommendations: Recommendation[];
  onUploadNew: () => void;
}

function StepButton(props: Omit<ComponentProps<'button'>, 'type' | 'className'>) {
  return <button type="button" className="disabled:opacity-30" {...props} />;
}

/** List beside detail; on a phone the detail replaces the list until "All jobs". */
export function RecommendationsView({ fileName, recommendations, onUploadNew }: RecommendationsViewProps) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [isPhoneDetailOpen, setIsPhoneDetailOpen] = useState(false);
  const scores = normalizeScores(recommendations.map((recommendation) => recommendation.rerank_score));
  const details = recommendations.map((recommendation, i) => ({ recommendation, normalizedScore: scores[i] }));

  const listScrollTop = useRef(0);

  function select(index: number) {
    if (!isPhoneDetailOpen) listScrollTop.current = document.documentElement.scrollTop;
    setSelectedIndex(index);
    setIsPhoneDetailOpen(true);
    // The page is the only scroller, so bring the new detail back to its top.
    document.documentElement.scrollTop = 0;
  }

  function closeDetail() {
    // Render the list first: the page cannot scroll to a place that is still hidden.
    flushSync(() => setIsPhoneDetailOpen(false));
    document.documentElement.scrollTop = listScrollTop.current;
  }

  return (
    <div className="flex min-h-screen flex-col">
      <header className="flex items-center justify-between border-b border-gray-200 px-6 py-3 lg:px-10">
        <span className="text-lg font-semibold text-gray-900">JobFit</span>
        <button
          type="button"
          onClick={onUploadNew}
          className="rounded-md bg-purple-700 px-3 py-1.5 text-sm font-medium text-white"
        >
          Upload new CV
        </button>
      </header>
      <main className="flex w-full flex-1 gap-8 px-6 pb-8 pt-6 lg:gap-12 lg:px-10">
        <aside
          className={`w-full min-w-0 space-y-3 md:block md:w-80 md:shrink-0 md:self-start md:[@media(min-height:45rem)]:sticky md:[@media(min-height:45rem)]:top-4 lg:w-96 ${isPhoneDetailOpen ? 'hidden' : ''}`}
        >
          <h1 className="break-words px-1 text-xl font-semibold text-gray-900">Your fits for {fileName}</h1>
          <RecommendationList recommendations={recommendations} selectedIndex={selectedIndex} onSelect={select} />
        </aside>
        <div
          className={`min-w-0 flex-1 flex-col md:flex md:border-l md:border-gray-200 md:pl-8 lg:pl-12 ${isPhoneDetailOpen ? 'flex' : 'hidden'}`}
        >
          {isPhoneDetailOpen && (
            <button
              type="button"
              onClick={closeDetail}
              className="mb-4 self-start text-sm text-purple-700 md:hidden"
            >
              ← All jobs
            </button>
          )}
          <div className="flex-1">
            <JobDetail {...details[selectedIndex]} />
          </div>
          <nav className="mt-8 flex justify-between border-t border-gray-200 pt-3 text-sm text-purple-700">
            <StepButton disabled={selectedIndex === 0} onClick={() => select(selectedIndex - 1)}>
              ← Previous
            </StepButton>
            <StepButton
              disabled={selectedIndex === recommendations.length - 1}
              onClick={() => select(selectedIndex + 1)}
            >
              Next →
            </StepButton>
          </nav>
        </div>
      </main>
    </div>
  );
}
