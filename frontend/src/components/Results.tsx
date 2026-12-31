import { useState } from 'react';
import type { Recommendation } from '../api/client';
import { normalizeScores } from '../lib/normalizeScores';
import { JobDetail } from './JobDetail';
import { RecommendationList } from './RecommendationList';

interface ResultsProps {
  fileName: string;
  recommendations: Recommendation[];
  onUploadNew: () => void;
}

/** List beside detail; on a phone the detail replaces the list until "All jobs". */
export function Results({ fileName, recommendations, onUploadNew }: ResultsProps) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [isDetailOpen, setIsDetailOpen] = useState(false);
  const scores = normalizeScores(recommendations.map((recommendation) => recommendation.rerank_score));

  function select(index: number) {
    setSelectedIndex(index);
    setIsDetailOpen(true);
    // The page is the only scroller, so bring the new detail back to its top.
    document.documentElement.scrollTop = 0;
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
          className={`w-full min-w-0 space-y-3 md:sticky md:top-4 md:block md:w-80 md:shrink-0 md:self-start lg:w-96 ${isDetailOpen ? 'hidden' : ''}`}
        >
          <h1 className="break-words px-1 text-xl font-semibold text-gray-900">Your fits for {fileName}</h1>
          <RecommendationList recommendations={recommendations} selectedIndex={selectedIndex} onSelect={select} />
        </aside>
        <div
          className={`min-w-0 flex-1 flex-col md:flex md:border-l md:border-gray-200 md:pl-8 lg:pl-12 ${isDetailOpen ? 'flex' : 'hidden'}`}
        >
          {isDetailOpen && (
            <button
              type="button"
              onClick={() => setIsDetailOpen(false)}
              className="mb-4 self-start text-sm text-purple-700 md:hidden"
            >
              ← All jobs
            </button>
          )}
          <div className="flex-1">
            <JobDetail recommendation={recommendations[selectedIndex]} normalizedScore={scores[selectedIndex]} />
          </div>
          <nav className="mt-8 flex justify-between border-t border-gray-200 pt-3 text-sm text-purple-700">
            <button
              type="button"
              disabled={selectedIndex === 0}
              onClick={() => select(selectedIndex - 1)}
              className="disabled:opacity-30"
            >
              ← Previous
            </button>
            <button
              type="button"
              disabled={selectedIndex === recommendations.length - 1}
              onClick={() => select(selectedIndex + 1)}
              className="disabled:opacity-30"
            >
              Next →
            </button>
          </nav>
        </div>
      </main>
    </div>
  );
}
