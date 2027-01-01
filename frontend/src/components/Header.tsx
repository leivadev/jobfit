import type { ReactNode } from 'react';
import { HowItWorks } from './HowItWorks';
import { PrivacyPolicy } from './PrivacyPolicy';

export function Header({ children }: { children?: ReactNode }) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-gray-200 px-6 py-3 lg:px-10">
      <span className="text-lg font-semibold text-gray-900">JobFit</span>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <HowItWorks />
        <PrivacyPolicy />
        <a
          href="https://github.com/leivadev/jobfit"
          target="_blank"
          rel="noreferrer"
          className="text-sm text-purple-700 hover:underline"
        >
          GitHub
        </a>
        {children}
      </div>
    </header>
  );
}
