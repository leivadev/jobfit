import type { ReactNode } from 'react';
import { HowItWorks } from './HowItWorks';
import { PrivacyPolicy } from './PrivacyPolicy';

export function Header({ children }: { children?: ReactNode }) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-gray-200 px-6 py-3 lg:px-10">
      <span className="text-lg font-semibold text-gray-900">JobFit</span>
      <div className="flex items-center gap-5">
        <HowItWorks />
        <PrivacyPolicy />
        {children}
      </div>
    </header>
  );
}
