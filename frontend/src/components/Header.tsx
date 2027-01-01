import type { ReactNode } from 'react';
import { HowItWorks } from './HowItWorks';

export function Header({ children }: { children?: ReactNode }) {
  return (
    <header className="flex items-center justify-between gap-4 border-b border-gray-200 px-6 py-3 lg:px-10">
      <span className="text-lg font-semibold text-gray-900">JobFit</span>
      <div className="flex items-center gap-5">
        <HowItWorks />
        {children}
      </div>
    </header>
  );
}
