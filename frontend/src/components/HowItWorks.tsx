import { useId, useRef } from 'react';

const STEPS = [
  { name: 'Read', text: 'The text of your CV is extracted from the file. It is processed in memory and not stored.' },
  {
    name: 'Search',
    text: 'A first model compares your CV with about 125,000 job postings and keeps the 20 closest.',
  },
  {
    name: 'Rank',
    text: 'A second model reads those 20 more carefully and you see the best 10. Percentages compare these ten with each other: 100% is the best of your list, not a perfect match.',
  },
];

export function HowItWorks() {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  return (
    <>
      <button type="button" onClick={() => dialog.current?.showModal()} className="text-sm text-purple-700 hover:underline">
        How it works
      </button>
      <dialog
        ref={dialog}
        aria-labelledby={titleId}
        className="m-auto w-[calc(100%-2rem)] max-w-lg rounded-md p-6 text-gray-700 backdrop:bg-gray-900/40"
      >
        <div className="flex items-center justify-between gap-4">
          <h2 id={titleId} className="text-xl font-semibold text-gray-900">
            How it works
          </h2>
          <button type="button" onClick={() => dialog.current?.close()} className="text-sm text-purple-700 hover:underline">
            Close
          </button>
        </div>
        <dl className="mt-4 divide-y divide-gray-200">
          {STEPS.map(({ name, text }) => (
            <div key={name} className="flex gap-4 py-3">
              <dt className="w-16 shrink-0 font-medium text-gray-900">{name}</dt>
              <dd className="text-sm leading-6">{text}</dd>
            </div>
          ))}
        </dl>
      </dialog>
    </>
  );
}
