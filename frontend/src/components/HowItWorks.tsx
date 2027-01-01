import { InfoDialog } from './InfoDialog';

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
  return (
    <InfoDialog triggerLabel="How it works" title="How it works">
      <dl className="mt-4 divide-y divide-gray-200">
        {STEPS.map(({ name, text }) => (
          <div key={name} className="flex gap-4 py-3">
            <dt className="w-16 shrink-0 font-medium text-gray-900">{name}</dt>
            <dd className="text-sm leading-6">{text}</dd>
          </div>
        ))}
      </dl>
    </InfoDialog>
  );
}
