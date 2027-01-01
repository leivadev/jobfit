import type { Recommendation } from '../api/client';

interface JobDetailProps {
  recommendation: Recommendation;
  normalizedScore: number;
}

export function JobDetail({ recommendation, normalizedScore }: JobDetailProps) {
  return (
    <article className="space-y-4 break-words">
      <header className="space-y-1">
        <h2 className="text-2xl font-semibold text-gray-900">{recommendation.position}</h2>
        <p className="text-gray-600">{recommendation.company}</p>
        <p className="text-sm text-gray-500">
          <span>{Math.round(normalizedScore * 100)}%</span> · <span>{recommendation.exp_years}</span> ·{' '}
          <span>{recommendation.keyword}</span> ·{' '}
          <span>Posted 2020-2023</span>
        </p>
      </header>
      <div data-testid="description" className="space-y-4 leading-7 text-gray-700">
        {recommendation.description.split('\n\n').map((paragraph, index) => (
          <p key={index} className="whitespace-pre-line">
            {paragraph}
          </p>
        ))}
      </div>
    </article>
  );
}
