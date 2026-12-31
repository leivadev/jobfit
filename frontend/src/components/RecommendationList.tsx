import type { Recommendation } from '../api/client';

interface RecommendationListProps {
  recommendations: Recommendation[];
  selectedIndex: number;
  onSelect: (index: number) => void;
}

export function RecommendationList({ recommendations, selectedIndex, onSelect }: RecommendationListProps) {
  return (
    <ul aria-label="Recommendations" className="divide-y divide-gray-100">
      {recommendations.map((recommendation, index) => {
        const isSelected = index === selectedIndex;
        return (
          <li key={`${recommendation.company}-${recommendation.position}-${index}`}>
            <button
              type="button"
              onClick={() => onSelect(index)}
              aria-current={isSelected ? 'true' : undefined}
              className={`block w-full border-l-4 px-3 py-2 text-left ${
                isSelected ? 'border-purple-600 bg-purple-50' : 'border-transparent hover:bg-gray-50'
              }`}
            >
              <span className="block truncate text-sm font-medium text-gray-900">{recommendation.position}</span>
              <span className="block truncate text-xs text-gray-500">
                {recommendation.company} · {recommendation.exp_years}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
