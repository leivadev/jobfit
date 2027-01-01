import { PrivacyPolicy } from './PrivacyPolicy';

interface ConsentProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
}

export function Consent({ checked, onChange }: ConsentProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-gray-600">
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={checked}
          onChange={(event) => onChange(event.target.checked)}
          className="h-4 w-4 shrink-0 accent-purple-700"
        />
        I agree to my CV being processed to find jobs.
      </label>
      <PrivacyPolicy />
    </div>
  );
}
