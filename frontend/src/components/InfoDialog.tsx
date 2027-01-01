import { useId, useRef, type ReactNode } from 'react';

interface InfoDialogProps {
  triggerLabel: string;
  title: string;
  children: ReactNode;
}

/** A text link that opens a short page of explanation over the current view. */
export function InfoDialog({ triggerLabel, title, children }: InfoDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  return (
    <>
      <button type="button" onClick={() => dialog.current?.showModal()} className="text-sm text-purple-700 hover:underline">
        {triggerLabel}
      </button>
      <dialog
        ref={dialog}
        aria-labelledby={titleId}
        className="m-auto w-[calc(100%-2rem)] max-w-lg rounded-md p-6 text-gray-700 backdrop:bg-gray-900/40"
      >
        <div className="flex items-center justify-between gap-4">
          <h2 id={titleId} className="text-xl font-semibold text-gray-900">
            {title}
          </h2>
          <button type="button" onClick={() => dialog.current?.close()} className="text-sm text-purple-700 hover:underline">
            Close
          </button>
        </div>
        {children}
      </dialog>
    </>
  );
}
