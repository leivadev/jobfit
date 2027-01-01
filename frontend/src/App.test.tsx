import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import App from './App';
import {
  RateLimitError,
  RecommendError,
  ServerStartupTimeoutError,
  type Recommendation,
  type RecommendResponse,
} from './api/client';

function makeRecommendation(overrides: Partial<Recommendation> = {}): Recommendation {
  return {
    position: 'Backend Developer (Python)',
    company: 'Acme Corp',
    rerank_score: 0.83,
    exp_years: '2y',
    keyword: 'Python',
    description: 'Build and maintain backend services.',
    keyword_match: false,
    exp_distance: null,
    ...overrides,
  };
}

function makeCvFile(name = 'cv.txt', type = 'text/plain', size = 1024) {
  const file = new File([new Uint8Array(size)], name, { type });
  return file;
}

async function selectFile(file: File) {
  const input = document.querySelector('input[type="file"]') as HTMLInputElement;
  // applyAccept: false — a real file picker's `accept` filter can be bypassed
  // (e.g. "All Files"), so the client-side pre-check must be the real gate.
  const user = userEvent.setup({ applyAccept: false });
  await user.upload(input, file);
  const consent = screen.getByRole<HTMLInputElement>('checkbox', { name: /i agree/i });
  if (!consent.checked) await user.click(consent);
  return user;
}

describe('App happy path', () => {
  it('selects a file, submits, shows loading, then renders ranked results', async () => {
    let resolveRecommend: (response: RecommendResponse) => void = () => {};
    const fakeRecommend = vi.fn(
      () =>
        new Promise<RecommendResponse>((resolve) => {
          resolveRecommend = resolve;
        }),
    );

    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    const user = await selectFile(makeCvFile());
    expect(screen.getByText('cv.txt')).toBeInTheDocument();

    const submitButton = screen.getByRole('button', { name: /recommend jobs/i });
    expect(submitButton).toBeEnabled();
    await user.click(submitButton);

    expect(submitButton).toBeDisabled();
    expect(screen.getByRole('status', { hidden: true })).toBeInTheDocument();

    resolveRecommend({
      results: [
        makeRecommendation({ position: 'Backend Developer (Python)', rerank_score: 0.9 }),
        makeRecommendation({ position: 'QA Engineer', company: 'Globex', rerank_score: 0.2, keyword: 'QA' }),
      ],
    });

    expect(await screen.findByRole('heading', { name: 'Your fits for cv.txt' })).toBeInTheDocument();
    const list = within(screen.getByRole('list', { name: /recommendations/i }));
    expect(list.getAllByRole('button')).toHaveLength(2);
    expect(list.getByRole('button', { name: /QA Engineer.*Globex.*2y/ })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /recommend jobs/i })).not.toBeInTheDocument();
  });

  it('shows the empty state for a valid response with zero results', async () => {
    const fakeRecommend = vi.fn(async (): Promise<RecommendResponse> => ({ results: [] }));
    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));

    await waitFor(() => expect(screen.getByText(/no matching jobs found/i)).toBeInTheDocument());
  });

  it('shows a distinct message on rate limit (429) and allows retry', async () => {
    const fakeRecommend = vi
      .fn()
      .mockRejectedValueOnce(new RateLimitError())
      .mockResolvedValueOnce({ results: [makeRecommendation()] });

    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/too many requests/i));

    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));

    await screen.findByRole('article');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('shows a generic message for a timeout/5xx/network failure', async () => {
    const fakeRecommend = vi.fn().mockRejectedValueOnce(new RecommendError());
    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/something went wrong/i));
  });

  it('shows a distinct message when the server never becomes healthy', async () => {
    const fakeRecommend = vi.fn().mockRejectedValueOnce(new ServerStartupTimeoutError());
    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/taking longer than usual/i));
  });

  it('rejects an oversized file before ever calling recommend', async () => {
    const fakeRecommend = vi.fn();
    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    await selectFile(makeCvFile('huge.pdf', 'application/pdf', 6 * 1024 * 1024));

    expect(screen.getByText(/over 5 mb/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /recommend jobs/i })).toBeDisabled();
    expect(fakeRecommend).not.toHaveBeenCalled();
  });

  it('rejects a wrong-MIME-type file before ever calling recommend', async () => {
    const fakeRecommend = vi.fn();
    render(<App recommend={fakeRecommend} waitForServer={async () => {}} />);

    await selectFile(makeCvFile('cv.exe', 'application/x-msdownload'));

    expect(screen.getByText(/unsupported file type/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /recommend jobs/i })).toBeDisabled();
    expect(fakeRecommend).not.toHaveBeenCalled();
  });
});

describe('App recommendations view', () => {
  const results = [
    makeRecommendation({ position: 'First Job', description: 'First description.', rerank_score: 0.9 }),
    makeRecommendation({ position: 'Second Job', description: 'Second description.', rerank_score: 0.5 }),
    makeRecommendation({ position: 'Third Job', description: 'Third description.', rerank_score: 0.1 }),
  ];

  async function renderRecommendations() {
    render(<App recommend={async () => ({ results })} waitForServer={async () => {}} />);
    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));
    await screen.findByRole('article');
    return user;
  }

  const detail = () => within(screen.getByRole('article'));
  const row = (name: RegExp) =>
    within(screen.getByRole('list', { name: /recommendations/i })).getByRole('button', { name });

  it('selects the first Recommendation by default', async () => {
    await renderRecommendations();

    expect(detail().getByRole('heading', { name: 'First Job' })).toBeInTheDocument();
    expect(detail().getByText('First description.')).toBeInTheDocument();
    expect(detail().getByText('100%')).toBeInTheDocument();
    expect(detail().getByText('Posted 2020-2023')).toBeInTheDocument();
    expect(row(/First Job/)).toHaveAttribute('aria-current', 'true');
  });

  it('renders the description as paragraphs', async () => {
    const results = [makeRecommendation({ description: 'About us.\n\nPython.\nDocker.' })];
    render(<App recommend={async () => ({ results })} waitForServer={async () => {}} />);
    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));
    await screen.findByRole('article');

    const paragraphs = screen.getByRole('article').querySelectorAll('[data-testid="description"] p');
    expect([...paragraphs].map((p) => p.textContent)).toEqual(['About us.', 'Python.\nDocker.']);
  });

  it('shows the detail of the clicked row', async () => {
    const user = await renderRecommendations();

    await user.click(row(/Third Job/));

    expect(detail().getByText('Third description.')).toBeInTheDocument();
    expect(row(/Third Job/)).toHaveAttribute('aria-current', 'true');
    expect(row(/First Job/)).not.toHaveAttribute('aria-current');
  });

  it('moves through the list order with Previous and Next', async () => {
    const user = await renderRecommendations();
    const previous = screen.getByRole('button', { name: /previous/i });
    const next = screen.getByRole('button', { name: /next/i });

    expect(previous).toBeDisabled();
    await user.click(next);
    expect(detail().getByText('Second description.')).toBeInTheDocument();
    await user.click(next);
    expect(detail().getByText('Third description.')).toBeInTheDocument();
    expect(next).toBeDisabled();
    await user.click(previous);
    expect(detail().getByText('Second description.')).toBeInTheDocument();
  });

  it('offers a way back to the list from the detail', async () => {
    const user = await renderRecommendations();

    await user.click(row(/Second Job/));
    await user.click(screen.getByRole('button', { name: /all jobs/i }));

    expect(screen.queryByRole('button', { name: /all jobs/i })).not.toBeInTheDocument();
  });

  it('returns to the same place in the list from the detail', async () => {
    const user = await renderRecommendations();
    document.documentElement.scrollTop = 300;

    await user.click(row(/Third Job/));
    expect(document.documentElement.scrollTop).toBe(0);
    await user.click(screen.getByRole('button', { name: /previous/i }));
    await user.click(screen.getByRole('button', { name: /all jobs/i }));

    expect(document.documentElement.scrollTop).toBe(300);
  });

  it('returns to an empty upload form with Upload new CV', async () => {
    const user = await renderRecommendations();

    await user.click(screen.getByRole('button', { name: /upload new cv/i }));

    expect(screen.getByRole('button', { name: /recommend jobs/i })).toBeDisabled();
    expect(screen.queryByRole('article')).not.toBeInTheDocument();
  });
});

describe('App server wake-up on load', () => {
  const noopRecommend = vi.fn();

  it('stays silent when the server answers immediately', async () => {
    render(<App recommend={noopRecommend} waitForServer={async () => {}} />);
    await waitFor(() => expect(screen.queryByText(/waking up the server/i)).not.toBeInTheDocument());
  });

  it('shows a banner while waking, then hides it once ready', async () => {
    let finish: () => void = () => {};
    const waitForServer = vi.fn(
      (_signal?: AbortSignal, onWaking?: () => void) =>
        new Promise<void>((resolve) => {
          onWaking?.();
          finish = resolve;
        }),
    );
    render(<App recommend={noopRecommend} waitForServer={waitForServer} />);

    expect(await screen.findByText(/waking up the server/i)).toBeInTheDocument();
    finish();
    await waitFor(() => expect(screen.queryByText(/waking up the server/i)).not.toBeInTheDocument());
  });

  it('shows a retry button when the server never comes up, and retries', async () => {
    const waitForServer = vi
      .fn<(signal?: AbortSignal, onWaking?: () => void) => Promise<void>>()
      .mockRejectedValueOnce(new ServerStartupTimeoutError())
      .mockResolvedValueOnce();
    render(<App recommend={noopRecommend} waitForServer={waitForServer} />);

    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: /retry/i }));
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument());
    expect(waitForServer).toHaveBeenCalledTimes(2);
  });
});

describe('App explanation and limits', () => {
  const limits = () => within(screen.getByRole('list', { name: 'Limits' }));

  it('states the limits on the landing page and under the Job detail', async () => {
    render(<App recommend={async () => ({ results: [makeRecommendation()] })} waitForServer={async () => {}} />);
    expect(limits().getByText(/data is from 2020-2023/)).toBeInTheDocument();

    const user = await selectFile(makeCvFile());
    await user.click(screen.getByRole('button', { name: /recommend jobs/i }));
    await screen.findByRole('article');

    expect(limits().getByText(/not an ATS score or a hiring decision/)).toBeInTheDocument();
  });

  it('opens and closes How it works from the header', async () => {
    render(<App recommend={vi.fn()} waitForServer={async () => {}} />);
    const user = userEvent.setup();
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'How it works' }));
    const dialog = within(screen.getByRole('dialog', { name: 'How it works' }));
    expect(dialog.getAllByRole('term').map((term) => term.textContent)).toEqual(['Read', 'Search', 'Rank']);

    await user.click(dialog.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});

describe('App privacy consent', () => {
  const submit = () => screen.getByRole('button', { name: /recommend jobs/i });
  const consent = () => screen.getByRole('checkbox', { name: /i agree/i });

  it('requires both a file and consent before submitting', async () => {
    render(<App recommend={vi.fn()} waitForServer={async () => {}} />);
    const user = userEvent.setup();

    await user.click(consent());
    expect(submit()).toBeDisabled();

    await selectFile(makeCvFile());
    expect(submit()).toBeEnabled();

    await user.click(consent());
    expect(submit()).toBeDisabled();
  });

  it('opens the policy from the header and from beside the checkbox', async () => {
    render(<App recommend={vi.fn()} waitForServer={async () => {}} />);
    const user = userEvent.setup();
    const triggers = screen.getAllByRole('button', { name: 'Privacy policy' });
    expect(triggers).toHaveLength(2);

    for (const trigger of triggers) {
      await user.click(trigger);
      const dialog = within(screen.getByRole('dialog', { name: 'Privacy policy' }));
      expect(dialog.getByText(/contact@leivadev\.com/)).toBeInTheDocument();
      expect(dialog.getByText(/never stored or logged/)).toBeInTheDocument();
      await user.click(dialog.getByRole('button', { name: 'Close' }));
    }
  });
});

describe('App source link', () => {
  it('links to the public repository from the header', () => {
    render(<App recommend={vi.fn()} waitForServer={async () => {}} />);

    expect(screen.getByRole('link', { name: 'GitHub' })).toHaveAttribute('href', 'https://github.com/leivadev/jobfit');
  });
});
