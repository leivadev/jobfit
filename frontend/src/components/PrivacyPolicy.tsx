import { InfoDialog } from './InfoDialog';

const SECTIONS = [
  {
    name: 'Who runs JobFit',
    text: 'Leivadev. Contact: contact@leivadev.com.',
  },
  {
    name: 'Your CV',
    text: 'It is sent encrypted to the server, processed in memory to find matching jobs, and discarded. It is never stored or logged, so I cannot see it, its file name or your results.',
  },
  {
    name: 'What I can see',
    text: 'For each request: when it happened, the file size, how long it took and whether it failed, with the type of error.',
  },
  {
    name: 'Your IP address',
    text: 'The server holds it in memory to limit how many requests one visitor can send. Cloudflare (website) and Microsoft Azure (server) also receive it, and their technical logs, which I can access, may include it.',
  },
  {
    name: 'Tracking',
    text: 'No accounts, cookies or analytics.',
  },
];

export function PrivacyPolicy() {
  return (
    <InfoDialog triggerLabel="Privacy policy" title="Privacy policy">
      {SECTIONS.map(({ name, text }) => (
        <section key={name} className="mt-4">
          <h3 className="font-medium text-gray-900">{name}</h3>
          <p className="text-sm leading-6">{text}</p>
        </section>
      ))}
    </InfoDialog>
  );
}
