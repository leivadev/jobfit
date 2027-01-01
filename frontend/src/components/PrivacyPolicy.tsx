import { InfoDialog } from './InfoDialog';

const SECTIONS = [
  {
    name: 'Who is responsible',
    text: 'Leivadev is the controller of your data. Contact: contact@leivadev.com.',
  },
  {
    name: 'Your CV',
    text: 'It is sent encrypted to our server, processed in memory to find matching jobs, and discarded. It is never stored or logged.',
  },
  {
    name: 'Your IP address',
    text: 'Used to limit how many requests one visitor can send, and held in memory only for that.',
  },
  {
    name: 'Hosting providers',
    text: 'Cloudflare serves this website and Microsoft Azure runs the server. They receive your IP address and may keep it in their own technical logs.',
  },
  {
    name: 'Our logs',
    text: 'For each request we record the file size, how long it took and whether it failed. We use no accounts, cookies or analytics.',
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
