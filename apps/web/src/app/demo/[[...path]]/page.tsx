import { notFound, redirect } from 'next/navigation';
import { demoEvents, isDemoSectionPath, readDemoBundle } from '../_lib/bundle';
import { demoHref, parseOffset } from '../_lib/replay';
import DemoWorkspace from '../_components/DemoWorkspace';

export const dynamic = 'force-dynamic';
export const metadata = { title: 'Historical demo', robots: { index: false, follow: false } };

// Resolve old section links only after checking for a published event with that ID.
function legacySection(path: string[]) {
  const section = `/${path.join('/')}`;
  if (section === '/live') return '/conditions';
  if (section === '/leo' || section === '/risk/drag') return '/impacts/satellite-drag';
  if (section === '/risk/gic') return '/impacts/power-grid';
  return section.replace(/^\/(forecast|products)(?=\/|$)/, '/conditions');
}

export default async function DemoPage({ params, searchParams }: {
  params: Promise<{ path?: string[] }>;
  searchParams: Promise<{ event?: string | string[]; offset?: string | string[] }>;
}) {
  const { path = [] } = await params;
  const { event: legacyId, offset } = await searchParams;
  const offsetText = (Array.isArray(offset) ? offset[0] : offset) ?? null;
  const events = await demoEvents();
  const selected = events.find(event => event.id === path[0]);
  const section = selected ? `/${path.slice(1).join('/')}` : legacySection(path);
  if (!isDemoSectionPath(section)) notFound();

  const event = selected ?? (legacyId === undefined ? events[0] : events.find(item => item.id === legacyId));
  if (!event) {
    if (legacyId !== undefined) notFound();
    return <DemoWorkspace bundle={null} sectionPath={section} />;
  }
  if (!selected || legacyId !== undefined) {
    redirect(demoHref(section, event.id, offsetText === null ? undefined : parseOffset(offsetText, event.replay_offsets)));
  }
  const bundle = await readDemoBundle(events, event, section, offsetText);
  if (!bundle) notFound();
  return <DemoWorkspace key={event.id} bundle={bundle} sectionPath={section} />;
}
