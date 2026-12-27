import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { productsBySlug } from '@/forecast/products';
import { parseOffset, type DemoEvent, type DemoIssue, type DemoObservations, type DemoPageBundle } from './replay';

function demoDirectory() {
  return process.env.DEMO_PATH || path.resolve(process.cwd(), '../../data/demo');
}

export function isDemoSectionPath(section: string) {
  return ['/', '/conditions', '/aurora', '/impacts/satellite-drag', '/impacts/power-grid', '/conditions/solar-events'].includes(section) ||
    (section.startsWith('/conditions/') && Object.hasOwn(productsBySlug, section.slice('/conditions/'.length)));
}

export function isDemoEventId(id: unknown): id is string {
  return typeof id === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(id);
}

async function metadata(id: string): Promise<DemoEvent | null> {
  if (!isDemoEventId(id)) return null;
  try {
    const data = JSON.parse(await readFile(path.join(demoDirectory(), id, 'event_metadata.json'), 'utf8'));
    const { name, description, starts_at, generated_at, pages, replay_offsets } = data;
    if (data.schema_version !== 1 || data.id !== id || typeof name !== 'string' || typeof description !== 'string' ||
      !Number.isFinite(Date.parse(starts_at)) || !Number.isFinite(Date.parse(generated_at)) ||
      !Array.isArray(pages) || !Array.isArray(replay_offsets) || replay_offsets.length !== 2 ||
      !replay_offsets.every(Number.isSafeInteger) || replay_offsets[0] > 0 || replay_offsets[1] < 0) return null;
    return { id, name, description, starts_at, generated_at, pages, replay_offsets: data.replay_offsets };
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') console.error('Invalid demo metadata', id, error);
    return null;
  }
}

/** The pages with every quantity on them read all products of one hour. The archive stores each product on its own. */
async function overview(event: DemoEvent, read: (page: string) => Promise<string>) {
  const pages = event.pages.filter(page => Object.hasOwn(productsBySlug, page));
  const [now, ...products] = (await Promise.all(['now', ...pages].map(read))).map(body => JSON.parse(body) as DemoIssue);
  return JSON.stringify({
    as_of: now.as_of, solar_events: now.solar_events,
    // The CME scenario curves belong to the detailed pages.
    forecasts: Object.fromEntries(products.map(({ forecast }, index) => [productsBySlug[pages[index]].apiTarget, forecast && { ...forecast, cme_speed: undefined }])),
  });
}

/** The archive page behind a section with a page of its own. */
const archivePage = (section: string) => section === '/aurora' ? 'geomagnetic-activity' : path.basename(section);

async function snapshot(event: DemoEvent, section: string, offset: number) {
  if (!isDemoSectionPath(section)) return null;
  const together = section === '/' || section === '/conditions';
  if (!event.pages.includes(together ? 'now' : archivePage(section))) return null;
  const filename = offset > 0 ? `t+${offset}.json` : `t-${Math.abs(offset)}.json`;
  const read = (page: string) => readFile(path.join(demoDirectory(), event.id, 'snapshots', page, filename), 'utf8');
  // An admin may replace the whole event directory between these reads.
  const body = together ? await overview(event, read) : await read(archivePage(section));
  if ((await metadata(event.id))?.generated_at !== event.generated_at) return 'version_mismatch';
  const data = JSON.parse(body) as DemoIssue;
  if (Date.parse(data.as_of) !== Date.parse(event.starts_at) + offset * 3600000) return null;
  return { body, data };
}

async function observations(event: DemoEvent): Promise<DemoObservations> {
  return JSON.parse(await readFile(path.join(demoDirectory(), event.id, 'observations.json'), 'utf8'));
}

export async function demoEvents(): Promise<DemoEvent[]> {
  try {
    const entries = await readdir(demoDirectory(), { withFileTypes: true });
    const results = await Promise.all(entries.filter(entry => entry.isDirectory()).map(entry => metadata(entry.name)));
    return results.filter((item): item is DemoEvent => !!item)
      .sort((a, b) => Date.parse(b.starts_at) - Date.parse(a.starts_at) || a.id.localeCompare(b.id));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') console.error('Demo directory unavailable', error);
    return [];
  }
}

export async function readDemoBundle(events: DemoEvent[], event: DemoEvent, section: string, offsetText: string | null): Promise<DemoPageBundle | null> {
  try {
    const offset = parseOffset(offsetText, event.replay_offsets);
    // First, so that the version check in snapshot covers both reads.
    const history = await observations(event);
    const issue = await snapshot(event, section, offset);
    if (issue === 'version_mismatch') return null;
    return {
      event, events: events.map(({ id, name }) => ({ id, name })), observations: history,
      initialIssue: issue ? { offset, data: issue.data } : null,
    };
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') console.error('Demo archive unavailable', error);
    return null;
  }
}

export async function readDemoIssue(id: string, section: string, offset: number, version: string) {
  const event = await metadata(id);
  if (!event) return null;
  if (event.generated_at !== version) return 'version_mismatch';
  const [start, end] = event.replay_offsets;
  if (offset < start || offset > end) return 'invalid_offset';
  try {
    return await snapshot(event, section, offset);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') console.error('Demo snapshot unavailable', error);
    return null;
  }
}
