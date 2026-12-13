import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { productsBySlug } from '@/forecast/products';
import { LEGACY_REPLAY_OFFSETS, parseOffset, type DemoIssue, type DemoManifest, type DemoPageBundle } from './replay';

type DemoSection = { key?: string; product?: string; includeObservations?: boolean; includeDensity?: boolean };

// The Now page combines three hourly releases; the other sections each read one directory.
const NOW_KEY = 'now';
const emptyIssue = JSON.stringify({ forecast: null, solarEvents: null, densityReleases: {} } satisfies DemoIssue);

function demoDirectory() {
  if (process.env.DEMO_HOURLY_PATH) return process.env.DEMO_HOURLY_PATH;
  let root = process.cwd();
  while (!existsSync(path.join(root, 'configs/project.yaml')) && path.dirname(root) !== root) root = path.dirname(root);
  return path.join(root, 'data/demo/hourly');
}

export function isDemoSectionPath(sectionPath: string): boolean {
  return ['/', '/forecasts', '/impacts/satellite-drag', '/impacts/power-grid', '/forecasts/solar-events'].includes(sectionPath) ||
    (sectionPath.startsWith('/forecasts/') && Object.hasOwn(productsBySlug, sectionPath.slice('/forecasts/'.length)));
}

export function isDemoVersion(version: unknown): version is string {
  return typeof version === 'string' && version !== 'current.json' && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(version);
}

function demoSection(manifest: DemoManifest, sectionPath: string): DemoSection {
  if (sectionPath === '/impacts/satellite-drag') return { key: 'leo', includeDensity: manifest.density_scenario_available };
  if (sectionPath === '/forecasts/solar-events') return { key: 'solar-events' };
  const available = manifest.available_variables_by_product;
  if (sectionPath === '/impacts/power-grid') {
    return { key: Object.hasOwn(available, 'geomagnetic-activity') ? 'geomagnetic-activity' : undefined };
  }
  if (sectionPath === '/') return { key: NOW_KEY, includeObservations: true };
  const product = sectionPath.startsWith('/forecasts/') ? sectionPath.slice('/forecasts/'.length) : undefined;
  return { product, key: product && Object.hasOwn(available, product) ? product : undefined, includeObservations: !!product };
}

function isMissing(error: unknown) {
  return (error as NodeJS.ErrnoException).code === 'ENOENT';
}

async function readJson<T>(filename: string): Promise<T> {
  return JSON.parse(await readFile(filename, 'utf8')) as T;
}

async function currentVersion(root: string) {
  const pointer = await readJson<{ version?: unknown } | null>(path.join(root, 'current.json'));
  if (!isDemoVersion(pointer?.version)) throw new Error('Invalid demo version pointer');
  return pointer.version;
}

async function readManifest(directory: string, version: string) {
  try {
    const manifest = await readJson<DemoManifest>(path.join(directory, 'manifest.json'));
    if (manifest?.schema_version !== 1 || manifest.version !== version || !Number.isFinite(Date.parse(manifest.event?.starts_at)) ||
      !manifest.available_variables_by_product || !manifest.models || typeof manifest.density_scenario_available !== 'boolean') {
      throw new Error('Invalid demo manifest');
    }
    const offsets = manifest.replay_offsets === undefined ? LEGACY_REPLAY_OFFSETS : manifest.replay_offsets;
    if (!Array.isArray(offsets) || offsets.length !== 2 ||
      !Number.isSafeInteger(offsets[0]) || !Number.isSafeInteger(offsets[1]) || offsets[0] > 0 || offsets[1] < 0) {
      throw new Error('Invalid demo replay offsets');
    }
    return { ...manifest, replay_offsets: offsets };
  } catch (error) {
    if (isMissing(error)) return null;
    throw error;
  }
}

function readIssue(directory: string, key: string, offset: number) {
  return readFile(path.join(directory, key, `${offset}.json`), 'utf8');
}

async function readNowIssue(directory: string, manifest: DemoManifest, offset: number) {
  // A published hour exists for every product directory (gaps are null releases), so a
  // missing file means the archive was pruned and is reported like any other missing hour.
  const read = async (key: string) => Object.hasOwn(manifest.available_variables_by_product, key) || key === 'solar-events'
    ? JSON.parse(await readIssue(directory, key, offset)) as DemoIssue : null;
  const [geomagnetic, speed, events] = await Promise.all([read('geomagnetic-activity'), read('solar-wind-speed'), read('solar-events')]);
  return JSON.stringify({
    forecast: null, solarEvents: events?.solarEvents ?? null, densityReleases: {},
    outlook: { geomagnetic: geomagnetic?.forecast ?? null, speed: speed?.forecast ?? null },
  } satisfies DemoIssue);
}

function readSectionIssue(directory: string, manifest: DemoManifest, key: string, offset: number) {
  return key === NOW_KEY ? readNowIssue(directory, manifest, offset) : readIssue(directory, key, offset);
}

export async function readDemoBundle(sectionPath: string, offsetText: string | null): Promise<DemoPageBundle | null> {
  try {
    const root = demoDirectory();
    const version = await currentVersion(root);
    const directory = path.join(root, version);
    const manifest = await readManifest(directory, version);
    if (!manifest) return null;

    const offset = parseOffset(offsetText, manifest.replay_offsets);
    const { product, key, includeObservations, includeDensity } = demoSection(manifest, sectionPath);
    const [observations, density_scenario, issue] = await Promise.all([
      includeObservations ? readJson<DemoPageBundle['observations']>(path.join(directory, 'observations.json')) : [],
      includeDensity ? readJson<DemoPageBundle['density_scenario']>(path.join(directory, 'density.json')) : undefined,
      key ? readSectionIssue(directory, manifest, key, offset) : null,
    ]);
    return {
      version: manifest.version,
      generated_at: manifest.generated_at,
      event: manifest.event,
      observation_source: manifest.observation_source,
      input_source: manifest.input_source,
      models: manifest.models,
      replay_offsets: manifest.replay_offsets,
      available_variables_by_product: manifest.available_variables_by_product,
      product,
      observations,
      density_scenario,
      initialIssue: issue === null ? null : { offset, data: JSON.parse(issue) as DemoIssue },
    };
  } catch (error) {
    if (!isMissing(error)) console.error('Demo archive unavailable:', error);
    return null;
  }
}

export async function readDemoIssue(sectionPath: string, offset: number, version: string): Promise<{ body: string } | 'invalid_offset' | 'version_mismatch' | null> {
  try {
    const root = demoDirectory();
    await currentVersion(root);
    const directory = path.join(root, version);
    const manifest = await readManifest(directory, version);
    if (manifest) {
      const [start, end] = manifest.replay_offsets;
      if (offset < start || offset > end) return 'invalid_offset';

      const { key } = demoSection(manifest, sectionPath);
      if (!key) return { body: emptyIssue };
      try {
        return { body: await readSectionIssue(directory, manifest, key, offset) };
      } catch (error) {
        if (!isMissing(error)) throw error;
      }
    }

    // Pruning can remove an expired archive between reading its manifest and its hour.
    const published = await currentVersion(root);
    return version !== published && await readManifest(path.join(root, published), published) ? 'version_mismatch' : null;
  } catch (error) {
    if (!isMissing(error)) console.error('Demo issue unavailable:', error);
    return null;
  }
}
