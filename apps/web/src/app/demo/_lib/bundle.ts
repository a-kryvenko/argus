import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { products, productsBySlug } from '@/forecast/products';
import type { DemoIssue, DemoManifest, DemoPageBundle } from './replay';

type DemoSection = { key?: string; product?: string; includeObservations?: boolean; includeDensity?: boolean };

const emptyIssue = JSON.stringify({ forecast: null, solarEvents: null, densityReleases: {} } satisfies DemoIssue);

function demoDirectory() {
  if (process.env.DEMO_HOURLY_PATH) return process.env.DEMO_HOURLY_PATH;
  let root = process.cwd();
  while (!existsSync(path.join(root, 'configs/project.yaml')) && path.dirname(root) !== root) root = path.dirname(root);
  return path.join(root, 'data/demo/hourly');
}

export function isDemoSectionPath(sectionPath: string): boolean {
  return ['/', '/forecast', '/risk/drag', '/risk/gic', '/forecast/solar-events'].includes(sectionPath) ||
    (sectionPath.startsWith('/forecast/') && Object.hasOwn(productsBySlug, sectionPath.slice('/forecast/'.length)));
}

export function isDemoVersion(version: unknown): version is string {
  return typeof version === 'string' && version !== 'current.json' && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(version);
}

function demoSection(manifest: DemoManifest, sectionPath: string): DemoSection {
  if (sectionPath === '/risk/drag') return { key: 'leo', includeDensity: manifest.density_scenario_available };
  if (sectionPath === '/forecast/solar-events') return { key: 'solar-events' };
  const available = manifest.available_variables_by_product;
  if (sectionPath === '/risk/gic') {
    return { key: Object.hasOwn(available, 'geomagnetic-activity') ? 'geomagnetic-activity' : undefined };
  }
  const product = sectionPath === '/'
    ? products.find(product => Object.hasOwn(available, product.slug))?.slug
    : sectionPath.startsWith('/forecast/') ? sectionPath.slice('/forecast/'.length) : undefined;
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

async function readManifest(directory: string, version: string): Promise<DemoManifest | null> {
  try {
    const manifest = await readJson<DemoManifest>(path.join(directory, 'manifest.json'));
    if (manifest?.schema_version !== 1 || manifest.version !== version || !Number.isFinite(Date.parse(manifest.event?.starts_at)) ||
      !manifest.available_variables_by_product || !manifest.models || typeof manifest.density_scenario_available !== 'boolean') {
      throw new Error('Invalid demo manifest');
    }
    return manifest;
  } catch (error) {
    if (isMissing(error)) return null;
    throw error;
  }
}

function readIssue(directory: string, key: string, offset: number) {
  return readFile(path.join(directory, key, `${offset}.json`), 'utf8');
}

export async function readDemoBundle(sectionPath: string, offset: number): Promise<DemoPageBundle | null> {
  try {
    const root = demoDirectory();
    const version = await currentVersion(root);
    const directory = path.join(root, version);
    const manifest = await readManifest(directory, version);
    if (!manifest) return null;

    const { product, key, includeObservations, includeDensity } = demoSection(manifest, sectionPath);
    const [observations, density_scenario, issue] = await Promise.all([
      includeObservations ? readJson<DemoPageBundle['observations']>(path.join(directory, 'observations.json')) : [],
      includeDensity ? readJson<DemoPageBundle['density_scenario']>(path.join(directory, 'density.json')) : undefined,
      key ? readIssue(directory, key, offset) : null,
    ]);
    return {
      version: manifest.version,
      generated_at: manifest.generated_at,
      event: manifest.event,
      observation_source: manifest.observation_source,
      input_source: manifest.input_source,
      models: manifest.models,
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

export async function readDemoIssue(sectionPath: string, offset: number, version: string): Promise<{ body: string } | 'version_mismatch' | null> {
  try {
    const root = demoDirectory();
    const published = await currentVersion(root);
    const directory = path.join(root, version);
    const manifest = await readManifest(directory, version);
    if (!manifest) {
      return version !== published && await readManifest(path.join(root, published), published) ? 'version_mismatch' : null;
    }

    const { key } = demoSection(manifest, sectionPath);
    return { body: key ? await readIssue(directory, key, offset) : emptyIssue };
  } catch (error) {
    if (!isMissing(error)) console.error('Demo issue unavailable:', error);
    return null;
  }
}
