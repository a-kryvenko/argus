import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

// Raw colors and type sizes belong in src/app/globals.css only. The dashboard
// (Tailwind + shadcn) is checked separately by its own theme mapping.
const source = fileURLToPath(new URL('../src/', import.meta.url));
const exempt = [
  'app/globals.css',
  'app/dashboard/',
  // Rendered to PNG by next/og, which cannot read CSS variables.
  'app/observations/opengraph-image.tsx',
];

function files(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? files(path) : [path];
  });
}

const publicFiles = files(source)
  .map(path => ({ path, name: relative(source, path) }))
  .filter(({ name }) => !exempt.some(prefix => name.startsWith(prefix)));

function violations(extension, pattern) {
  return publicFiles.filter(({ name }) => name.endsWith(extension)).flatMap(({ path, name }) =>
    readFileSync(path, 'utf8').split('\n').flatMap((line, index) =>
      [...line.matchAll(pattern)].map(match => `${name}:${index + 1} ${match[0]}`)));
}

test('public stylesheets use color tokens instead of raw colors', () => {
  assert.deepEqual(violations('.css', /#[0-9a-fA-F]{3,8}\b/g), []);
  assert.deepEqual(violations('.css', /\b(?:rgba?|hsla?)\(/g), []);
});

test('public stylesheets use the type scale instead of px font sizes', () => {
  assert.deepEqual(violations('.css', /font(?:-size)?:\s*[^;]*\d+px/g), []);
});

test('public scripts use chart theme colors instead of hex values', () => {
  assert.deepEqual(violations('.tsx', /['"]#[0-9a-fA-F]{3,8}['"]/g), []);
  assert.deepEqual(violations('.ts', /['"]#[0-9a-fA-F]{3,8}['"]/g), []);
});

test('Tailwind classes use theme colors instead of the built-in palette', () => {
  const palette = /\b(?:bg|text|border|ring|fill|stroke)-(?:black|white|(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d+)/g;
  const found = files(source).filter(path => path.endsWith('.tsx'))
    .flatMap(path => [...readFileSync(path, 'utf8').matchAll(palette)].map(match => `${relative(source, path)} ${match[0]}`));
  assert.deepEqual(found, []);
});

test('public charts render no text below 12px', () => {
  const small = /fontSize(?::\s*|=\{?)['"]?(?:[0-9]|1[01])(?:px)?\b/g;
  assert.deepEqual([...violations('.tsx', small), ...violations('.ts', small)], []);
});
