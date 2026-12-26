export type ProductVariable = {
  key: string;
  label: string;
  unit: string;
  quantile: boolean;
  /** `axisLabel` names the level beside its row in a chart, where the variable is already known. */
  thresholds: Array<{ value: number; label: string; axisLabel: string }>;
  /** The level that summaries and tiles report. */
  mainThreshold?: number;
  /** The measured quantity shown before the forecast. */
  observed: string;
  /** The value axis covers at least this range, so calm conditions do not look dramatic. */
  range: [number, number];
  /** Whether a storm drives the value up or down. */
  extreme: "highest" | "lowest";
};

import type { HeadlineRule } from "./outlook";
import { variables } from "../lib/variables";

export type ProductGroupKey = "solar-activity" | "solar-wind" | "geomagnetic";

export type ProductConfig = {
  slug: string;
  group: ProductGroupKey;
  apiTarget: string;
  title: string;
  description: string;
  variables: ProductVariable[];
  /** The plain-language outlook shown on catalog cards and as the product page's conclusion. */
  headline: HeadlineRule[];
};

export const products: ProductConfig[] = [
  {
    slug: "solar-wind-speed",
    group: "solar-wind",
    apiTarget: "solar-wind-speed",
    title: "Solar Wind Speed",
    description: "How fast the solar wind reaching Earth will be over the next four days, and the chance of high-speed streams.",
    headline: [{ key: "v", kind: "highest", unit: variables.v.unit }, { key: "v", kind: "chance", threshold: 500, label: "≥ 500 km/s" }],
    variables: [{
      key: "v", label: "Solar Wind Speed", unit: variables.v.unit, quantile: true, observed: "v", range: [300, 600], extreme: "highest",
      thresholds: [450, 500, 600].map(value => ({ value, label: `V ≥ ${value} km/s`, axisLabel: `≥ ${value}` })), mainThreshold: 500,
    }],
  },
  {
    slug: "solar-wind-density",
    group: "solar-wind",
    apiTarget: "solar-wind-density",
    title: "Solar Wind Plasma Density",
    description: "How dense the solar wind reaching Earth will be. Dense wind compresses Earth's magnetic field.",
    headline: [{ key: "n", kind: "highest", unit: variables.n.unit }],
    variables: [{ key: "n", label: "Plasma Density", unit: variables.n.unit, quantile: true, thresholds: [], observed: "n", range: [0, 10], extreme: "highest" }],
  },
  {
    slug: "solar-wind-temperature",
    group: "solar-wind",
    apiTarget: "solar-wind-temperature",
    title: "Solar Wind Temperature",
    description: "Proton temperature of the solar wind reaching Earth, hourly for up to four days.",
    headline: [{ key: "t", kind: "highest", unit: variables.t.unit }],
    variables: [{ key: "t", label: "Proton Temperature", unit: variables.t.unit, quantile: true, thresholds: [], observed: "t", range: [0, 200_000], extreme: "highest" }],
  },
  {
    slug: "hmf",
    group: "solar-wind",
    apiTarget: "hmf",
    title: "Heliospheric Magnetic Field",
    description: "Chance of a strong or southward interplanetary magnetic field, the main driver of geomagnetic storms.",
    headline: [{ key: "bs", kind: "chance", threshold: 10, label: "Bz ≤ −10 nT" }],
    variables: [
      {
        // The model forecasts the southward part of the field (bs = −Bz); measurements and levels are shown as Bz.
        key: "bs", label: variables.bs.label, unit: variables.bs.unit, quantile: false, observed: "bz", range: [-10, 10], extreme: "lowest",
        thresholds: [5, 10, 15].map(value => ({ value, label: `Bz ≤ −${value} nT`, axisLabel: `≤ −${value}` })), mainThreshold: 10,
      },
      {
        key: "bt", label: "Total HMF", unit: variables.bt.unit, quantile: false, observed: "bt", range: [0, 10], extreme: "highest",
        // The release also covers 5 nT, which quiet wind reaches too often to say anything.
        thresholds: [10, 15].map(value => ({ value, label: `Bt ≥ ${value} nT`, axisLabel: `≥ ${value}` })), mainThreshold: 10,
      },
    ],
  },
  {
    slug: "solar-radiation",
    group: "solar-activity",
    apiTarget: "solar-radiation",
    title: "Solar Radiation Indices",
    description: "Solar radio and ultraviolet output (F10.7, S10, M10, Y10) that heats the upper atmosphere and increases satellite drag.",
    headline: [{ key: "f10_7", kind: "highest", unit: variables.f10_7.unit, prefix: "F10.7: " }],
    variables: ([["f10_7", "F10.7"], ["s10", variables.s10.label], ["m10", variables.m10.label], ["y10", variables.y10.label]] as const)
      .map(([key, label]) => ({ key, label, unit: variables[key].unit, quantile: true, thresholds: [], observed: key, range: [80, 120], extreme: "highest" })),
  },
  {
    slug: "geomagnetic-activity",
    group: "geomagnetic",
    apiTarget: "geomagnetic-activity",
    title: "Geomagnetic Activity",
    description: "Chance of geomagnetic storms on the Kp scale, with the related ap index.",
    headline: [{ key: "kp", kind: "chance", threshold: 5, label: "a geomagnetic storm (Kp ≥ 5)" }],
    variables: [
      {
        key: "kp", label: "Kp Index", unit: variables.kp.unit, quantile: false, observed: "kp", range: [0, 9], extreme: "highest",
        thresholds: [4, 5, 6].map(value => ({ value, label: `Kp ≥ ${value}`, axisLabel: `≥ ${value}` })), mainThreshold: 5,
      },
      { key: "ap", label: "Ap Index", unit: variables.ap.unit, quantile: true, thresholds: [], observed: "ap", range: [0, 30], extreme: "highest" },
    ],
  },
  {
    slug: "dst",
    group: "geomagnetic",
    apiTarget: "dst",
    title: "Dst Index",
    description: "Storm-time disturbance of Earth's magnetic field. Strongly negative Dst marks a storm.",
    headline: [{ key: "dst", kind: "lowest", unit: variables.dst.unit }],
    variables: [{ key: "dst", label: "Dst Index", unit: variables.dst.unit, quantile: true, thresholds: [], observed: "dst", range: [-60, 30], extreme: "lowest" }],
  },
];

// Forecasts are grouped along the chain from the Sun to Earth's magnetic field.
export const productGroups: Array<{ key: ProductGroupKey; title: string; description: string }> = [
  { key: "solar-activity", title: "Solar activity", description: "Eruptions leaving the Sun and the solar output that heats the upper atmosphere." },
  { key: "solar-wind", title: "Solar wind", description: "Speed, density, temperature and magnetic field of the solar wind arriving at Earth." },
  { key: "geomagnetic", title: "Geomagnetic", description: "How strongly Earth's magnetic field is disturbed by the solar wind." },
];

// No prototype, so URL segments such as "constructor" never resolve to a product.
export const productsBySlug: Record<string, ProductConfig> = Object.assign(
  Object.create(null),
  Object.fromEntries(products.map(product => [product.slug, product])),
);

export function productApiPath(product: ProductConfig, suffix = "") {
  return `/forecasts/${product.apiTarget}${suffix}`;
}
