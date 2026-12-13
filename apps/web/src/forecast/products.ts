export type ProductVariable = {
  key: string;
  label: string;
  unit: string;
  quantile: boolean;
  thresholds: Array<{ value: number; label: string }>;
};

import type { HeadlineRule } from "./outlook";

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
    headline: [{ key: "v", kind: "highest", unit: "km/s" }, { key: "v", kind: "chance", threshold: 500, label: "≥ 500 km/s" }],
    variables: [{
      key: "v", label: "Solar Wind Speed", unit: "km/s", quantile: true,
      thresholds: [450, 500, 600].map(value => ({ value, label: `V ≥ ${value} km/s` })),
    }],
  },
  {
    slug: "solar-wind-density",
    group: "solar-wind",
    apiTarget: "solar-wind-density",
    title: "Solar Wind Plasma Density",
    description: "How dense the solar wind reaching Earth will be. Dense wind compresses Earth's magnetic field.",
    headline: [{ key: "n", kind: "highest", unit: "cm⁻³" }],
    variables: [{ key: "n", label: "Plasma Density", unit: "cm⁻³", quantile: true, thresholds: [] }],
  },
  {
    slug: "solar-wind-temperature",
    group: "solar-wind",
    apiTarget: "solar-wind-temperature",
    title: "Solar Wind Temperature",
    description: "Proton temperature of the solar wind reaching Earth, hourly for up to four days.",
    headline: [{ key: "t", kind: "highest", unit: "K" }],
    variables: [{ key: "t", label: "Proton Temperature", unit: "K", quantile: true, thresholds: [] }],
  },
  {
    slug: "hmf",
    group: "solar-wind",
    apiTarget: "hmf",
    title: "Heliospheric Magnetic Field",
    description: "Chance of a strong or southward interplanetary magnetic field, the main driver of geomagnetic storms.",
    headline: [{ key: "bs", kind: "chance", threshold: 10, label: "southward Bz ≥ 10 nT" }],
    variables: [
      {
        key: "bt", label: "Total HMF", unit: "nT", quantile: false,
        thresholds: [5, 10, 15].map(value => ({ value, label: `≥ ${value} nT` })),
      },
      {
        key: "bs", label: "Southward Bz", unit: "nT", quantile: false,
        thresholds: [5, 10, 15].map(value => ({ value, label: `≥ ${value} nT` })),
      },
    ],
  },
  {
    slug: "solar-radiation",
    group: "solar-activity",
    apiTarget: "solar-radiation",
    title: "Solar Radiation Indices",
    description: "Solar radio and ultraviolet output (F10.7, S10, M10, Y10) that heats the upper atmosphere and increases satellite drag.",
    headline: [{ key: "f10_7", kind: "highest", unit: "sfu", prefix: "F10.7: " }],
    variables: [
      { key: "f10_7", label: "F10.7", unit: "sfu", quantile: true, thresholds: [] },
      { key: "s10", label: "S10", unit: "index", quantile: true, thresholds: [] },
      { key: "m10", label: "M10", unit: "index", quantile: true, thresholds: [] },
      { key: "y10", label: "Y10", unit: "index", quantile: true, thresholds: [] },
    ],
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
        key: "kp", label: "Kp Index", unit: "index", quantile: false,
        thresholds: [4, 5, 6].map(value => ({ value, label: `Kp ≥ ${value}` })),
      },
      { key: "ap", label: "Ap Index", unit: "index", quantile: true, thresholds: [] },
    ],
  },
  {
    slug: "dst",
    group: "geomagnetic",
    apiTarget: "dst",
    title: "Dst Index",
    description: "Storm-time disturbance of Earth's magnetic field. Strongly negative Dst marks a storm.",
    headline: [{ key: "dst", kind: "lowest", unit: "nT" }],
    variables: [{ key: "dst", label: "Dst Index", unit: "nT", quantile: true, thresholds: [] }],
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
