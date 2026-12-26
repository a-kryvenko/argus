import { notFound } from "next/navigation";

import { productsBySlug } from "@/forecast/products";
import MetricsProduct from "@/app/accuracy/_components/MetricsProduct";

export default async function ProductAccuracyPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const product = productsBySlug[slug];
  if (!product) notFound();
  return <MetricsProduct product={product} />;
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const product = productsBySlug[slug];
  if (!product) return { title: "Not found" };
  return { title: `${product.title} accuracy`, description: product.description };
}
