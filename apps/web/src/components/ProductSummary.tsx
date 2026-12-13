import { forecastHeadline } from '@/forecast/outlook';
import type { ProductConfig } from '@/forecast/products';
import type { Forecast } from '@/forecast/types';

/** Product page lead: the current outlook first (when a release is loaded), then what the product is. */
export default function ProductSummary({ product, forecast }: { product: ProductConfig; forecast: Forecast | null | undefined }) {
  const headline = forecast ? forecastHeadline(forecast, product.headline) : null;
  return <>{headline && <><strong>{headline}</strong>{' '}</>}{product.description}</>;
}
