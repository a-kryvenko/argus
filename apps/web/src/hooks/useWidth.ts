'use client';
import { useEffect, useRef, useState } from 'react';

/** Tracks an element's width so an SVG chart can draw at its real size. */
export function useWidth<T extends Element>(initial = 800) {
  const element = useRef<T>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    if (!element.current) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(entry.contentRect.width);
    });
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  return [element, width] as const;
}
