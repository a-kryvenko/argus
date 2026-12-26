'use client';
import { useRef, type ReactNode } from 'react';

/** Tells a drag from a click. Distances count from where the drag began, click positions from the top left corner. */
export default function DragArea({ className, onStart, onMove, onPick, children }: {
  className: string;
  onStart: () => void;
  onMove: (dx: number, dy: number) => void;
  onPick: (x: number, y: number) => void;
  children: ReactNode;
}) {
  const gesture = useRef<{ pointer: number; x: number; y: number; moved: boolean }>(null);
  return <div className={className}
    onPointerDown={event => {
      if (event.button || gesture.current) return;
      gesture.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
      event.currentTarget.setPointerCapture(event.pointerId);
      onStart();
    }}
    onPointerMove={event => {
      const from = gesture.current;
      if (from?.pointer !== event.pointerId) return;
      const dx = event.clientX - from.x, dy = event.clientY - from.y;
      from.moved ||= Math.hypot(dx, dy) > 4;
      if (from.moved) onMove(dx, dy);
    }}
    onPointerUp={event => {
      const from = gesture.current;
      if (from?.pointer !== event.pointerId) return;
      gesture.current = null;
      const box = event.currentTarget.getBoundingClientRect();
      if (!from.moved) onPick(event.clientX - box.left, event.clientY - box.top);
    }}
    onPointerCancel={event => { if (gesture.current?.pointer === event.pointerId) gesture.current = null; }}>{children}</div>;
}
