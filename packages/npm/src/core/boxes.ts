// Geometry of head boxes shared by the package's parts: the built-in detector drops duplicates by it and tracking
// matches heads across frames by it.

import type { Box } from "../contracts/types.js";

/** Returns the intersection over union of two boxes: 0 when they do not overlap, or when the union has no area. */
export function iou(a: Readonly<Box>, b: Readonly<Box>): number {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}
