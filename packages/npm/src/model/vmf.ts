// Reading a prediction's kappa as a cone of directions. The FlexGaze model predicts a von Mises-Fisher distribution
// around the gaze direction; the coverage within a half-angle of the mean direction, and the half-angle that holds a
// given coverage, are inverses of each other. Neither caps the angle: a wide distribution gives a cone past 90 degrees.
// Both work with 1 - cos(angle) as 2 sin^2(angle / 2) and take square roots factor by factor, so they keep their
// precision for tiny angles and for kappas near the largest double.

/** The factor a predicted kappa is multiplied by before a cone is drawn from it; for drawing only. */
export const KAPPA_SCALE = 0.57;

/** Below this, log1p(x) and expm1(x) are x itself to the last bit, so they are worked with as x. */
const LINEAR = 2 ** -60;

/** Returns the half-angle in radians of the cone holding `coverage` (0 to 1) of a von Mises-Fisher distribution of
 *  concentration `kappa`, without a cap: a wide distribution gives a cone past 90 degrees. A kappa below 1e-6 counts as
 *  1e-6. */
export function vmfHalfAngle(kappa: number, coverage: number): number {
  // The whole distribution lies within 180 degrees of its mean direction, whatever kappa; the formula below can fall
  // short of that once expm1(-2 kappa) is rounded.
  if (coverage === 1) return Math.PI;
  const k = Math.max(kappa, 1e-6);
  // sin(halfAngle / 2) = sqrt(-log1p(coverage expm1(-2 kappa)) / (2 kappa)), the root taken before dividing by sqrt(2
  // kappa), and held to [0, 1].
  const tail = Math.expm1(-2 * k);
  const scaledTail = coverage * tail;
  // Where the product is tiny, -log1p of it is -coverage tail, whose root is taken factor by factor so that a coverage
  // near the smallest doubles is not lost to the product's underflow.
  const root =
    Math.abs(scaledTail) < LINEAR
      ? Math.sqrt(Math.max(0, coverage)) * Math.sqrt(-tail)
      : Math.sqrt(Math.max(0, -Math.log1p(scaledTail)));
  const sine = root / (Math.SQRT2 * Math.sqrt(k));
  return 2 * Math.asin(Math.min(1, sine));
}

/** Returns the coverage of `halfAngle` radians around the mean direction of a von Mises-Fisher distribution of
 *  concentration `kappa`: the fraction of the distribution that lies within it. A kappa below 1e-9 counts as 1e-9. */
export function vmfCoverage(kappa: number, halfAngle: number): number {
  const k = Math.max(kappa, 1e-9);
  // kappa sin^2(halfAngle / 2), squared after scaling the sine by sqrt(kappa).
  const scaled = Math.sqrt(k) * Math.sin(halfAngle / 2);
  const tail = Math.expm1(-2 * k);
  // Where 2 scaled^2 is tiny, expm1(-2 scaled^2) is -2 scaled^2, and the coverage 2 scaled^2 / -tail is squared only
  // once scaled is divided by sqrt(-tail / 2), so that it does not underflow to 0 first.
  if (Math.abs(scaled) < LINEAR) {
    const ratio = scaled / Math.sqrt(-tail / 2);
    return ratio * ratio;
  }
  return Math.expm1(-2 * scaled * scaled) / tail;
}
