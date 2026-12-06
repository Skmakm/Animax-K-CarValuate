/**
 * Round the axis up to a tidy maximum with evenly spaced ticks, so the last
 * label is a round percentage that fits instead of a clipped raw value.
 */
export function axisTicks(maxImpact: number): number[] {
  const step = maxImpact > 50 ? 20 : 10
  const top = Math.max(step, Math.ceil(maxImpact / step) * step)
  return Array.from({ length: top / step + 1 }, (_, i) => i * step)
}
