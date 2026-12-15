// Relative L2 distances, in display RGB. Interpolate in log space so small
// changes survive alongside the largest ripple in a trace.
export const normalizeDiff = d => Math.min(1, Math.log1p(Math.max(0, d) / 0.005) / Math.log1p(0.35 / 0.005))
export const diffStops = [
  [0, '#172936'],
  [0.005, '#20557a'],
  [0.02, '#397fd0'],
  [0.08, '#8b7cf6'],
  [0.2, '#ed8ec9'],
  [0.35, '#ffd4dc'],
].map(([d, hex]) => ({
  at: normalizeDiff(d),
  hex,
  rgb: hex
    .slice(1)
    .match(/../g)
    .map(c => parseInt(c, 16)),
}))

export function diffColor(d) {
  const t = normalizeDiff(d)
  const i = diffStops.findIndex(stop => stop.at >= t)
  if (i <= 0) return diffStops[0].hex
  const a = diffStops[i - 1],
    b = diffStops[i]
  const f = (t - a.at) / (b.at - a.at)
  return (
    '#' +
    a.rgb
      .map((v, j) =>
        Math.round(v + f * (b.rgb[j] - v))
          .toString(16)
          .padStart(2, '0'),
      )
      .join('')
  )
}
