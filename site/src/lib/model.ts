// Daily units, as in ou.py. A seeded uniform stream and Box-Muller supply
// independent Gaussian innovations. NumPy uses a different random stream.
export function gaussian(seed: number) {
  let state = seed >>> 0
  function uniform() {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0
    return (state + 0.5) / 4294967296
  }
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
}

export function simulate(
  theta: number,
  mu: number,
  sigma: number,
  x0: number,
  steps: number,
  normal: () => number,
) {
  if (theta <= 0) throw new RangeError('Positive theta required')
  const decay = Math.exp(-theta)
  const sd = sigma * Math.sqrt(-Math.expm1(-2 * theta) / (2 * theta))
  const x = [x0]
  for (let i = 0; i < steps; i++) x.push(mu + (x[i] - mu) * decay + sd * normal())
  return x
}

export const halfLife = (theta: number) => (theta > 0 ? Math.LN2 / theta : Infinity)

export function fit(path: number[]) {
  const arr = path.filter((v) => !Number.isNaN(v))
  if (arr.length < 10) throw new RangeError('Need at least 10 observations')
  const x = arr.slice(0, -1)
  const n = x.length
  const dx = x.map((v, i) => arr[i + 1] - v)
  const sum = (values: number[]) => values.reduce((s, v) => s + v, 0)
  const mx = sum(x) / n,
    md = sum(dx) / n
  const sxx = sum(x.map((v) => (v - mx) ** 2))
  if (sxx <= 0) throw new RangeError('Lagged series has zero variance')
  const b = sum(x.map((v, i) => (v - mx) * (dx[i] - md))) / sxx
  const a = md - b * mx
  const sigma = Math.sqrt(sum(dx.map((d, i) => (d - (a + b * x[i])) ** 2)) / (n - 2))
  const theta = -b
  const radius = (1.959964 * sigma) / Math.sqrt(sxx)
  const lo = theta - radius,
    hi = theta + radius
  const phi = 1 + b
  return {
    theta,
    mu: b === 0 ? NaN : -a / b,
    sigma,
    lo,
    hi,
    hl: halfLife(theta),
    hlLo: halfLife(hi),
    hlHi: halfLife(lo),
    ar: phi > 0 && phi < 1 ? halfLife(-Math.log(phi)) : Infinity,
  }
}

// backtest.py time_stop_days, stop_z_level and the multiplier in position_weight.
export function rules(hl: number) {
  return {
    days: Math.max(1, Math.ceil(3 * hl)),
    stop: 3 + 0.5 * Math.min(hl / 20, 2),
    size: Math.min(1, 20 / hl),
    eligible: hl >= 2 && hl <= 60,
  }
}
