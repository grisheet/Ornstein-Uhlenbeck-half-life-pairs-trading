import { gaussian, simulate } from './model'
export function paths(seed: number, params: number[], length: number) {
  const [theta, mu, sigma] = params
  const normal = gaussian(seed)
  return Array.from({ length: 16 }, () =>
    simulate(theta, mu, sigma, mu, length, normal)
      .map((v, i) => ((i * 508) / length).toFixed(1) + ',' + (146 - (v - mu) * 605).toFixed(1))
      .join(' '),
  )
}
