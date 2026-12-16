import { readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { parse } from 'csv-parse/sync'

export const root = resolve(process.cwd(), '..')
export const source = (file: string) => readFileSync(resolve(root, file), 'utf8')
export const base = import.meta.env.BASE_URL.replace(/\/?$/, '/')
export const github = __REPO__
export const fileLink = (file: string) =>
  github + '/blob/' + (process.env.GITHUB_SHA || 'main') + '/' + file
export type Row = Record<string, string>
export function rows(name: string): Row[] {
  return parse(source('csv/' + name + '.csv'), { columns: true, skip_empty_lines: true })
}
export const performance = rows('performance_metrics')
export const pairs = rows('pair_selection')
export const selected = pairs.filter((p) => p.set === 'selected')
export const corrected = pairs.filter((p) => p.bh_reject === 'True').length
export const trades = rows('trade_log')
export const stress = rows('cost_stress')
export const grid = rows('sensitivity_grid')
export const gross = stress.find((r) => r.universe === 'selected' && +r.cost_mult === 0)!
export const equity = rows('equity_curves')
export const rolling = rows('rolling_half_life')
export const date = (iso: string) =>
  new Date(iso).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    timeZone: 'UTC',
  })
export const period = [date(equity[0].date), date(equity.at(-1)!.date)]
export const n = (s: string | number, digits = 2) =>
  s === '' || s == null ? 'N/A' : s === 'inf' ? '∞' : Number(s).toFixed(digits).replace('-', '−')
export const pct = (s: string | number, digits = 2) =>
  s === '' ? 'N/A' : n(Number(s) * 100, digits) + '%'
export const labels = ['Half-life sized', 'Fixed size', 'SPY buy and hold']
export const headline = [
  ...['half_life_sized', 'fixed_size'].map((v) =>
    performance.find((r) => r.universe === 'selected' && r.variant === v)!,
  ),
  performance.find((r) => r.universe === 'benchmark')!,
]
export const main = headline[0]
export const charts = readdirSync(resolve(root, 'charts'))
  .filter((s) => /^\d\d_.*\.png$/.test(s))
  .sort()
export const readme = source('README.md')
export const report = source('REPORT.md')
export const windowDays = Number(report.match(/trailing (\d+)-day/)![1])
export const seed = Number(report.match(/random seed (\d+)/)![1])
export const testParams = source('tests/test_ou.py')
  .match(/THETA, MU, SIGMA = ([\d., ]+)/)![1]
  .split(',')
  .map(Number)

export function spark(key: string) {
  const values = equity.map((row) => +row[key])
  const low = Math.min(...values),
    range = Math.max(...values) - low || 1
  return values
    .map((v, i) =>
      [
        Number(((i * 150) / (values.length - 1)).toFixed(1)),
        Number((26 - (24 * (v - low)) / range).toFixed(1)),
      ].join(','),
    )
    .join(' ')
}
