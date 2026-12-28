import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readFileSync, readdirSync } from 'node:fs'
import { parse } from 'csv-parse/sync'

const rows = (file) =>
  parse(readFileSync(new URL('../../csv/' + file + '.csv', import.meta.url)), {
    columns: true,
    skip_empty_lines: true,
  })
const equity = rows('equity_curves')

test('daily curves agree with the reported returns and maximum drawdowns', () => {
  const metrics = rows('performance_metrics')
  const variants = {
    sel_hl: ['selected', 'half_life_sized'],
    sel_fixed: ['selected', 'fixed_size'],
    exp_hl: ['exploratory', 'half_life_sized'],
    exp_fixed: ['exploratory', 'fixed_size'],
    SPY: ['benchmark', 'SPY_buy_and_hold'],
  }
  for (const [key, [universe, variant]] of Object.entries(variants)) {
    const summary = metrics.find((r) => r.universe === universe && r.variant === variant)
    let peak = 1,
      drawdown = 0
    for (const day of equity) {
      peak = Math.max(peak, +day[key])
      drawdown = Math.min(drawdown, day[key] / peak - 1)
    }
    assert.ok(Math.abs(drawdown - summary.max_drawdown) < 1e-9, key + ' drawdown')
    assert.ok(Math.abs(equity.at(-1)[key] - 1 - summary.total_return) < 1e-9, key + ' return')
  }
})

test('daily rolling estimates reproduce the out-of-sample regime flags', () => {
  const daily = rows('rolling_half_life').filter((r) => r.date >= equity[0].date)
  assert.deepEqual(
    daily.map((r) => r.date),
    equity.map((r) => r.date),
  )
  for (const stats of rows('rolling_half_life_stability')) {
    const flagged = daily.filter((r) => {
      const h = r[stats.pair]
      assert.ok(h === 'inf' || Number(h) > 0)
      return h === 'inf' || +h < +stats.null_hl_p01 || +h > +stats.null_hl_p99
    })
    assert.ok(
      Math.abs((100 * flagged.length) / daily.length - stats.oos_pct_days_flagged) < 1e-9,
      stats.pair,
    )
  }
})

test('all nine report figures have a PNG source', () => {
  const files = readdirSync(new URL('../../charts/', import.meta.url))
    .filter((s) => /^\d\d_.*\.png$/.test(s))
    .sort()
  assert.deepEqual(
    files.map((f) => Number(f.slice(0, 2))),
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
  )
})

test('both overview videos can start streaming before the full download', () => {
  for (const file of ['overview.mp4', 'overview-720p.mp4']) {
    const mp4 = readFileSync(new URL('../../media/' + file, import.meta.url))
    assert.equal(mp4.toString('ascii', 4, 8), 'ftyp', file)
    const metadata = mp4.indexOf('moov')
    assert.ok(metadata > 0 && metadata < mp4.indexOf('mdat'), file + ' needs fast start')
  }
})

test('the overview captions follow the narration and the transcript identifies the silent disclaimer', () => {
  const captions = readFileSync(new URL('../../media/overview.en.vtt', import.meta.url), 'utf8')
  const transcript = readFileSync(new URL('../../media/transcript.txt', import.meta.url), 'utf8')
  const [header, ...cues] = captions.trim().split(/\r?\n\r?\n/)
  assert.equal(header, 'WEBVTT')
  const spoken = cues.map((cue) => {
    const [, timing, ...lines] = cue.split(/\r?\n/)
    assert.match(timing, /^00:00:\d{2}\.\d{3} --> 00:00:\d{2}\.\d{3}( line:\d+%)?$/)
    return lines.join(' ')
  }).join(' ')
  const paragraphs = transcript.trim().split(/\r?\n\r?\n/)
  assert.equal(paragraphs.at(-1), '[On screen only] This is not financial advice.')
  assert.equal(paragraphs.slice(1, -1).join(' '), spoken)
  assert.match(spoken, /OU Research\. Can the gap close in time\?$/)
  // Keep the end cues above the title and disclaimer even with player controls visible.
  for (const cue of cues.slice(-2)) assert.match(cue, / line:8%\r?\n/)
})
