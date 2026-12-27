import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { test } from 'node:test'
import { parse } from 'csv-parse/sync'

const root = new URL('../../research/', import.meta.url)
const load = (path) => readFileSync(new URL(path, root), 'utf8')
const table = (name) => parse(load('midcap/payoff/reference/' + name + '.csv'), {columns:true})
const data = JSON.parse(load('midcap/payoff/visual/balances.json'))
const main = table('summary')
const short = table('short_summary')
const aliases = {main:'rank',quick:'rank',quickCross:'cross'}

test('all ten portfolios reconcile to their own summary and trading dates', () => {
  assert.equal(Object.keys(data).length, 10)
  for (const [id, portfolio] of Object.entries(data)) {
    const rows = portfolio.short ? short : main
    const ref = rows.find((row) => row.group === (aliases[id] ?? id))
    assert.ok(ref, id)
    assert.equal(portfolio.signals, +ref.signals)
    assert.equal(portfolio.trades, +ref.trades)
    assert.ok(Math.abs(portfolio.exposure - ref.exposure) < 1e-12)
    for (let i = 1; i < portfolio.months.length; i++)
      assert.ok(portfolio.months[i] > portfolio.months[i-1])
    for (const [scenario, {balances, dd}] of Object.entries(portfolio.values)) {
      assert.equal(portfolio.months.length + 1, balances.length)
      assert.equal(balances[0], 1)
      assert.ok(ref[scenario] && Math.abs(balances.at(-1) - 1 - ref[scenario]) < 1e-9, id + ' ' + scenario)
      let peak = 1
      for (const v of balances) {
        assert.ok(v > 0 && Number.isFinite(v))
        peak = Math.max(peak, v)
        assert.ok(v / peak - 1 >= dd - 1e-9, 'monthly decline exceeds daily drawdown')
      }
    }
  }
})

test('all five sizing tables distinguish capital, per-order fees and stress', () => {
  const rows = table('sizing')
  const seen = Object.keys(data).filter((id) => data[id].sizing)
  assert.equal(seen.length, 5)
  for (const key of seen) {
    const view = data[key].sizing
    assert.equal(Object.keys(view).length, 2)
    for (const [start, examples] of Object.entries(view)) {
      const expected = rows.filter((r) => r.group === (aliases[key] ?? key) && +r.start === +start &&
        !(r.case === 'joint' && r.mode === 'dollars'))
      assert.equal(expected.length, 4)
      assert.equal(examples.length, 4)
      examples.forEach((example, i) => {
        const r = expected[i]
        assert.equal(example.trades, +r.trades)
        assert.equal(example.trades + example.skipped, +r.approved)
        assert.equal(example.fees, +r.commission)
        assert.ok(Math.abs(example.ending - r.ending) < 1e-7)
        assert.ok(Math.abs(example.total - r.total) < 1e-10)
      })
    }
  }
})

test('homepage figures reflect the planned test and separate exploratory account', () => {
  assert.equal(data.main.trades, 157)
  assert.equal(data.combined.trades, 290)
  assert.equal(data.main.short, false)
  assert.equal(data.combined.short, true)
  const result = (id, scenario) => (100 * (data[id].values[scenario].balances.at(-1) - 1)).toFixed(2)
  assert.equal(result('main','standard'),'-2.12')
  assert.equal(result('main','joint'),'-3.43')
  assert.equal(result('combined','standard'),'1.59')
  assert.equal(result('combined','joint'),'-1.95')
  const risk = table('short_influence').find((r) => r.group === 'combined' && r.case === 'standard')
  assert.equal(risk.best_year,'2008')
  assert.equal((100*risk.without_year).toFixed(2),'0.07')
  const hold = table('predictions').find((r) => r.group === 'rank' && +r.stage === 5 &&
    r.cohort === 'selected' && r.decision === 'positive')
  assert.equal((100*hold.actual).toFixed(2),'-0.70')
})

test('all five report links lead to a complete PDF included in the project', () => {
  const manifests = readFileSync(new URL('../src/lib/studies.ts', import.meta.url), 'utf8')
  const links = Array.from(manifests.matchAll(/file:\s*['"]([a-zA-Z-]+\.pdf)['"]/g), m => m[1])
  assert.equal(links.length, 5)
  assert.deepEqual(links.sort(),readdirSync(new URL('reports/',root)).sort())
  for (const name of links) {
    const bytes=readFileSync(new URL('reports/' + name,root))
    assert.equal(bytes.toString('ascii',0,5),'%PDF-')
    assert.ok(bytes.subarray(-128).includes('%%EOF'))
    assert.ok(load('README.md').includes('(reports/' + name + ')'))
  }
})

test('the forecast explorer and annual curves agree with all 180 account summaries', () => {
  const briefing = JSON.parse(load('horizon/reference/briefing.json'))
  const summary = parse(load('horizon/reference/accounts.csv'), {columns:true})
  const key = b => [b.group, b.start, b.segment, b.case, b.policy].join('/')
  const indexed = new Map(summary.map(b => [key(b), b]))
  assert.equal(indexed.size,180)
  for(const b of briefing.books){
    const ref = indexed.get(key(b))
    assert.ok(ref,key(b))
    assert.equal(b.trades, +ref.trades)
    assert.equal(b.years.length, b.start === 2025 ? 2 : 20)
    const total = b.years.reduce((account, year) => account * (1 + year), 1) - 1
    assert.ok(Math.abs(b.total - total) < 1e-12)
    assert.ok(Math.abs(b.total - Number(ref.total)) < 1e-12)
    indexed.delete(key(b))
  }
  assert.equal(indexed.size,0)
  assert.equal(briefing.intervals.length,32)
  assert.ok(briefing.intervals.every(r => !r.passed))
  assert.equal(briefing.intervals.filter(r => r.adverse).length,4)
  assert.equal(briefing.forecast.filter(r => r.start < 2025).reduce((n,r)=>n+r.signals,0),8004)
  assert.ok(briefing.coverage.every(r => r.filed < r.quarter && r.filing.startsWith('https://www.sec.gov/Archives/')))
  assert.equal(load('horizon/report.html.in').split('__RESULTS__').length,2)
})

test('the costs explorer reconciles to all 30 accounts, 28 intervals and eight capacity cases', () => {
  const report = JSON.parse(load('fieldwork/reference/brief.json'))
  const rows = parse(load('fieldwork/reference/execution.csv'), { columns: true })
  const key = b => [b.group,b.case,b.policy].join('/')
  const accounts = new Map(rows.filter(r => r.start === '2005').map(r => [key(r), r]))
  assert.equal(accounts.size,30)
  for (const b of report.books) {
    const row = accounts.get(key(b))
    assert.ok(row)
    assert.equal(b.trades,+row.trades)
    assert.equal(b.years.length,20)
    assert.ok(Math.abs(b.years.reduce((v,r) => v*(1+r),1) - 1 - Number(row.total)) < 1e-12)
    assert.equal(b.total,+row.total)
    accounts.delete(key(b))
  }
  assert.equal(accounts.size,0)
  assert.equal(report.intervals.length,28)
  assert.ok(report.intervals.every(r => r.lower < 0 && r.upper > 0 && r.invalid === 0))
  assert.equal(report.capacity.length,8)
  assert.ok(report.capacity.every(r => Math.abs(r.before-r.borrow-r.crossing-r.impact-r.net) < 1e-7))
  assert.equal(load('fieldwork/report.html.in').split('__RESULTS__').length,2)
})

test('cash overlays use a shared hurdle on the original dates', () => {
  const report = JSON.parse(load('fieldwork/reference/brief.json'))
  const rows = parse(load('fieldwork/reference/cash.csv'), {columns:true})
  assert.equal(report.cash.length,16)
  assert.equal(rows.length,16)
  assert.equal(new Set(report.cash.map(r => r.cash)).size,1)
  report.cash.forEach((r,i) => {
    assert.equal(r.sessions,5033)
    assert.equal(r.group,rows[i].group)
    assert.equal(r.case,rows[i].case)
    assert.equal(r.drag_bp,+rows[i].drag_bp)
    assert.equal(r.total,+rows[i].total)
    assert.ok(Math.abs(r.total-r.cash-r.advantage)<1e-12)
    assert.equal(r.advantage>0,r.break_even_bp>r.drag_bp)
  })
})
