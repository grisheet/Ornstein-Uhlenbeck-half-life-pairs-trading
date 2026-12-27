import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { parse } from 'csv-parse/sync'
import { attachments, auditIntervals, bundle, decision, explorer, paper, tag } from '../src/lib/release.ts'

const read = path => readFileSync(new URL('../../' + path, import.meta.url))
const hash = path => createHash('sha256').update(read(path)).digest('hex')
const brief = read('research/fieldwork/reference/brief.json').toString().trim()

test('the website offers the reviewed ZIP and matching standalone downloads', () => {
  assert.equal(tag, 'v1.0.0')
  assert.equal(hash(bundle.path), '274395a99080a9059e312b11571cd15181cc96d8e2e246f254b19c93fb3d6e4f')
  const sums = read('downloads/' + tag + '/SHA256SUMS.txt').toString()
  assert.equal(sums, [explorer, paper].map(f => hash(f.path) + '  ' + f.name + '\n').join(''))
  const standalone = read('research/fieldwork/report.html.in').toString()
    .replace('__RESULTS__', () => brief.replaceAll('<', '\\u003c'))
  assert.equal(read(explorer.path).toString(), standalone)
  assert.ok(!standalone.includes('__RESULTS__'))
})

test('the public file list contains only tagged research and the three approved downloads', () => {
  const inventoryPath = 'research/release/FILES.sha256'
  const rows = read(inventoryPath).toString().trim().split('\n')
  assert.equal(rows.length, 622)
  assert.equal(hash(inventoryPath), '454993f2118dc7c38de6889294c43f85f9c14030d8c1f89d646090d49961cc60')
  const inventory = new Set(rows)
  const downloads = new Set([explorer.path, bundle.path, 'downloads/' + tag + '/SHA256SUMS.txt'])
  const files = [paper, ...attachments]
  assert.equal(new Set(files.map(f => f.path)).size, files.length)
  assert.equal(new Set(files.map(f => f.name)).size, files.length)
  for (const f of files) {
    if (downloads.delete(f.path) || f.path === inventoryPath) continue
    assert.ok(inventory.has(hash(f.path) + '  ' + f.path), f.path)
  }
  assert.equal(downloads.size, 0)
})

test('the four plotted intervals match the published annual means and decision', () => {
  const { intervals } = JSON.parse(brief)
  const rows = auditIntervals(intervals)
  const reference = parse(read('research/fieldwork/reference/intervals.csv'), { columns: true })
  assert.equal(rows.length, 4)
  assert.equal(decision.comparisons, reference.length)
  assert.equal(decision.capital_authorized, false)
  for (const row of rows) {
    const target = reference.find(r => r.group === row.group && r.block === '4' &&
      r.endpoint === (row.stress ? 'stress' : 'annual'))
    for (const field of ['estimate', 'lower', 'upper']) assert.equal(row[field], Number(target[field]))
  }
  assert.throws(() => auditIntervals(intervals.slice(1)), /audit/)
  assert.throws(() => auditIntervals(intervals.map(r => ({ ...r, lower: 0.0001 }))), /audit/)
  assert.throws(() => auditIntervals(intervals.map(r => ({ ...r, upper: 0.02 }))), /chart scale/)
})
