import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fit, simulate, rules } from '../src/lib/model.ts'
import fixture from './fixture.json' with { type: 'json' }

test('Python and TypeScript agree on exact steps and OLS, intervals and AR(1)', () => {
  let i = 0
  const path = simulate(0.05, 0.3, 0.02, 0.3, fixture.z.length, () => fixture.z[i++])
  path.forEach((x, j) => assert.ok(Math.abs(x - fixture.path[j]) < 1e-12))
  for (const values of [fixture.path, path]) {
    const estimates = fit(values)
    for (const [key, expected] of Object.entries(fixture.expected))
      assert.ok(Math.abs(estimates[key] - expected) < 1e-10, key)
  }
})

test('non-reverting paths and trading limits', () => {
  assert.equal(fit(Array.from({ length: 50 }, (_, i) => i * i)).hl, Infinity)
  assert.deepEqual(rules(40), { days: 120, stop: 4, size: 0.5, eligible: true })
  assert.equal(rules(60.1).eligible, false)
  assert.equal(rules(2.1).days, 7)
})
