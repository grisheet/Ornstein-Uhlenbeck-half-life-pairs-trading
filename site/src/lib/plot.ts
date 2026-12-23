import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { gaussian, simulate, fit, halfLife, rules } from './model'
import type { Row } from './data'

// uPlot draws on canvas, so resolve the same CSS colors as the HTML legend on each draw.
const style = getComputedStyle(document.documentElement)
const color = (name: string) => style.getPropertyValue('--' + name).trim()
const get = <T extends HTMLElement = HTMLElement>(el: ParentNode, selector: string) =>
  el.querySelector<T>(selector)!
const input = (id: string) => get<HTMLInputElement>(document, '#' + id)
const fmt = (v: number, d = 2) => (isFinite(v) ? v.toFixed(d).replace('-', '−') : '∞')
const axis: uPlot.Axis = {
  font: '12px "IBM Plex Mono", monospace',
  stroke: () => color('muted'),
  grid: { stroke: () => color('grid'), width: 1 },
  ticks: { show: false },
  gap: 9,
}
type Line = { name: string; values: (number | null)[]; dashed?: boolean }
type Regimes = { low: number; high: number; split: number }

// Match the percentile band and flags in report.plot_rolling_half_life.
// Use canvas coordinates so zoom and device pixel ratio do not shift the band.
function regimeLayer(values: Line['values'], band: Regimes) {
  return (u: uPlot) => {
    const {
      ctx,
      bbox: { left, top, width, height },
    } = u
    const y = (days: number) => u.valToPos(Math.max(1, Math.min(days, 1000)), 'y', true)
    const x = (i: number) => u.valToPos(i, 'x', true)
    ctx.save()
    ctx.beginPath()
    ctx.rect(left, top, width, height)
    ctx.clip()
    ctx.fillStyle = color('band')
    ctx.fillRect(left, y(band.high), width, y(band.low) - y(band.high))
    ctx.fillStyle = color('flag')
    let start = -1
    for (let i = 0; i <= values.length; i++) {
      const value = values[i]
      const flagged = i < values.length && (value === null || value < band.low || value > band.high)
      if (flagged && start < 0) start = i
      if (!flagged && start >= 0) {
        const from = x(start - 0.5)
        ctx.fillRect(from, top, Math.max(1, x(i - 0.5) - from), height)
        start = -1
      }
    }
    ctx.strokeStyle = color('body')
    ctx.setLineDash([3, 4])
    ctx.beginPath()
    ctx.moveTo(x(band.split), top)
    ctx.lineTo(x(band.split), top + height)
    ctx.stroke()
    ctx.restore()
  }
}

function graph(root: HTMLElement) {
  const box = get(root, '.plot'),
    scrub = get<HTMLInputElement>(root, '.scrub'),
    output = get(root, '.readout')
  let chart: uPlot | undefined
  new MutationObserver(() => chart?.redraw()).observe(document.documentElement, {
    attributeFilter: ['data-theme'],
  })
  new ResizeObserver(() => {
    if (chart && box.clientWidth) chart.setSize({ width: box.clientWidth, height: box.clientHeight })
  }).observe(box)
  return (dates: string[], lines: Line[], kind: 'demo' | 'rolling' | 'equity', band?: Regimes) => {
    chart?.destroy()
    const end = dates.length - 1
    const log = kind === 'rolling'
    const label = (i: number) => (kind === 'demo' ? 'Day ' + dates[i] : dates[i])
    scrub.max = String(end)
    const metrics = [label(0), ...lines.map((l) => l.name)].map((text, i) => {
      const span = document.createElement('span')
      if (i) {
        span.style.setProperty('--color', `var(--series-${i})`)
        span.className = lines[i - 1].dashed ? 'dash' : 'line'
      }
      span.textContent = text
      return span
    })
    output.replaceChildren(...metrics)
    function read(i: number) {
      metrics[0].textContent = label(i)
      if (band) {
        const hl = lines[0].values[i]
        const flagged = hl === null || hl < band.low || hl > band.high
        metrics[0].textContent +=
          (i < band.split ? ' · Formation' : ' · Out of sample') + (flagged ? ' · Flagged' : '')
      }
      lines.forEach((line, j) => {
        const v = line.values[i]
        metrics[j + 1].textContent =
          line.name + ' ' + (v === null ? '∞' : log ? fmt(v, 1) + ' d' : fmt(v, 3))
      })
      scrub.value = String(i)
      scrub.setAttribute('aria-valuetext', metrics.map((m) => m.textContent).join(', '))
    }
    const opts: uPlot.Options = {
      width: box.clientWidth,
      height: box.clientHeight,
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, lock: false, y: false },
      scales: { x: { time: false }, y: log ? { distr: 3, range: [1, 1000] } : {} },
      series: [
        {},
        ...lines.map((l, j) => ({
          label: l.name,
          stroke: () => color('series-' + (j + 1)),
          width: 1.6,
          dash: l.dashed ? [7, 5] : [],
          points: { show: false },
        })),
      ],
      axes: [
        {
          ...axis,
          space: kind === 'demo' ? 48 : 82,
          splits: (_u, _i, min, max) => {
            const step = Math.ceil(
              (max - min) /
                Math.max(2, Math.floor((box.clientWidth - 80) / (kind === 'demo' ? 60 : 92))),
            )
            return Array.from({ length: Math.floor((max - min) / step) + 1 }, (_, i) => min + i * step)
          },
          values: (_u, ticks) =>
            ticks.map((t) => (dates[t] ? (kind === 'demo' ? dates[t] : dates[t].slice(0, 7)) : '')),
        },
        { ...axis, size: 58, ...(log ? { splits: () => [1, 10, 100, 1000] } : {}) },
      ],
      hooks: {
        drawClear: band ? [regimeLayer(lines[0].values, band)] : [],
        setCursor: [(u) => read(u.cursor.idx ?? end)],
      },
    }
    chart = new uPlot(opts, [dates.map((_, i) => i), ...lines.map((l) => l.values)], box)
    read(end)
    scrub.oninput = () => {
      const i = scrub.valueAsNumber
      chart!.setCursor({ left: chart!.valToPos(i, 'x'), top: 5 })
      read(i)
    }
    root.classList.remove('pending')
    root.setAttribute('aria-busy', 'false')
  }
}

export function initDemo(el: HTMLElement) {
  const draw = graph(el)
  const form = get<HTMLFormElement>(el, 'form')
  const mu = Number(el.dataset.mu)
  function update() {
    const valid = form.checkValidity()
    input('seed').setAttribute('aria-invalid', String(!valid))
    get(el, '#seed-error').hidden = valid
    if (!valid) return
    const [theta, sigma, days, seed] = ['theta', 'sigma', 'days', 'seed'].map(
      (id) => input(id).valueAsNumber,
    )
    for (const out of form.querySelectorAll('output')) out.value = input(out.htmlFor[0]).value
    const x = simulate(theta, mu, sigma, mu, days - 1, gaussian(seed))
    const f = fit(x),
      hl = halfLife(theta),
      r = rules(f.hl)
    const values = [
      fmt(theta, 4),
      fmt(f.theta, 4),
      fmt(f.lo, 4) + ' to ' + fmt(f.hi, 4),
      fmt(hl),
      fmt(f.hl),
      fmt(f.hlLo) + ' to ' + fmt(f.hlHi),
      fmt(hl),
      fmt(f.ar),
      'N/A',
      fmt(sigma, 4),
      fmt(f.sigma, 4),
      'N/A',
      fmt(mu, 3),
      fmt(f.mu, 3),
      'N/A',
    ]
    el.querySelectorAll('td').forEach((td, i) => (td.textContent = values[i]))
    const rulesText = [r.days + ' d', fmt(r.stop) + ' σ', fmt(r.size) + '×']
    el.querySelectorAll('dd').forEach(
      (dd, i) => (dd.textContent = isFinite(f.hl) ? rulesText[i] : 'N/A'),
    )
    get(el, '#eligibility').textContent = r.eligible
      ? 'The estimate passes the 2 to 60 day entry filter.'
      : 'No entry. The estimate falls outside the 2 to 60 day range.'
    draw(
      x.map((_, i) => String(i + 1)),
      [
        { name: 'Spread', values: x },
        { name: 'Mean', values: x.map(() => mu), dashed: true },
      ],
      'demo',
    )
  }
  form.oninput = update
  form.onreset = () => setTimeout(update, 0)
  form.onsubmit = (e) => {
    e.preventDefault()
    update()
  }
  get(el, '#another').onclick = () => {
    input('seed').value = String((Number(input('seed').value) + 1) >>> 0)
    update()
  }
  update()
}

export async function initResearch(el: HTMLElement) {
  const response = await fetch(el.dataset.url!)
  if (!response.ok) throw Error('Series unavailable')
  const { equity, rolling, stability }: Record<string, Row[]> = await response.json()
  const draw = graph(el)
  const select = get<HTMLSelectElement>(el, 'select')
  function update() {
    const mode = select.value
    if (mode === 'equity' || mode === 'zoom') {
      const keys =
        mode === 'equity'
          ? ['sel_hl', 'sel_fixed', 'SPY']
          : ['sel_hl', 'sel_fixed', 'exp_hl', 'exp_fixed']
      const names = [
        'Half-life sized',
        'Fixed size',
        mode === 'equity' ? 'SPY' : 'Exploratory HL',
        'Exploratory fixed',
      ]
      draw(
        equity.map((r) => r.date),
        keys.map((k, i) => ({
          name: names[i],
          values: equity.map((r) => +r[k]),
          dashed: i > 1 && mode === 'zoom',
        })),
        'equity',
      )
      get(el, '.caption').textContent =
        'Growth of $1 after costs, starting on the first out-of-sample close.'
    } else {
      const stats = stability.find((r) => r.pair === mode)!
      draw(
        rolling.map((r) => r.date),
        [
          { name: mode, values: rolling.map((r) => (isFinite(+r[mode]) ? +r[mode] : null)) },
          { name: 'Formation', values: rolling.map(() => +stats.formation_half_life), dashed: true },
        ],
        'rolling',
        {
          low: +stats.null_hl_p01,
          high: +stats.null_hl_p99,
          split: rolling.findIndex((r) => r.date === equity[0].date),
        },
      )
      get(el, '.caption').textContent =
        'Days on a log scale. The vertical dashed line marks the start of trading. The shaded band spans the 1st to 99th percentiles under constant parameters, from ' +
        fmt(+stats.null_hl_p01, 1) +
        ' to ' +
        fmt(+stats.null_hl_p99, 1) +
        ' days. Rust marks estimates outside the band or a loss of mean reversion (∞).'
    }
  }
  select.onchange = update
  update()
}
