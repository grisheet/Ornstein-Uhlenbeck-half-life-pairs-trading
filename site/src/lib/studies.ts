import { source } from './data'

export const reports = [
  { file: 'Payoff-Study.pdf', title: 'When should a trade close?', pages: 6,
    text: 'Five- and ten-day reviews, earlier exits and whole-share orders.', path: 'midcap/payoff/OVERVIEW.md' },
  { file: 'Pairs-Validation.pdf', title: 'Recovery versus loss limits', pages: 7,
    text: 'Whether prices recover before a stop, and the cost of slower trades.', path: 'midcap/selection/validation/OVERVIEW.md' },
  { file: 'Midcap-Selection.pdf', title: 'Choosing which trades to take', pages: 7,
    text: 'A profit filter and a separate test on earlier markets.', path: 'midcap/selection/OVERVIEW.md' },
  { file: 'Midcap-Validation.pdf', title: 'Timing a mid-cap recovery', pages: 8,
    text: 'How often a spread closed halfway within five, ten or twenty days.', path: 'midcap/README.md' },
  { file: 'OU-Research-Validation.pdf', title: 'Testing the original model', pages: 8,
    text: 'The original pairs over 38 years, plus checks on larger groups of stocks.', path: 'historical/README.md' },
] as const

export const templatePath = 'research/midcap/payoff/visual/'
export const publicData = source(templatePath + 'balances.json').trim()
type Portfolio = {
  trades: number
  signals: number
  months: string[]
  values: Record<'standard' | 'joint' | 'late', { balances: number[] }>
}
const accounts: Record<string, Portfolio> = JSON.parse(publicData)
export const comparisons = [
  {
    id: 'main',
    title: 'Mid-cap reviews',
    label: 'Main test',
    description: 'The model checked open trades after five and ten sessions. It expected waiting to pay off, but the trades it kept at day five lost an extra 0.70% on average.',
    finding: 'Even with all fees waived, this account lost money.',
    ticks: [10100, 10000, 9900, 9800, 9700, 9600, 9500],
  },
  {
    id: 'combined',
    title: 'Four-session exit',
    label: 'Exploratory test',
    description: 'After seeing the first results, we tried a four-session hold on two additional groups of stocks. Without 2008, the gain fell to 0.07% over the remaining 19 years.',
    finding: 'Slower fills alone turned the gain into a loss.',
    ticks: [10200, 10100, 10000, 9900, 9800, 9700, 9600],
  },
].map((test) => {
  const { signals, trades, values, months } = accounts[test.id]
  const top = test.ticks[0], span = top - test.ticks.at(-1)!
  const lines = (['standard', 'joint'] as const).map((key) => {
    const { balances } = values[key]
    if (balances.length !== months.length + 1 || months[0] !== '2005-01' || months.at(-1) !== '2024-12')
      throw new Error('Unexpected validation period')
    const points = balances.map((v, i) => {
      const y = (top - v * 10000) / span
      if (!Number.isFinite(y) || y < 0 || y > 1) throw new Error('Validation chart is out of range')
      return [(i * 1000 / months.length).toFixed(3), (y * 300).toFixed(3)].join(',')
    })
    const end = balances.at(-1)!
    return { key, points: points.join(' '), end, y: (top - end * 10000) / span * 100 }
  })
  return { ...test, trades, signals, lines }
})

// This is the same aggregate payload checked by the offline briefing tests.
export const forecastResults = source('research/horizon/reference/briefing.json').trim()
type Book = { start: number; policy: string; segment: string; group: string; case: string; trades: number; total: number; without_best: number; best_year: number }
const books: Book[] = JSON.parse(forecastResults).books
export const fourDay = ['bridge', 'combined'].map((id) => {
  const rows = books.filter(b => b.group === id && b.policy === 'four' && b.start === 2005 && b.segment === 'standard')
  const normal = rows.find(b => b.case === 'normal')
  const stress = rows.find(b => b.case === 'joint')
  if (rows.length !== 2 || !normal || !stress) throw new Error('Incomplete four-day forecast comparison')
  return {
    title: id === 'bridge' ? 'Across rank 2,100' : 'Combined groups',
    normal, stress,
  }
})

export const fieldResults = source('research/fieldwork/reference/brief.json').trim()
type FieldBook = Pick<Book, 'policy' | 'case' | 'group' | 'trades' | 'total'>
const field: FieldBook[] = JSON.parse(fieldResults).books
export const fieldBooks = ['bridge', 'combined'].map((id) => {
  const group = field.filter(b => b.group === id && b.policy === 'candidate')
  const normal = group.find(b => b.case === 'normal')
  const stress = group.find(b => b.case === 'joint')
  if (group.length !== 5 || !normal || !stress) throw new Error('Missing market conditions comparison')
  return { title: id === 'bridge' ? 'Across rank 2,100' : 'Combined groups', normal, stress }
})
