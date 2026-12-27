import { readFileSync, statSync } from 'node:fs'
import { resolve } from 'node:path'

// Only these public files may be copied into the site. Research directories also
// contain local data when the full replication environment is present.
const root = resolve(process.cwd(), '..')
const read = (path: string) => readFileSync(resolve(root, path), 'utf8')
const decisionFile = 'research/release/decision.json'
export const decision = JSON.parse(read(decisionFile))
export const tag = 'v1.0.0'
if (tag !== 'v' + decision.version || decision.release !== 'research_only' ||
    decision.capital_authorized !== false || decision.prospective_evidence !== 'not_collected' ||
    decision.external_validation !== 'outstanding' || decision.historical_screen !== 'fail')
  throw new Error('Review the published decision before updating the release page')

const folder = 'downloads/' + tag + '/'
const research = 'research/fieldwork/reference/'
const formats: Record<string, string> = {
  zip: 'application/zip', html: 'text/html', csv: 'text/csv',
  json: 'application/json', txt: 'text/plain', sha256: 'text/plain', pdf: 'application/pdf',
}
function attachment(title: string, path: string, name = path.split('/').at(-1)!) {
  const ext = path.split('.').at(-1)!
  const bytes = statSync(resolve(root, path)).size
  const size = bytes < 1000 ? bytes + ' B' : Math.max(1, Math.round(bytes / 1000)) + ' KB'
  if (!formats[ext] || !bytes) throw new Error('Invalid release attachment ' + path)
  return { title, path, name, type: formats[ext], format: ext.toUpperCase(), size }
}

export const bundle = attachment('Research pack', folder + 'OU-Research-' + tag + '.zip')
export const paper = attachment('Technical paper', 'research/reports/Research-Release.pdf', 'OU-Research-' + tag + '.pdf')
export const explorer = attachment('Offline cost explorer', folder + 'OU-Costs-' + tag + '.html')
export const evidence = [
  attachment('Account results', research + 'regime_accounts.csv'),
  attachment('Quarterly results', research + 'blocks.csv'),
  attachment('All 28 confidence intervals', research + 'intervals.csv'),
  attachment('Cash comparisons', research + 'cash.csv'),
  attachment('Trading costs and delays', research + 'execution.csv'),
  attachment('2024 replay', research + 'replay.csv'),
  attachment('Release decision', decisionFile),
  attachment('Paper and explorer checksums', folder + 'SHA256SUMS.txt'),
  attachment('Research file inventory', 'research/release/FILES.sha256'),
]
// The paper already has its own route alongside the other five PDF reports.
export const attachments = [bundle, explorer, ...evidence]

type Interval = {group: string; block: number; endpoint: string; estimate: number; lower: number; upper: number}
export function auditIntervals(all: Interval[]) {
  if (all.length !== decision.comparisons || decision.positive_lower_bounds !== 0 ||
      !all.every(row => row.lower <= 0 && row.upper >= 0))
    throw new Error('The confidence intervals disagree with the published audit')
  const labels = { bridge: 'Rank 2,100', combined: 'Combined' }
  return Object.entries(labels).flatMap(([group, label]) =>
    ['annual', 'stress'].map(endpoint => {
      const matches = all.filter(r => r.group === group && r.endpoint === endpoint && r.block === 4)
      const r = matches[0]
      if (matches.length !== 1 || !(r.lower <= r.estimate && r.estimate <= r.upper) ||
          r.lower < -0.005 || r.upper > 0.01)
        throw new Error('Check the audit chart scale and the annual estimates')
      return { ...r, label, stress: endpoint === 'stress' }
    })
  )
}
