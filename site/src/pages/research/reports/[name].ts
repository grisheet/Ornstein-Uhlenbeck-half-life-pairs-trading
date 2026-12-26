import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { root } from '../../../lib/data'
import { reports } from '../../../lib/studies'

// The branch build serves the same PDFs from the repository root.
export function getStaticPaths() {
  return reports.map(({file}) => ({params:{name:file}}))
}
export function GET({params}: {params: { name: string }}) {
  return new Response(new Uint8Array(readFileSync(resolve(root,'research/reports',params.name))), {
    headers: { 'Content-Type': 'application/pdf' },
  })
}
