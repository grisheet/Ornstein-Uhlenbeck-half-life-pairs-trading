import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { charts, root } from '../../lib/data'
export function getStaticPaths() {
  return charts.map((name) => ({ params: { name } }))
}
export function GET({ params }: { params: { name: string } }) {
  return new Response(new Uint8Array(readFileSync(resolve(root, 'charts', params.name))), {
    headers: { 'Content-Type': 'image/png' },
  })
}
