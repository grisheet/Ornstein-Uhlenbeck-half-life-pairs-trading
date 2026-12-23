import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { root } from '../../lib/data'

// Branch-based Pages already serves /media. Include the same files in Astro builds.
const files = {
  'overview.mp4': 'video/mp4',
  'overview-720p.mp4': 'video/mp4',
  'overview.webp': 'image/webp',
  'overview.en.vtt': 'text/vtt; charset=utf-8',
  'transcript.txt': 'text/plain; charset=utf-8',
}
export function getStaticPaths() {
  return Object.entries(files).map(([name, type]) => ({ params: { name }, props: { type } }))
}
export function GET({ params, props }: { params: { name: string }; props: { type: string } }) {
  return new Response(new Uint8Array(readFileSync(resolve(root, 'media', params.name))), {
    headers: { 'Content-Type': props.type },
  })
}
