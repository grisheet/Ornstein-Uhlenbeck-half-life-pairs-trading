import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { attachments } from '../lib/release'

// Root-hosted Pages serves these files directly. Include identical bytes in
// local builds and GitHub Actions deployments, using the same public paths.
export function getStaticPaths() {
  return attachments.map(file => ({ params: { attachment: file.path }, props: file }))
}

export function GET({ props }: { props: typeof attachments[number] }) {
  const bytes = readFileSync(resolve(process.cwd(), '..', props.path))
  return new Response(new Uint8Array(bytes), {
    headers: { 'Content-Type': props.type, 'Content-Disposition': 'attachment; filename="' + props.name + '"' },
  })
}
