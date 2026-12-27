// GitHub Pages serves the root of main in branch mode. Only copy the generated
// entry points and bundle. The chart and video sources already have their public paths.
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const dist = fileURLToPath(new URL('./dist/', import.meta.url))
const root = fileURLToPath(new URL('../', import.meta.url))
const files = [
  'index.html', 'validation/index.html', 'horizon/index.html', 'fieldwork/index.html', 'privacy/index.html', 'terms/index.html', 'mark.svg', 'licenses.txt', 'series.json',
  ...readdirSync(join(dist, '_astro')).map(file => join('_astro', file)),
]
for (const file of files) {
  const dest = join(root, file)
  mkdirSync(dirname(dest), { recursive: true })
  copyFileSync(join(dist, file), dest)
}
