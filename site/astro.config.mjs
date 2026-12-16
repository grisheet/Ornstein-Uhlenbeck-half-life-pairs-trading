import { defineConfig } from 'astro/config'
const repo = process.env.GITHUB_REPOSITORY || 'grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading'
const [owner, name] = repo.split('/')
export default defineConfig({
  output: 'static',
  site: 'https://' + owner.toLowerCase() + '.github.io',
  base: '/' + name + '/',
  trailingSlash: 'always',
  vite: { define: { __REPO__: JSON.stringify('https://github.com/' + repo) } },
})
