import { equity, rolling, rows } from '../lib/data'
export function GET() {
  return new Response(
    JSON.stringify({ equity, rolling, stability: rows('rolling_half_life_stability') }),
  )
}
