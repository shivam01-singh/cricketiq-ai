import { Logo } from './Logo'
import { useMatch } from '../state/MatchContext'

export const ROUTES = [
  ['home', 'Command'], ['match', 'Match Centre'], ['win', 'Win Prediction'], ['score', 'Score Prediction'],
  ['momentum', 'Momentum'], ['players', 'Players'], ['history', 'History'], ['model', 'Model'],
] as const

export function Nav({ route }: { route: string }) {
  const { health, offline } = useMatch()
  const ok = !offline && health?.modelsLoaded.win
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-ink-950/85 backdrop-blur">
      <div className="max-w-7xl mx-auto px-4 h-16 flex items-center gap-6">
        <a href="#/home"><Logo /></a>
        <nav className="flex-1 flex gap-1 overflow-x-auto" aria-label="Main">
          {ROUTES.map(([k, l]) => (
            <a key={k} href={`#/${k}`} className={`px-3 py-2 text-sm whitespace-nowrap border-b-2 ${route === k ? 'text-neon border-neon' : 'text-white/60 border-transparent hover:text-white'}`}>{l}</a>
          ))}
        </nav>
        <div className="hidden md:flex items-center gap-2 text-xs text-white/60">
          <span className={`h-2 w-2 rounded-full ${ok ? 'bg-neon animate-pulse' : 'bg-alert'}`} />{ok ? 'Model online' : offline ? 'Backend offline' : 'Checking'}
        </div>
      </div>
    </header>
  )
}
