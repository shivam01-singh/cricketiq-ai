import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useState } from 'react'
import { Nav } from './components/Nav'
import { DataBanner } from './components/ui'
import Home from './pages/Home'
import MatchCentre from './pages/MatchCentre'
import WinPrediction from './pages/WinPrediction'
import ScorePrediction from './pages/ScorePrediction'
import Momentum from './pages/Momentum'
import Players from './pages/Players'
import History from './pages/History'
import ModelPerformance from './pages/ModelPerformance'

const PAGES: Record<string, () => JSX.Element> = { home: Home, match: MatchCentre, win: WinPrediction, score: ScorePrediction, momentum: Momentum, players: Players, history: History, model: ModelPerformance }
const read = () => (location.hash.replace('#/', '') || 'home')

export default function App() {
  const [route, setRoute] = useState(read())
  useEffect(() => { const f = () => { setRoute(read()); window.scrollTo(0, 0) }; addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  const Page = PAGES[route] ?? Home
  return (
    <div className="min-h-screen bg-grid">
      <Nav route={route} />
      <main className="max-w-7xl mx-auto px-4 py-10">
        {route !== 'home' && <DataBanner />}
        <AnimatePresence mode="wait">
          <motion.div key={route} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }}><Page /></motion.div>
        </AnimatePresence>
      </main>
      <footer className="border-t border-white/10 py-8 text-center text-xs text-white/40">CRICKIT AI. A student machine-learning project. Predictions are probabilities, not guarantees.</footer>
    </div>
  )
}
