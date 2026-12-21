import { motion } from 'framer-motion'
import { ArrowRight, Activity, BarChart3, Gauge, History as Hist, Layers, Users } from 'lucide-react'
import { useMemo } from 'react'
import { api } from '../services/api'
import { useMatch } from '../state/MatchContext'
import { oversStr, status } from '../utils/cricket'
import { Count, Skeleton, Tag, useAsync } from '../components/ui'
import { LogoMark } from '../components/Logo'

// Ball flight: a bezier path plus a ball that travels along it
function Flight() {
  const pts = useMemo(() => Array.from({ length: 24 }, (_, i) => { const t = i / 23, u = 1 - t
    return [u ** 3 * 40 + 3 * u * u * t * 190 + 3 * u * t * t * 330 + t ** 3 * 540, u ** 3 * 430 + 3 * u * u * t * 400 + 3 * u * t * t * 40 + t ** 3 * 70] }), [])
  return (
    <svg viewBox="0 0 600 500" className="w-full h-full" aria-hidden>
      {[230, 175, 120].map(r => <ellipse key={r} cx="300" cy="300" rx={r * 1.25} ry={r} fill="none" stroke="#fff" strokeOpacity=".07" />)}
      <rect x="282" y="190" width="36" height="220" fill="none" stroke="#fff" strokeOpacity=".12" />
      <line x1="270" y1="205" x2="330" y2="205" stroke="#fff" strokeOpacity=".18" /><line x1="270" y1="395" x2="330" y2="395" stroke="#fff" strokeOpacity=".18" />
      <motion.path d="M40 430 C190 400 330 40 540 70" fill="none" stroke="#3dff8a" strokeWidth="2.5" strokeDasharray="6 8"
        initial={{ pathLength: 0 } as never} animate={{ pathLength: 1 } as never} transition={{ duration: 2.2, ease: 'easeOut' }} />
      <motion.circle r="12" fill="#e8372f" stroke="#fff" strokeOpacity=".7" strokeWidth="1.5" initial={{ cx: pts[0][0], cy: pts[0][1] }}
        animate={{ cx: pts.map(p => p[0]), cy: pts.map(p => p[1]) }} transition={{ duration: 4, repeat: Infinity, repeatDelay: 1.2, ease: 'easeInOut' }} />
      <circle cx="540" cy="70" r="6" fill="#c5ff3d" />
      <text x="470" y="52" fill="#c5ff3d" fontSize="12" fontFamily="JetBrains Mono">projected</text>
    </svg>
  )
}

export default function Home() {
  const { match, pred, demos, loadDemo, loadPreset } = useMatch()
  const hist = useAsync(api.history, [])
  const met = useAsync(api.metrics, [])
  const st = status(match)
  const go = (h: string) => { location.hash = `#/${h}` }
  const feats = met.data?.classification.feature_importance.slice(0, 3)
  const caps = [
    [Activity, 'Match simulator', 'Ball-by-ball events with legal-ball, wicket and chase rules', 'match'],
    [Gauge, 'Win probability', 'Random Forest chase model, re-run after every event', 'win'],
    [BarChart3, 'Score projection', 'Final-score regressor next to simple scenarios', 'score'],
    [Layers, 'Momentum', 'Win probability over time with event markers', 'momentum'],
    [Users, 'Player stats', 'Historical batting and bowling numbers, compare two players', 'players'],
    [Hist, 'Model report', 'Metrics from real evaluation code, never typed in', 'model'],
  ] as const
  return (
    <div className="-mt-10">
      <section className="relative -mx-4 px-4 pt-16 pb-24 bg-field overflow-hidden">
        <div className="grid lg:grid-cols-[1.1fr_.9fr] gap-8 items-center">
          <div>
            <div className="flex items-center gap-3 mb-8"><LogoMark size={44} /><div><div className="font-display text-xl font-semibold tracking-wide">CRICKIT AI</div><div className="text-xs text-white/50">Cricket intelligence and match prediction system</div></div></div>
            <h1 className="display text-6xl md:text-8xl">The game is more than a score.</h1>
            <p className="mt-6 text-lg text-white/65 max-w-xl">Predict outcomes. Decode momentum. Understand cricket through machine intelligence.</p>
            <div className="mt-8 flex flex-wrap gap-3">
              <button className="btn btn-primary" onClick={() => go('match')}>Enter Match Centre <ArrowRight size={16} /></button>
              <button className="btn" onClick={() => go('model')}>Explore AI analytics</button>
            </div>
            <p className="mt-8 font-display text-xl uppercase tracking-wide text-neon">Read the game. Predict the moment.</p>
          </div>
          <div className="h-[380px] lg:h-[460px]"><Flight /></div>
        </div>
      </section>

      <section className="grid lg:grid-cols-[1.4fr_1fr] gap-6 mt-2">
        <div className="card-hi p-6">
          <div className="flex justify-between mb-4"><Tag>FEATURED CHASE</Tag><span className="text-xs text-white/40">{match.venue}</span></div>
          <div className="grid sm:grid-cols-2 gap-6 items-end">
            <div><div className="label">{match.battingTeam}</div><div className="display num text-7xl">{match.runs}/{match.wickets}</div><div className="num text-white/60">{oversStr(match.legal)} overs · target {match.target}</div>
              <div className="mt-2 text-white/70 text-sm">{st.text}</div></div>
            <div>
              <div className="label">Model chase win probability</div>
              {pred.win ? <div className="display num text-7xl text-neon"><Count value={pred.win.teamA.winProbability * 100} suffix="%" /></div>
                : pred.error ? <div className="text-sm text-alert mt-2">Prediction unavailable</div> : <Skeleton h={70} />}
              <button className="btn mt-3" onClick={() => go('win')}>See why <ArrowRight size={14} /></button>
            </div>
          </div>
        </div>
        <div className="card p-6">
          <div className="label mb-3">What the win model leans on most</div>
          {feats ? feats.map(f => (
            <div key={f.feature} className="mb-3"><div className="flex justify-between text-sm"><span className="num">{f.feature}</span><span className="num text-neon">{(f.importance * 100).toFixed(1)}%</span></div>
              <div className="h-1.5 bg-ink-900 mt-1"><div className="h-full bg-neon" style={{ width: `${f.importance * 100 * 2.2}%` }} /></div></div>
          )) : met.error ? <p className="text-sm text-white/50">Train the model to see feature importance.</p> : <Skeleton h={90} />}
          <p className="text-xs text-white/40 mt-2">Impurity-based importance from the trained forest.</p>
        </div>
      </section>

      <section className="mt-14">
        <h2 className="display text-3xl mb-1">Replay a close chase</h2>
        <p className="text-white/55 mb-5 text-sm">Held-out matches the models never trained on. Loads the first 16 overs, then you take over.</p>
        {demos.length === 0 ? <p className="text-sm text-white/50">No replays available. Start the backend to load them.</p> :
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">{demos.map(d => (
            <button key={d.id} className="card p-4 text-left hover:border-neon/50 transition-colors" onClick={async () => { await loadDemo(d); go('match') }}>
              <div className="label">Season {d.season}</div><div className="font-display text-xl font-semibold mt-1">{d.title}</div>
              <div className="num text-sm text-white/60 mt-2">Target {d.target}</div><div className="text-xs text-white/40 mt-1">{d.venue}</div></button>))}
          </div>}
        <button className="btn mt-4" onClick={() => { loadPreset(); go('match') }}>Load the 165/5 chase scenario</button>
      </section>

      <section className="mt-14 grid lg:grid-cols-2 gap-8">
        <div>
          <h2 className="display text-3xl mb-4">Recent held-out results</h2>
          {hist.loading ? <Skeleton h={200} /> : hist.error ? <p className="text-sm text-white/50">History unavailable.</p> :
            <div className="card divide-y divide-white/10">{hist.data!.slice(0, 5).map(h => (
              <div key={h.match_id} className="p-3 flex justify-between gap-3 text-sm"><div><div className="font-medium">{h.team1} vs {h.team2}</div><div className="text-xs text-white/50">{h.result}</div></div>
                <Tag tone={h.correct ? 'neon' : h.correct === false ? 'alert' : 'muted'}>{h.correct ? 'predicted' : h.correct === false ? 'missed' : 'tie'}</Tag></div>))}</div>}
        </div>
        <div>
          <h2 className="display text-3xl mb-4">What is inside</h2>
          <div className="grid sm:grid-cols-2 gap-3">{caps.map(([I, t, d, r]) => (
            <button key={t} onClick={() => go(r)} className="card p-4 text-left hover:border-neon/50 transition-colors"><I size={18} className="text-neon" /><div className="font-semibold mt-2">{t}</div><div className="text-xs text-white/50 mt-1">{d}</div></button>))}</div>
        </div>
      </section>
    </div>
  )
}
