import { useMatch } from '../state/MatchContext'
import { oversStr, rates, status } from '../utils/cricket'
import { Flip, Tag } from './ui'

export function Scoreboard() {
  const { match: m } = useMatch()
  const st = status(m); const r = rates(m)
  const tone = st.state === 'live' ? 'text-neon' : st.state === 'defended' ? 'text-alert' : 'text-lime'
  return (
    <div className="card-hi p-6 md:p-8">
      <div className="flex flex-wrap justify-between gap-2 mb-6">
        <div className="flex items-center gap-2"><Tag tone={st.state === 'live' ? 'neon' : 'muted'}>{st.state === 'live' ? 'SIMULATED LIVE' : 'FINISHED'}</Tag><span className="text-sm text-white/50">{m.venue} · T20 · 2nd innings</span></div>
        <div className="text-sm text-white/50">{m.title}</div>
      </div>
      <div className="grid md:grid-cols-[1fr_auto_1fr] gap-6 items-center">
        <div>
          <div className="label">Batting</div>
          <div className="display text-3xl md:text-4xl">{m.battingTeam}</div>
          <div className="display num text-7xl md:text-8xl mt-2 text-white"><Flip value={m.runs} /><span className="text-white/30">/</span><Flip value={m.wickets} className="text-neon" /></div>
          <div className="num text-lg text-white/70 mt-1">{oversStr(m.legal)} <span className="text-white/40">/ 20 overs</span></div>
        </div>
        <div className="text-center border-y md:border-y-0 md:border-x border-white/10 py-4 md:py-0 md:px-8">
          <div className="label">Target</div><div className="display num text-5xl text-cyan">{m.target}</div>
          <div className="label mt-3">Bowling</div><div className="font-semibold">{m.bowlingTeam}</div>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div><div className="label">Need</div><div className="num text-3xl font-semibold">{Math.max(0, r.runsLeft)}</div></div>
          <div><div className="label">Balls left</div><div className="num text-3xl font-semibold">{r.ballsLeft}</div></div>
          <div><div className="label">Run rate</div><div className="num text-xl">{r.crr.toFixed(2)}</div></div>
          <div><div className="label">Required</div><div className={`num text-xl ${r.rrr > r.crr + 2 ? 'text-alert' : ''}`}>{r.rrr.toFixed(2)}</div></div>
        </div>
      </div>
      <div className={`mt-6 pt-4 border-t border-white/10 font-display text-2xl uppercase ${tone}`}>{st.text}</div>
    </div>
  )
}
