import { Bar, BarChart, CartesianGrid, ComposedChart, Area, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useMatch } from '../state/MatchContext'
import { oversStr } from '../utils/cricket'
import { C, grid, tip } from '../utils/chart'
import { PageHead, Tag } from '../components/ui'

const COL: Record<string, string> = { wicket: C.alert, six: C.lime, four: C.cyan }

export default function Momentum() {
  const { match: m, timeline, pred } = useMatch()
  const pts = timeline.map((p, i) => ({ ...p, i, over: oversStr(p.legal), pct: p.win == null ? null : +(p.win * 100).toFixed(1) }))
  const known = pts.filter(p => p.pct != null)
  const swings = known.slice(1).map((p, k) => ({ ...p, d: p.pct! - (known[k].pct as number) })).filter(p => Math.abs(p.d) >= 5).sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 6)
  const swingIds = new Set(swings.map(s => s.id))
  const overs: { over: number; runs: number; delta: number | null }[] = []
  for (let o = 0; o * 6 < m.legal; o++) {
    const end = Math.min((o + 1) * 6, m.legal)
    const a = [...known].reverse().find(p => p.legal <= o * 6), b = [...known].reverse().find(p => p.legal <= end)
    overs.push({ over: o + 1, runs: m.hist[end] - m.hist[o * 6], delta: a && b ? +(b.pct! - a.pct!).toFixed(1) : null })
  }
  const key = overs.filter(o => o.delta != null).sort((a, b) => Math.abs(b.delta!) - Math.abs(a.delta!))[0]
  return (
    <div>
      <PageHead title="Match Momentum" sub={`Chase win probability for ${m.battingTeam}, predicted by the model for every successive match state.`}
        right={<div className="flex gap-3 text-xs text-white/60"><span><i className="inline-block w-2 h-2 rounded-full mr-1" style={{ background: C.alert }} />Wicket</span><span><i className="inline-block w-2 h-2 rounded-full mr-1" style={{ background: C.lime }} />Six</span><span><i className="inline-block w-2 h-2 rounded-full mr-1" style={{ background: C.cyan }} />Four</span></div>} />
      <div className="card-hi p-6">
        <div className="flex justify-between mb-3"><span className="label">Win probability by delivery</span><Tag>MODEL OUTPUT</Tag></div>
        {known.length < 2 ? <p className="text-sm text-white/50 py-10 text-center">{pred.error ? 'Predictions are unavailable, so there is no graph to draw.' : 'Play a few deliveries in Match Centre, or load a replay, to draw momentum.'}</p> :
          <div className="h-96"><ResponsiveContainer><ComposedChart data={pts}><defs><linearGradient id="mg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={C.neon} stopOpacity=".35" /><stop offset="100%" stopColor={C.neon} stopOpacity="0" /></linearGradient></defs>
            <CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="i" tickFormatter={(i: number) => pts[i]?.over ?? ''} minTickGap={24} /><YAxis domain={[0, 100]} unit="%" /><ReferenceLine y={50} stroke="rgba(255,255,255,.25)" strokeDasharray="4 4" />
            <Tooltip {...tip} labelFormatter={(i: number) => `Over ${pts[i]?.over} · ${pts[i]?.runs}/${pts[i]?.wickets}${pts[i]?.kind !== 'start' ? ' · ' + pts[i]?.kind : ''}`} />
            <Area dataKey="pct" name={`${m.battingTeam} win %`} stroke={C.neon} strokeWidth={2.5} fill="url(#mg)" connectNulls />
            {pts.filter(p => p.pct != null && (COL[p.kind] || swingIds.has(p.id))).map(p => <ReferenceDot key={p.id} x={p.i} y={p.pct!} r={COL[p.kind] ? 5 : 4} fill={COL[p.kind] ?? '#fff'} stroke={swingIds.has(p.id) ? '#fff' : 'none'} strokeWidth={2} />)}
          </ComposedChart></ResponsiveContainer></div>}
        <p className="text-xs text-white/40 mt-2">White rings mark deliveries that moved the probability by 5 points or more.</p>
      </div>
      <div className="grid lg:grid-cols-2 gap-6 mt-6">
        <div className="card p-6"><div className="label mb-3">Turning points</div>
          {swings.length === 0 ? <p className="text-sm text-white/50">No swing of 5 points or more yet.</p> : swings.map(s => (
            <div key={s.id} className="flex justify-between py-2.5 border-t border-white/10 text-sm"><span><span className="num text-white/50 mr-3">{s.over}</span>{s.kind === 'wicket' ? 'Wicket' : s.kind === 'six' ? 'Six' : s.kind === 'four' ? 'Four' : s.kind} <span className="text-white/40">({s.runs}/{s.wickets})</span></span>
              <span className={`num ${s.d > 0 ? 'text-neon' : 'text-alert'}`}>{s.d > 0 ? '+' : ''}{s.d.toFixed(1)} pts</span></div>))}
          {key && <p className="mt-4 text-sm text-white/70">Biggest over: <b>over {key.over}</b>, {key.delta! > 0 ? '+' : ''}{key.delta} points for the chasing side ({key.runs} runs).</p>}</div>
        <div className="card p-6"><div className="label mb-3">Runs per over</div>
          {overs.length === 0 ? <p className="text-sm text-white/50">No completed overs yet.</p> : <div className="h-64"><ResponsiveContainer><BarChart data={overs}><CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="over" /><YAxis /><Tooltip {...tip} /><Bar dataKey="runs" fill={C.cyan} radius={[2, 2, 0, 0]} /></BarChart></ResponsiveContainer></div>}</div>
      </div>
    </div>
  )
}
