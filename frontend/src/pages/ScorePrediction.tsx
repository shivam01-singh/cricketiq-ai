import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend } from 'recharts'
import { useMatch } from '../state/MatchContext'
import { oversStr, rates, recentRuns } from '../utils/cricket'
import { C, grid, tip } from '../utils/chart'
import { ErrorBox, PageHead, Skeleton, Stat, Tag } from '../components/ui'
import { Scoreboard } from '../components/Scoreboard'

export default function ScorePrediction() {
  const { match: m, pred, retry } = useMatch()
  const r = rates(m); const left = r.ballsLeft / 6
  const rr = Math.max(r.crr, m.legal >= 12 ? recentRuns(m) / 2 : r.crr)
  // Statistical scenarios (simple arithmetic, multipliers are illustrative)
  const crrProj = m.runs + r.crr * left
  const cons = m.runs + r.crr * 0.85 * left
  const aggr = m.runs + rr * 1.15 * left
  const ml = pred.score?.predictedFinalScore
  const cur = m.legal / 6
  const data: Record<string, number>[] = []
  for (let o = 0; o <= Math.floor(cur); o++) data.push({ over: o, actual: m.hist[o * 6] })
  if (m.legal % 6 !== 0 || m.legal === 0) data.push({ over: +cur.toFixed(2), actual: m.runs })
  const last = data[data.length - 1]
  Object.assign(last, { ml: m.runs, crr: m.runs, cons: m.runs, aggr: m.runs })
  data.push({ over: 20, ...(ml != null ? { ml } : {}), crr: crrProj, cons, aggr })
  const sc: [string, number, string, string][] = [['Current run rate', crrProj, C.cyan, 'runs + run rate × overs left'], ['Conservative', cons, C.violet, 'run rate cut by 15%'], ['Aggressive', aggr, C.lime, 'best of overall and recent rate, +15%']]
  return (
    <div>
      <PageHead title="AI Score Prediction" sub="A Random Forest regressor estimates the final innings score. The three scenarios beside it are plain arithmetic for comparison." />
      <Scoreboard />
      <div className="grid md:grid-cols-4 gap-4 mt-6">
        <div className="card-hi p-5 md:col-span-1"><div className="flex justify-between"><span className="label">Predicted final score</span><Tag>MODEL</Tag></div>
          {pred.error ? <div className="text-sm text-alert mt-3">Unavailable</div> : ml != null ? <><div className="display num text-6xl text-neon mt-2">{Math.round(ml)}</div>
            <div className="text-xs text-white/50 mt-1">tree spread {Math.round(pred.score!.treeSpread.p10)} to {Math.round(pred.score!.treeSpread.p90)}</div></> : <Skeleton h={70} />}</div>
        {sc.map(([l, v, c, h]) => <div key={l} className="card p-5"><div className="flex justify-between"><span className="label">{l}</span><Tag tone="muted">STATISTICAL</Tag></div><div className="display num text-5xl mt-2" style={{ color: c }}>{Math.round(v)}</div><div className="text-xs text-white/40 mt-1">{h}</div></div>)}
      </div>
      {pred.error && <div className="mt-4"><ErrorBox msg={pred.error} retry={retry} /></div>}
      <div className="grid lg:grid-cols-[1.6fr_1fr] gap-6 mt-6">
        <div className="card p-6"><div className="label mb-3">Score progression and projections</div>
          <div className="h-80"><ResponsiveContainer><LineChart data={data}><CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="over" type="number" domain={[0, 20]} ticks={[0, 5, 10, 15, 20]} /><YAxis domain={['auto', 'auto']} /><Tooltip {...tip} formatter={(v: number) => Math.round(v)} /><Legend />
            <Line dataKey="actual" name="Actual" stroke="#fff" strokeWidth={2.5} dot={false} connectNulls />
            <Line dataKey="ml" name="ML estimate" stroke={C.neon} strokeWidth={2.5} strokeDasharray="6 4" dot={{ r: 4 }} connectNulls />
            <Line dataKey="crr" name="Run-rate" stroke={C.cyan} strokeDasharray="2 4" dot={false} connectNulls />
            <Line dataKey="cons" name="Conservative" stroke={C.violet} strokeDasharray="2 4" dot={false} connectNulls />
            <Line dataKey="aggr" name="Aggressive" stroke={C.lime} strokeDasharray="2 4" dot={false} connectNulls /></LineChart></ResponsiveContainer></div></div>
        <div className="card p-6 space-y-5"><Stat label="Current score" value={`${m.runs}/${m.wickets}`} hint={`${oversStr(m.legal)} overs`} /><Stat label="Overs remaining" value={oversStr(r.ballsLeft)} />
          <Stat label="Projected vs target" value={ml != null ? `${Math.round(ml) - m.target >= 0 ? '+' : ''}${Math.round(ml) - m.target}` : '...'} hint={`ML estimate minus target of ${m.target}`} />
          <p className="text-xs text-white/45 border-t border-white/10 pt-4">The score model learned from first innings only. In a chase it shows what a full 20 overs from this state would look like, which is indicative rather than exact.</p></div>
      </div>
    </div>
  )
}
