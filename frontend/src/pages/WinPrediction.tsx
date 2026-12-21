import { Area, AreaChart, CartesianGrid, ResponsiveContainer, ReferenceLine, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import { useMatch } from '../state/MatchContext'
import { oversStr, status } from '../utils/cricket'
import { C, grid, tip } from '../utils/chart'
import { ErrorBox, PageHead, ProbBar, Skeleton, Stat, Tag, useAsync } from '../components/ui'
import { Scoreboard } from '../components/Scoreboard'

export default function WinPrediction() {
  const { match: m, pred, retry, timeline } = useMatch()
  const met = useAsync(api.metrics, [])
  const info = useAsync(api.info, [])
  const w = pred.win; const d = w?.derived
  const series = timeline.filter(p => p.win != null).map((p, i) => ({ i, over: oversStr(p.legal), win: +(p.win! * 100).toFixed(1) }))
  const rows: [string, string, string][] = d ? [
    ['Required run rate', d.rrr.toFixed(2), d.rrr > d.crr ? 'above current rate' : 'below current rate'],
    ['Current run rate', d.crr.toFixed(2), 'runs per over so far'],
    ['Wickets remaining', String(d.wicketsLeft), 'of 10'],
    ['Balls remaining', String(d.ballsLeft), `${oversStr(d.ballsLeft)} overs`],
    ['Runs to win', String(d.runsLeft), `target ${m.target}, score ${m.runs}`],
    ['Last 12 balls', d.recentRate.toFixed(2), d.recentRunsEstimated ? 'runs per over (estimated)' : 'runs per over'],
  ] : []
  return (
    <div>
      <PageHead title="AI Win Prediction" sub="A Random Forest classifier estimates the chasing team's chance of winning from the current match state." />
      <Scoreboard />
      <div className="grid lg:grid-cols-[1.4fr_1fr] gap-6 mt-6">
        <div className="space-y-6">
          <div className="card-hi p-6">
            <div className="flex justify-between mb-5"><span className="label">Win probability</span><Tag>MODEL OUTPUT</Tag></div>
            {pred.terminal ? <p>The match is decided: <b>{status(m).text}</b>. The model only predicts live chase states.</p>
              : pred.error ? <ErrorBox msg={pred.error} retry={retry} />
              : w ? <><ProbBar aName={w.teamA.name} bName={w.teamB.name} a={w.teamA.winProbability} />
                  <div className="mt-5 flex flex-wrap gap-8">
                    <Stat label="Predicted winner" value={w.predictedWinner} tone="text-neon" />
                    <Stat label="Confidence" value={`${(w.confidence * 100).toFixed(0)}%`} hint="probability of the favoured side" />
                    <Stat label="Last prediction" value={new Date(w.timestamp).toLocaleTimeString()} /></div></>
              : <Skeleton h={160} />}
          </div>
          <div className="card p-6">
            <div className="label mb-3">Probability over the innings</div>
            {series.length < 2 ? <p className="text-sm text-white/50">Add a few deliveries in Match Centre to build the graph.</p> :
              <div className="h-56"><ResponsiveContainer><AreaChart data={series}><defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={C.neon} stopOpacity=".4" /><stop offset="100%" stopColor={C.neon} stopOpacity="0" /></linearGradient></defs>
                <CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="over" /><YAxis domain={[0, 100]} unit="%" /><ReferenceLine y={50} stroke="rgba(255,255,255,.25)" strokeDasharray="4 4" /><Tooltip {...tip} />
                <Area dataKey="win" name={`${m.battingTeam} win %`} stroke={C.neon} fill="url(#g)" strokeWidth={2} /></AreaChart></ResponsiveContainer></div>}
          </div>
        </div>
        <div className="space-y-6">
          <div className="card p-6">
            <div className="flex justify-between mb-4"><span className="font-display text-2xl uppercase">What is shaping the match?</span><Tag tone="muted">DESCRIPTIVE</Tag></div>
            <p className="text-xs text-white/45 mb-4">These figures are simple arithmetic on the match state. They are the inputs the model sees, not model outputs.</p>
            {rows.map(([l, v, h]) => <div key={l} className="flex justify-between py-2.5 border-t border-white/10 text-sm"><div><div>{l}</div><div className="text-xs text-white/40">{h}</div></div><div className="num text-lg">{v}</div></div>)}
            {!d && <Skeleton h={160} />}
          </div>
          <div className="card p-6">
            <div className="flex justify-between mb-3"><span className="label">What the trained forest relies on</span><Tag>MODEL</Tag></div>
            {met.data ? met.data.classification.feature_importance.slice(0, 6).map(f => (
              <div key={f.feature} className="mb-2"><div className="flex justify-between text-xs"><span className="num">{f.feature}</span><span className="num text-neon">{(f.importance * 100).toFixed(1)}%</span></div>
                <div className="h-1 bg-ink-900"><div className="h-full bg-neon" style={{ width: `${f.importance * 220}%` }} /></div></div>)) : <Skeleton h={100} />}
          </div>
        </div>
      </div>
      <div className="card p-6 mt-6">
        <div className="font-display text-2xl uppercase mb-4">Model information</div>
        {info.error ? <p className="text-sm text-alert">Model not trained yet.</p> : !info.data || !met.data ? <Skeleton h={120} /> : (
          <div className="grid md:grid-cols-4 gap-6">
            <Stat label="Model" value={<span className="text-base">{info.data.win_model}</span>} />
            <Stat label="Dataset" value={info.data.synthetic ? 'Synthetic demo' : 'Historical'} hint={`${met.data.dataset.matches.toLocaleString()} matches`} tone={info.data.synthetic ? 'text-cyan' : ''} />
            <Stat label="Held-out accuracy" value={`${(met.data.classification.accuracy * 100).toFixed(1)}%`} hint={`ROC-AUC ${met.data.classification.roc_auc.toFixed(3)} · Brier ${met.data.classification.brier.toFixed(3)}`} />
            <Stat label="Trained" value={<span className="text-base">{new Date(info.data.trained_at).toLocaleString()}</span>} hint={info.data.split} />
            <div className="md:col-span-4"><div className="label mb-2">Limitations</div><ul className="text-sm text-white/60 list-disc pl-5 space-y-1">{info.data.limitations.map(l => <li key={l}>{l}</li>)}</ul></div>
          </div>)}
      </div>
    </div>
  )
}
