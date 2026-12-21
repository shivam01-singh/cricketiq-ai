import { Undo2, RotateCcw, RefreshCw, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { Scoreboard } from '../components/Scoreboard'
import { Count, ErrorBox, PageHead, Skeleton, Tag } from '../components/ui'
import { useMatch } from '../state/MatchContext'
import { KINDS, oversStr, recentRuns, status } from '../utils/cricket'

const toneOf = (k: string) => k === 'wicket' ? 'text-alert' : k === 'six' ? 'text-lime' : k === 'four' ? 'text-cyan' : 'text-white'

export default function MatchCentre() {
  const { match: m, pred, act, undo, reset, retry, canUndo, demos, loadDemo, loadPreset, meta, setManual } = useMatch()
  const live = status(m).state === 'live'
  const [open, setOpen] = useState(false)
  const [f, setF] = useState({ battingTeam: m.battingTeam, bowlingTeam: m.bowlingTeam, venue: m.venue, target: 185, runs: 120, wickets: 4, overs: '14.0' })
  const [formErr, setFormErr] = useState('')
  const submit = () => {
    const [o, b = '0'] = f.overs.split('.'); const legal = +o * 6 + +b
    if (f.battingTeam === f.bowlingTeam) return setFormErr('Pick two different teams.')
    if (isNaN(legal) || +b > 5 || legal > 119) return setFormErr('Overs must look like 14.2 and stay below 20.0.')
    if (f.runs >= f.target) return setFormErr('Score must be below the target for a live chase.')
    if (f.wickets < 0 || f.wickets > 9) return setFormErr('Wickets must be 0 to 9.')
    setFormErr(''); setManual({ ...f, legal }); setOpen(false)
  }
  const last6 = m.balls.filter(b => b.legal).slice(-6)
  const batters = [m.squad[m.striker], m.squad[m.nonStriker]].filter(Boolean)
  const bowler = m.bowlers[Math.floor(m.legal / 6) % m.bowlers.length]
  return (
    <div>
      <PageHead title="Match Centre" sub="Every click is a real delivery under cricket rules. The model re-predicts after each event."
        right={<div className="flex gap-2 flex-wrap">
          <button className="btn" onClick={() => setOpen(!open)}><SlidersHorizontal size={14} />Set score</button>
          <button className="btn" onClick={undo} disabled={!canUndo}><Undo2 size={14} />Undo</button>
          <button className="btn" onClick={reset}><RotateCcw size={14} />Reset</button></div>} />
      {open && (
        <div className="card p-5 mb-6 grid sm:grid-cols-4 gap-3 items-end">
          {([['battingTeam', 'Batting team'], ['bowlingTeam', 'Bowling team']] as const).map(([k, l]) => (
            <label key={k}><span className="label">{l}</span><select className="input mt-1" value={f[k]} onChange={e => setF({ ...f, [k]: e.target.value })}>{meta.teams.map(t => <option key={t}>{t}</option>)}</select></label>))}
          <label><span className="label">Venue</span><select className="input mt-1" value={f.venue} onChange={e => setF({ ...f, venue: e.target.value })}>{meta.venues.map(t => <option key={t}>{t}</option>)}</select></label>
          <label><span className="label">Target</span><input className="input mt-1" type="number" value={f.target} onChange={e => setF({ ...f, target: +e.target.value })} /></label>
          <label><span className="label">Runs</span><input className="input mt-1" type="number" value={f.runs} onChange={e => setF({ ...f, runs: +e.target.value })} /></label>
          <label><span className="label">Wickets</span><input className="input mt-1" type="number" value={f.wickets} onChange={e => setF({ ...f, wickets: +e.target.value })} /></label>
          <label><span className="label">Overs (e.g. 14.2)</span><input className="input mt-1" value={f.overs} onChange={e => setF({ ...f, overs: e.target.value })} /></label>
          <button className="btn btn-primary" onClick={submit}>Start from this score</button>
          {formErr && <div className="sm:col-span-4 text-sm text-alert">{formErr}</div>}
        </div>)}

      <Scoreboard />

      <div className="grid lg:grid-cols-[1.3fr_1fr] gap-6 mt-6">
        <div className="space-y-6">
          <div className="card p-5">
            <div className="label mb-3">Next delivery</div>
            <div className="grid grid-cols-3 sm:grid-cols-5 gap-2">
              {KINDS.map(k => (
                <button key={k.kind} disabled={!live} onClick={() => act(k.kind)} className={`btn-run disabled:opacity-30 disabled:pointer-events-none ${toneOf(k.kind)} ${k.kind === 'wicket' ? 'hover:border-alert' : ''}`}>{k.label}</button>))}
            </div>
            {!live && <p className="mt-3 text-sm text-white/60">The innings is over. Use Reset or load another match.</p>}
          </div>
          <div className="card p-5">
            <div className="label mb-3">Commentary</div>
            {m.balls.length === 0 ? <p className="text-sm text-white/50">No deliveries yet. Pick an event above.</p> :
              <ul className="space-y-2 max-h-72 overflow-y-auto pr-2">{[...m.balls].reverse().slice(0, 30).map((b, i) => (
                <li key={m.balls.length - i} className="flex gap-3 text-sm"><span className="num text-white/40 w-10 shrink-0">{b.over}</span><span className={toneOf(b.kind)}>{b.text}</span></li>))}</ul>}
          </div>
        </div>

        <div className="space-y-6">
          <div className="card-hi p-5">
            <div className="flex justify-between items-center mb-3"><span className="label">Chase win probability</span><Tag tone="neon">MODEL OUTPUT</Tag></div>
            {pred.terminal ? <div className="text-sm text-white/70">The match is decided, so no prediction is needed. {status(m).text}.</div>
              : pred.error ? <ErrorBox msg={pred.error} retry={retry} />
              : pred.win ? <><div className="display num text-7xl text-neon"><Count value={pred.win.teamA.winProbability * 100} suffix="%" /></div>
                  <div className="text-sm text-white/60 mt-1">{pred.win.teamA.name} · {pred.win.teamB.name} {(pred.win.teamB.winProbability * 100).toFixed(0)}%</div>
                  <div className="text-xs text-white/40 mt-3 flex items-center gap-2">{pred.loading && <RefreshCw size={12} className="animate-spin" />}Updated {pred.at && new Date(pred.at).toLocaleTimeString()}</div></>
              : <Skeleton h={90} />}
          </div>
          <div className="card p-5 text-sm">
            <div className="label mb-3">At the crease</div>
            {batters.map((n, i) => <div key={n} className="flex justify-between py-1"><span>{n}{i === 0 && <span className="text-neon"> *</span>}</span><span className="num">{m.bat[n]?.runs ?? 0} ({m.bat[n]?.balls ?? 0})</span></div>)}
            <div className="border-t border-white/10 mt-3 pt-3 flex justify-between"><span>{bowler}</span><span className="num">{m.bowl[bowler]?.wkts ?? 0}/{m.bowl[bowler]?.runs ?? 0} ({oversStr(m.bowl[bowler]?.balls ?? 0)})</span></div>
            <div className="border-t border-white/10 mt-3 pt-3"><div className="label mb-2">Last six balls</div>
              <div className="flex gap-2">{last6.length ? last6.map((b, i) => <span key={i} className={`num w-9 h-9 grid place-items-center border border-white/15 text-sm ${toneOf(b.kind)}`}>{b.kind === 'wicket' ? 'W' : b.kind === 'four' ? '4' : b.kind === 'six' ? '6' : b.kind === 'dot' ? '•' : b.kind}</span>) : <span className="text-white/40">none yet</span>}</div></div>
            <div className="border-t border-white/10 mt-3 pt-3 flex justify-between"><span className="text-white/60">Runs in last 12 balls</span><span className="num">{recentRuns(m)}</span></div>
          </div>
          <div className="card p-5"><div className="label mb-3">Load another match</div>
            <div className="flex flex-wrap gap-2"><button className="btn py-1.5" onClick={loadPreset}>165/5 scenario</button>
              {demos.map(d => <button key={d.id} className="btn py-1.5" onClick={() => loadDemo(d)}>{d.title}</button>)}</div></div>
        </div>
      </div>
    </div>
  )
}
