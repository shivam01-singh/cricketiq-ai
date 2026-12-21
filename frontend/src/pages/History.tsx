import { useMemo, useState } from 'react'
import { api } from '../services/api'
import { ErrorBox, PageHead, Skeleton, Stat, Tag, useAsync } from '../components/ui'

export default function History() {
  const { data, loading, error, retry } = useAsync(api.history, [])
  const [team, setTeam] = useState('All'), [season, setSeason] = useState('All'), [res, setRes] = useState('All'), [fmt, setFmt] = useState('All')
  const rows = data ?? []
  const opts = (f: (r: (typeof rows)[number]) => string[]) => ['All', ...Array.from(new Set(rows.flatMap(f))).sort()]
  const shown = useMemo(() => rows.filter(r => (team === 'All' || r.team1 === team || r.team2 === team) && (season === 'All' || String(r.season) === season) && (fmt === 'All' || r.format === fmt)
    && (res === 'All' || (res === 'Predicted correctly' && r.correct === true) || (res === 'Predicted wrongly' && r.correct === false) || (res === 'Tie' && r.correct === null))), [rows, team, season, res, fmt])
  const scored = shown.filter(r => r.correct !== null)
  const acc = scored.length ? scored.filter(r => r.correct).length / scored.length : null
  const Sel = ({ l, v, set, o }: { l: string; v: string; set: (s: string) => void; o: string[] }) => <label><span className="label">{l}</span><select className="input mt-1" value={v} onChange={e => set(e.target.value)}>{o.map(x => <option key={x}>{x}</option>)}</select></label>
  return (
    <div>
      <PageHead title="Match History" sub="Held-out matches the models never saw in training. The prediction is the model's chase win probability at about the 10-over mark." />
      {loading ? <Skeleton h={300} /> : error ? <ErrorBox msg={error} retry={retry} /> : rows.length === 0 ? <p className="text-white/60">No history yet. Train the model first.</p> : (<>
        <div className="card p-5 grid sm:grid-cols-5 gap-4 items-end mb-6">
          <Sel l="Team" v={team} set={setTeam} o={opts(r => [r.team1, r.team2])} /><Sel l="Season" v={season} set={setSeason} o={opts(r => [String(r.season)])} />
          <Sel l="Format" v={fmt} set={setFmt} o={opts(r => [r.format])} /><Sel l="Prediction result" v={res} set={setRes} o={['All', 'Predicted correctly', 'Predicted wrongly', 'Tie']} />
          <Stat label="Accuracy in this view" value={acc == null ? '-' : `${(acc * 100).toFixed(1)}%`} hint={`${shown.length} matches`} tone="text-neon" /></div>
        <div className="card overflow-x-auto"><table className="w-full text-sm">
          <thead className="text-left text-xs text-white/50"><tr>{['Season', 'Match', 'First innings', 'Chase', 'Result', 'Model said', 'Outcome'].map(h => <th key={h} className="px-4 py-3 font-medium">{h}</th>)}</tr></thead>
          <tbody>{shown.slice(0, 120).map(r => (
            <tr key={r.match_id} className="border-t border-white/5"><td className="px-4 py-3 num text-white/60">{r.season}</td>
              <td className="px-4 py-3"><div className="font-medium">{r.team1} vs {r.team2}</div><div className="text-xs text-white/40">{r.venue} · {r.format}</div></td>
              <td className="px-4 py-3 num">{r.score1}</td><td className="px-4 py-3 num">{r.score2}</td><td className="px-4 py-3">{r.result}</td>
              <td className="px-4 py-3 text-white/70">{r.predicted_winner}<div className="text-xs num text-white/40">{(r.chase_win_prob_at_checkpoint * 100).toFixed(0)}% chase at {r.checkpoint_overs} ov</div></td>
              <td className="px-4 py-3"><Tag tone={r.correct ? 'neon' : r.correct === false ? 'alert' : 'muted'}>{r.correct ? 'Correct' : r.correct === false ? 'Wrong' : 'Tie'}</Tag></td></tr>))}</tbody></table>
          {shown.length === 0 && <p className="p-6 text-sm text-white/50">No matches for these filters.</p>}
          {shown.length > 120 && <p className="p-3 text-xs text-white/40 border-t border-white/5">Showing the first 120 of {shown.length}. Narrow the filters to see others.</p>}</div></>)}
    </div>
  )
}
