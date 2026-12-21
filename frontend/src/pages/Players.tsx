import { PolarAngleAxis, PolarGrid, Radar, RadarChart, ResponsiveContainer, Legend } from 'recharts'
import { useMemo, useState } from 'react'
import { useMatch } from '../state/MatchContext'
import type { Player } from '../types'
import { C } from '../utils/chart'
import { PageHead, Skeleton, Tag } from '../components/ui'

const f1 = (n: number | null) => (n == null ? '-' : n.toFixed(1))

export default function Players() {
  const { players, offline } = useMatch()
  const [team, setTeam] = useState('All'); const [q, setQ] = useState('')
  const [a, setA] = useState<string>(''); const [b, setB] = useState<string>('')
  const teams = useMemo(() => ['All', ...Array.from(new Set(players.map(p => p.team))).sort()], [players])
  const list = players.filter(p => (team === 'All' || p.team === team) && p.name.toLowerCase().includes(q.toLowerCase())).sort((x, y) => y.runs - x.runs)
  const pa = players.find(p => p.name === a), pb = players.find(p => p.name === b)
  const mx = (k: (p: Player) => number) => Math.max(...players.map(k), 1)
  const axes: [string, (p: Player) => number][] = [['Average', p => p.avg], ['Strike rate', p => p.strike_rate], ['Runs', p => p.runs], ['Wickets', p => p.wickets], ['Economy', p => (p.economy ? Math.max(0, 14 - p.economy) : 0)]]
  const radar = axes.map(([l, fn]) => ({ axis: l, A: pa ? (fn(pa) / mx(fn)) * 100 : 0, B: pb ? (fn(pb) / mx(fn)) * 100 : 0 }))
  const pick = (p: Player) => { if (!a) setA(p.name); else if (!b && p.name !== a) setB(p.name); else { setA(p.name); setB('') } }
  return (
    <div>
      <PageHead title="Player Analytics" sub="Historical batting and bowling statistics from the dataset. These are descriptive numbers, not machine-learning predictions." right={<Tag tone="cyan">DEMO DATASET · fictional players</Tag>} />
      {players.length === 0 ? (offline ? <p className="text-white/60">Start the backend to load player statistics.</p> : <Skeleton h={300} />) : (
        <div className="grid lg:grid-cols-[1.5fr_1fr] gap-6">
          <div className="card">
            <div className="p-4 flex flex-wrap gap-3 border-b border-white/10">
              <select className="input !w-auto" value={team} onChange={e => setTeam(e.target.value)} aria-label="Team">{teams.map(t => <option key={t}>{t}</option>)}</select>
              <input className="input !w-56" placeholder="Search player" value={q} onChange={e => setQ(e.target.value)} />
              <span className="text-xs text-white/40 self-center">Click two players to compare</span></div>
            <div className="overflow-x-auto max-h-[560px]"><table className="w-full text-sm num">
              <thead className="sticky top-0 bg-ink-800 text-left text-white/50 text-xs"><tr>{['Player', 'Team', 'Runs', 'Avg', 'SR', 'Wkts', 'Econ', 'Last 5'].map(h => <th key={h} className="px-3 py-2 font-medium">{h}</th>)}</tr></thead>
              <tbody>{list.map(p => (
                <tr key={p.name} onClick={() => pick(p)} className={`cursor-pointer border-t border-white/5 hover:bg-white/5 ${p.name === a ? 'bg-neon/10' : p.name === b ? 'bg-cyan/10' : ''}`}>
                  <td className="px-3 py-2 font-sans font-medium">{p.name}<div className="text-[10px] text-white/40">{p.role}</div></td><td className="px-3 py-2 font-sans text-white/60">{p.team}</td>
                  <td className="px-3 py-2">{p.runs}</td><td className="px-3 py-2">{f1(p.avg)}</td><td className="px-3 py-2">{f1(p.strike_rate)}</td><td className="px-3 py-2">{p.wickets}</td><td className="px-3 py-2">{f1(p.economy)}</td><td className="px-3 py-2 text-white/50">{p.recent.join(' ')}</td></tr>))}</tbody></table></div>
          </div>
          <div className="card p-5 h-fit">
            <div className="font-display text-2xl uppercase mb-3">Compare</div>
            {!pa ? <p className="text-sm text-white/50">Select a player from the table.</p> : (<>
              <div className="h-60"><ResponsiveContainer><RadarChart data={radar}><PolarGrid stroke="rgba(255,255,255,.12)" /><PolarAngleAxis dataKey="axis" tick={{ fill: 'rgba(255,255,255,.6)', fontSize: 11 }} />
                <Radar name={pa.name} dataKey="A" stroke={C.neon} fill={C.neon} fillOpacity={0.25} />{pb && <Radar name={pb.name} dataKey="B" stroke={C.cyan} fill={C.cyan} fillOpacity={0.2} />}<Legend /></RadarChart></ResponsiveContainer></div>
              <table className="w-full text-sm num mt-2"><thead><tr className="text-xs text-white/40"><th /><th className="text-right text-neon font-sans">{pa.name}</th>{pb && <th className="text-right text-cyan font-sans">{pb.name}</th>}</tr></thead><tbody>
                {([['Runs', (p: Player) => p.runs], ['Average', (p: Player) => f1(p.avg)], ['Strike rate', (p: Player) => f1(p.strike_rate)], ['Fours / sixes', (p: Player) => `${p.fours} / ${p.sixes}`], ['Wickets', (p: Player) => p.wickets], ['Economy', (p: Player) => f1(p.economy)]] as [string, (p: Player) => string | number][]).map(([l, fn]) => (
                  <tr key={l} className="border-t border-white/5"><td className="py-1.5 font-sans text-white/50">{l}</td><td className="text-right">{fn(pa)}</td>{pb && <td className="text-right">{fn(pb)}</td>}</tr>))}</tbody></table>
              <button className="btn mt-4 py-1.5" onClick={() => { setA(''); setB('') }}>Clear</button></>)}
          </div>
        </div>)}
    </div>
  )
}
