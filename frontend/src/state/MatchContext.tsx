// Shared match-simulator state. Every event calls the Flask API; the UI never invents probabilities.
import { createContext, useCallback, useContext, useEffect, useRef, useState, ReactNode } from 'react'
import { api, StatePayload } from '../services/api'
import type { Demo, Health, Meta, Player, ScoreResp, WinResp } from '../types'
import { applyEvent, Kind, manualState, MatchState, newMatch, recentRuns, status, terminalWin } from '../utils/cricket'

export interface TPoint { id: number; legal: number; runs: number; wickets: number; kind: string; win: number | null; terminal: boolean }
export interface Pred { win?: WinResp; score?: ScoreResp; loading: boolean; error?: string; terminal?: boolean; at?: string }

const FALLBACK: Meta = { teams: ['Ember Kings', 'Tide Titans'], venues: ['Harbour Oval'], synthetic: null }

export const toPayload = (m: MatchState): StatePayload => ({
  battingTeam: m.battingTeam, bowlingTeam: m.bowlingTeam, venue: m.venue, target: m.target,
  runs: m.runs, wickets: m.wickets, legalBalls: m.legal, recentRuns: recentRuns(m),
})

interface Ctx {
  match: MatchState; pred: Pred; timeline: TPoint[]; health: Health | null; offline: boolean
  meta: Meta; demos: Demo[]; players: Player[]; canUndo: boolean
  act: (k: Kind) => void; undo: () => void; reset: () => void; retry: () => void
  loadPreset: () => void; loadDemo: (d: Demo, cutBalls?: number) => Promise<void>
  setManual: (o: { battingTeam: string; bowlingTeam: string; venue: string; target: number; runs: number; wickets: number; legal: number }) => void
}
const C = createContext<Ctx>(null as unknown as Ctx)
export const useMatch = () => useContext(C)

export function MatchProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<Health | null>(null)
  const [offline, setOffline] = useState(false)
  const [meta, setMeta] = useState<Meta>(FALLBACK)
  const [demos, setDemos] = useState<Demo[]>([])
  const [players, setPlayers] = useState<Player[]>([])
  const [match, setMatch] = useState<MatchState>(() => newMatch({ title: 'Sample chase', battingTeam: 'Ember Kings', bowlingTeam: 'Tide Titans', venue: 'Harbour Oval', target: 185 }))
  const [stack, setStack] = useState<MatchState[]>([])
  const [timeline, setTimeline] = useState<TPoint[]>([])
  const [pred, setPred] = useState<Pred>({ loading: false })
  const seq = useRef(0)
  const pid = useRef(0)
  const squads = useRef<{ bat: Record<string, string[]>; bowl: Record<string, string[]> }>({ bat: {}, bowl: {} })

  const build = useCallback((o: { title: string; battingTeam: string; bowlingTeam: string; venue: string; target: number }) =>
    newMatch({ ...o, squad: squads.current.bat[o.battingTeam], bowlers: squads.current.bowl[o.bowlingTeam] }), [])

  const predictFor = useCallback(async (m: MatchState, pointId?: number) => {
    const my = ++seq.current
    const st = status(m)
    if (st.state !== 'live') {
      if (pointId != null) setTimeline(t => t.map(p => (p.id === pointId ? { ...p, win: terminalWin(st.state), terminal: true } : p)))
      setPred({ loading: false, terminal: true, at: new Date().toISOString() })
      return
    }
    setPred(p => ({ ...p, loading: true, error: undefined }))
    const payload = toPayload(m)
    const [w, s] = await Promise.allSettled([api.predictWin(payload), api.predictScore(payload)])
    if (w.status === 'fulfilled' && pointId != null) setTimeline(t => t.map(p => (p.id === pointId ? { ...p, win: w.value.teamA.winProbability } : p)))
    if (my !== seq.current) return // a newer request replaced this one
    setOffline(w.status === 'rejected' && (w.reason as { status?: number }).status === 0)
    setPred({ win: w.status === 'fulfilled' ? w.value : undefined, score: s.status === 'fulfilled' ? s.value : undefined,
      loading: false, error: w.status === 'rejected' ? (w.reason as Error).message : undefined, at: new Date().toISOString() })
  }, [])

  const startFresh = useCallback((m: MatchState) => {
    const id = ++pid.current
    setStack([]); setMatch(m)
    setTimeline([{ id, legal: m.legal, runs: m.runs, wickets: m.wickets, kind: 'start', win: null, terminal: false }])
    predictFor(m, id)
  }, [predictFor])

  const loadPreset = useCallback(() => {
    // The scenario from the project brief: chasing 185, 165/5 after 18.2 overs
    const m = manualState(build({ title: 'Final-overs chase', battingTeam: 'Ember Kings', bowlingTeam: 'Tide Titans', venue: 'Harbour Oval', target: 185 }), 165, 5, 110)
    startFresh(m)
  }, [build, startFresh])

  const loadDemo = useCallback(async (d: Demo, cut = 96) => {
    let m = build({ title: d.title, battingTeam: d.battingTeam, bowlingTeam: d.bowlingTeam, venue: d.venue, target: d.target })
    const states = [m]
    for (const ev of d.events) {
      if (m.legal >= cut || status(m).state !== 'live') break
      m = applyEvent(m, ev as Kind); states.push(m)
    }
    const pts: TPoint[] = states.map((s, i) => ({ id: ++pid.current, legal: s.legal, runs: s.runs, wickets: s.wickets,
      kind: i ? s.balls[s.balls.length - 1].kind : 'start', win: null, terminal: false }))
    setStack(states.slice(0, -1)); setMatch(m); setTimeline(pts)
    try {
      const r = await api.predictBatch(states.map(toPayload))
      setTimeline(pts.map((p, i) => { const x = r.predictions[i]; return x.ok ? { ...p, win: x.teamAWinProbability } : p }))
    } catch { /* single-state prediction below reports the error */ }
    predictFor(m, pts[pts.length - 1].id)
  }, [build, predictFor])

  // initial load
  useEffect(() => {
    (async () => {
      const [h, mt, pl] = await Promise.allSettled([api.health(), api.matches(), api.players()])
      if (h.status === 'fulfilled') setHealth(h.value); else setOffline(true)
      if (mt.status === 'fulfilled') { if (mt.value.meta.teams.length) setMeta(mt.value.meta); setDemos(mt.value.matches) }
      if (pl.status === 'fulfilled') {
        setPlayers(pl.value)
        for (const t of new Set(pl.value.map(p => p.team))) {
          const mine = pl.value.filter(p => p.team === t)
          squads.current.bat[t] = [...mine].sort((a, b) => a.bat_pos - b.bat_pos).map(p => p.name)
          squads.current.bowl[t] = [...mine].sort((a, b) => b.bowl_balls - a.bowl_balls).slice(0, 5).map(p => p.name)
        }
      }
      loadPreset()
    })()
  }, [loadPreset])

  const act = (k: Kind) => {
    let next: MatchState
    try { next = applyEvent(match, k) } catch { return }
    const id = ++pid.current
    setStack(s => [...s, match]); setMatch(next)
    setTimeline(t => [...t, { id, legal: next.legal, runs: next.runs, wickets: next.wickets, kind: k, win: null, terminal: false }])
    predictFor(next, id)
  }
  const undo = () => {
    if (!stack.length) return
    const prev = stack[stack.length - 1]
    setStack(s => s.slice(0, -1)); setMatch(prev)
    setTimeline(t => t.slice(0, -1))
    predictFor(prev, timeline.length > 1 ? timeline[timeline.length - 2].id : undefined)
  }
  const reset = () => startFresh(build({ title: match.title, battingTeam: match.battingTeam, bowlingTeam: match.bowlingTeam, venue: match.venue, target: match.target }))
  const retry = () => { api.health().then(h => { setHealth(h); setOffline(false) }).catch(() => setOffline(true)); predictFor(match, timeline[timeline.length - 1]?.id) }
  const setManual: Ctx['setManual'] = o => startFresh(manualState(build({ title: 'Custom scenario', ...o }), o.runs, o.wickets, o.legal))

  return <C.Provider value={{ match, pred, timeline, health, offline, meta, demos, players, canUndo: stack.length > 0, act, undo, reset, retry, loadPreset, loadDemo, setManual }}>{children}</C.Provider>
}
