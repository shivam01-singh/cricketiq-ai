// Cricket rules engine for the simulator. Pure functions: no React, easy to test and explain.
export const MAX_BALLS = 120
export const MAX_WICKETS = 10
export type Kind = 'dot' | '1' | '2' | '3' | 'four' | 'six' | 'wicket' | 'wide' | 'noball'

export const KINDS: { kind: Kind; label: string; runs: number; legal: boolean; wicket: boolean }[] = [
  { kind: 'dot', label: 'Dot', runs: 0, legal: true, wicket: false },
  { kind: '1', label: '1', runs: 1, legal: true, wicket: false },
  { kind: '2', label: '2', runs: 2, legal: true, wicket: false },
  { kind: '3', label: '3', runs: 3, legal: true, wicket: false },
  { kind: 'four', label: 'Four', runs: 4, legal: true, wicket: false },
  { kind: 'six', label: 'Six', runs: 6, legal: true, wicket: false },
  { kind: 'wicket', label: 'Wicket', runs: 0, legal: true, wicket: true },
  { kind: 'wide', label: 'Wide', runs: 1, legal: false, wicket: false },
  { kind: 'noball', label: 'No ball', runs: 1, legal: false, wicket: false },
]
const def = (k: Kind) => KINDS.find(x => x.kind === k)!

export interface Ball { kind: Kind; over: string; batter: string; bowler: string; runs: number; legal: boolean; text: string; runsAfter: number; wicketsAfter: number }
export interface MatchState {
  title: string; battingTeam: string; bowlingTeam: string; venue: string; target: number
  runs: number; wickets: number; legal: number
  hist: number[]                       // hist[k] = runs after the k-th legal ball (used for "last 12 balls")
  balls: Ball[]; squad: string[]; bowlers: string[]
  striker: number; nonStriker: number; next: number
  bat: Record<string, { runs: number; balls: number }>
  bowl: Record<string, { runs: number; balls: number; wkts: number }>
}

export const oversStr = (legal: number) => `${Math.floor(legal / 6)}.${legal % 6}`
export const recentRuns = (m: MatchState) => m.runs - (m.hist[Math.max(0, m.legal - 12)] ?? 0)

export function newMatch(o: { title: string; battingTeam: string; bowlingTeam: string; venue: string; target: number; squad?: string[]; bowlers?: string[] }): MatchState {
  const squad = o.squad?.length ? o.squad : Array.from({ length: 11 }, (_, i) => `Batter ${i + 1}`)
  const bowlers = o.bowlers?.length ? o.bowlers : ['Bowler 1', 'Bowler 2', 'Bowler 3', 'Bowler 4', 'Bowler 5']
  return { title: o.title, battingTeam: o.battingTeam, bowlingTeam: o.bowlingTeam, venue: o.venue, target: o.target, runs: 0, wickets: 0, legal: 0,
    hist: [0], balls: [], squad, bowlers, striker: 0, nonStriker: 1, next: 2, bat: {}, bowl: {} }
}

// Jump to a manually entered score. Earlier over-by-over history is unknown, so it is spread evenly (an assumption).
export function manualState(m: MatchState, runs: number, wickets: number, legal: number): MatchState {
  const hist = Array.from({ length: legal + 1 }, (_, k) => (legal ? Math.round((runs * k) / legal) : 0))
  return { ...m, runs, wickets, legal, hist, balls: [], striker: Math.min(wickets, 9), nonStriker: Math.min(wickets + 1, 10), next: Math.min(wickets + 2, 10), bat: {}, bowl: {} }
}

export function status(m: MatchState): { state: 'live' | 'chase_won' | 'defended' | 'tie'; text: string } {
  if (m.runs >= m.target) return { state: 'chase_won', text: `${m.battingTeam} won by ${MAX_WICKETS - m.wickets} wickets` }
  if (m.wickets >= MAX_WICKETS || m.legal >= MAX_BALLS) {
    if (m.runs === m.target - 1) return { state: 'tie', text: 'Match tied' }
    return { state: 'defended', text: `${m.bowlingTeam} won by ${m.target - 1 - m.runs} runs` }
  }
  return { state: 'live', text: `${m.battingTeam} need ${m.target - m.runs} runs from ${MAX_BALLS - m.legal} balls` }
}

export const terminalWin = (s: ReturnType<typeof status>['state']) => (s === 'chase_won' ? 1 : s === 'tie' ? 0.5 : 0)

const PHRASES: Record<Kind, string[]> = {
  dot: ['defended solidly, no run', 'beaten outside off, dot ball', 'pushed straight to the fielder'],
  '1': ['worked away for a single', 'nudged into the gap, one run', 'tapped and run'],
  '2': ['placed in the gap, they come back for two', 'good running, two runs'],
  '3': ['driven deep, three runs after a sprint', 'chased down just short of the rope, three'],
  four: ['FOUR! Cracked through the covers', 'FOUR! Races away to the rope', 'FOUR! Pulled hard along the ground'],
  six: ['SIX! Launched over the boundary', 'SIX! Clean strike, into the stands', 'SIX! Dispatched over long-on'],
  wicket: ['WICKET! Bowled, the stumps are shattered', 'WICKET! Caught in the deep', 'WICKET! Trapped in front'],
  wide: ['wide, drifting down the leg side', 'wide, too far outside off'],
  noball: ['no ball, overstepped', 'no ball, waist-high full toss'],
}

export function applyEvent(m: MatchState, kind: Kind): MatchState {
  if (status(m).state !== 'live') throw new Error('The innings is over')
  const d = def(kind)
  const over = Math.floor(m.legal / 6)
  const batter = m.squad[Math.min(m.striker, m.squad.length - 1)]
  const bowler = m.bowlers[over % m.bowlers.length]
  const runs = m.runs + d.runs
  const wickets = m.wickets + (d.wicket ? 1 : 0)
  const legal = m.legal + (d.legal ? 1 : 0)
  let { striker, nonStriker, next } = m
  if (d.wicket) { striker = next; next = Math.min(next + 1, 10) }
  if (d.legal && (kind === '1' || kind === '3')) [striker, nonStriker] = [nonStriker, striker]
  if (d.legal && legal % 6 === 0) [striker, nonStriker] = [nonStriker, striker]
  const faced = d.legal || kind === 'noball'
  const batRuns = kind === 'wide' || kind === 'noball' || kind === 'wicket' ? 0 : d.runs
  const b = m.bat[batter] ?? { runs: 0, balls: 0 }
  const w = m.bowl[bowler] ?? { runs: 0, balls: 0, wkts: 0 }
  const list = PHRASES[kind]
  const text = `${bowler} to ${batter}: ${list[m.balls.length % list.length]}`
  const ball: Ball = { kind, over: `${over}.${(m.legal % 6) + 1}`, batter, bowler, runs: d.runs, legal: d.legal, text, runsAfter: runs, wicketsAfter: wickets }
  return { ...m, runs, wickets, legal, striker, nonStriker, next, balls: [...m.balls, ball],
    hist: d.legal ? [...m.hist, runs] : m.hist,
    bat: { ...m.bat, [batter]: { runs: b.runs + batRuns, balls: b.balls + (faced ? 1 : 0) } },
    bowl: { ...m.bowl, [bowler]: { runs: w.runs + d.runs, balls: w.balls + (d.legal ? 1 : 0), wkts: w.wkts + (d.wicket ? 1 : 0) } } }
}

export function rates(m: MatchState) {
  const left = MAX_BALLS - m.legal
  return { crr: m.legal ? (m.runs * 6) / m.legal : 0, rrr: left ? Math.max(0, ((m.target - m.runs) * 6) / left) : 0, ballsLeft: left, runsLeft: m.target - m.runs, wicketsLeft: MAX_WICKETS - m.wickets }
}
