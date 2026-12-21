import type { Demo, Health, HistoryRow, Meta, Metrics, ModelInfo, Player, ScoreResp, WinResp } from '../types'

export class ApiError extends Error {
  constructor(msg: string, public status: number, public details?: string[]) { super(msg) }
}

// Empty in local dev (Vite proxy). On Vercel set VITE_API_URL to the Render URL, no trailing slash.
const BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? '').replace(/\/+$/, '')

async function req<T>(path: string, body?: unknown): Promise<T> {
  let r: Response
  try {
    r = await fetch(BASE + path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  } catch { throw new ApiError('Backend is not reachable. Start it with ./start.sh or python app.py', 0) }
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new ApiError([data.error, ...(data.details ?? [])].filter(Boolean).join(': ') || `HTTP ${r.status}`, r.status, data.details)
  return data as T
}

export interface StatePayload { battingTeam: string; bowlingTeam: string; venue: string; target?: number; runs: number; wickets: number; legalBalls: number; recentRuns: number }

export const api = {
  health: () => req<Health>('/api/health'),
  matches: () => req<{ meta: Meta; matches: Demo[] }>('/api/matches'),
  players: () => req<Player[]>('/api/players'),
  history: () => req<HistoryRow[]>('/api/history'),
  metrics: () => req<Metrics>('/api/model/metrics'),
  info: () => req<ModelInfo>('/api/model/info'),
  predictWin: (s: StatePayload) => req<WinResp>('/api/predict/win', s),
  predictScore: (s: StatePayload) => req<ScoreResp>('/api/predict/score', { ...s, target: undefined }),
  predictBatch: (states: StatePayload[]) => req<{ predictions: ({ ok: true; teamAWinProbability: number } | { ok: false; error: string })[] }>('/api/predict/batch', { states }),
}
