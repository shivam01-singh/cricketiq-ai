import { animate, AnimatePresence, motion } from 'framer-motion'
import { AlertTriangle, RefreshCw } from 'lucide-react'
import { ReactNode, useCallback, useEffect, useState } from 'react'
import { useMatch } from '../state/MatchContext'

export function Count({ value, decimals = 0, suffix = '' }: { value: number; decimals?: number; suffix?: string }) {
  const [v, setV] = useState(value)
  useEffect(() => { const c = animate(v, value, { duration: 0.6, ease: 'easeOut', onUpdate: setV }); return () => c.stop() }, [value]) // eslint-disable-line
  return <>{v.toFixed(decimals)}{suffix}</>
}

export function Flip({ value, className = '' }: { value: string | number; className?: string }) {
  return (
    <span className={`relative inline-block overflow-hidden align-bottom ${className}`}>
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span key={String(value)} className="inline-block" initial={{ y: '-60%', opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: '60%', opacity: 0 }} transition={{ duration: 0.25 }}>{value}</motion.span>
      </AnimatePresence>
    </span>
  )
}

export function PageHead({ title, sub, right }: { title: string; sub?: string; right?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 mb-8">
      <div><h1 className="display text-5xl md:text-6xl">{title}</h1>{sub && <p className="mt-3 max-w-2xl text-white/60">{sub}</p>}</div>{right}
    </div>
  )
}

export function Tag({ children, tone = 'neon' }: { children: ReactNode; tone?: 'neon' | 'cyan' | 'alert' | 'muted' | 'violet' }) {
  const c = { neon: 'text-neon border-neon/40', cyan: 'text-cyan border-cyan/40', alert: 'text-alert border-alert/40', muted: 'text-white/50 border-white/15', violet: 'text-violet border-violet/40' }[tone]
  return <span className={`inline-block border px-1.5 py-0.5 text-[10px] font-semibold ${c}`} style={{ borderRadius: 3 }}>{children}</span>
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: string; tone?: string }) {
  return (<div><div className="label">{label}</div><div className={`num text-2xl font-semibold mt-1 ${tone ?? ''}`}>{value}</div>{hint && <div className="text-xs text-white/40 mt-0.5">{hint}</div>}</div>)
}

export function ProbBar({ aName, bName, a }: { aName: string; bName: string; a: number }) {
  return (
    <div>
      <div className="flex justify-between items-end mb-2">
        <div><div className="label">{aName}</div><div className="display text-6xl text-neon num"><Count value={a * 100} suffix="%" /></div></div>
        <div className="text-right"><div className="label">{bName}</div><div className="display text-6xl text-cyan num"><Count value={(1 - a) * 100} suffix="%" /></div></div>
      </div>
      <div className="flex h-3 bg-ink-900 overflow-hidden" style={{ borderRadius: 2 }}>
        <motion.div className="bg-neon" animate={{ width: `${a * 100}%` }} transition={{ type: 'spring', stiffness: 80, damping: 18 }} />
        <motion.div className="bg-cyan" animate={{ width: `${(1 - a) * 100}%` }} transition={{ type: 'spring', stiffness: 80, damping: 18 }} />
      </div>
    </div>
  )
}

export function ErrorBox({ msg, retry }: { msg: string; retry?: () => void }) {
  return (
    <div className="card border-alert/40 p-4 flex items-start gap-3">
      <AlertTriangle className="text-alert shrink-0 mt-0.5" size={18} />
      <div className="flex-1 text-sm"><div className="font-semibold text-alert">Something went wrong</div><div className="text-white/70 mt-1">{msg}</div></div>
      {retry && <button className="btn" onClick={retry}><RefreshCw size={14} />Retry</button>}
    </div>
  )
}

export const Skeleton = ({ h = 120 }: { h?: number }) => <div className="shimmer" style={{ height: h, borderRadius: 6 }} />

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [s, setS] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true })
  const run = useCallback(() => {
    setS(x => ({ ...x, loading: true, error: undefined }))
    fn().then(d => setS({ data: d, loading: false })).catch(e => setS({ loading: false, error: (e as Error).message }))
  }, deps) // eslint-disable-line
  useEffect(run, [run])
  return { ...s, retry: run }
}

// Shown whenever the loaded model was trained on generated demo data
export function DataBanner() {
  const { health, offline, retry } = useMatch()
  if (offline) return (
    <div className="mb-6 card border-alert/40 p-3 flex items-center justify-between gap-3 text-sm">
      <span><b className="text-alert">Backend offline.</b> <span className="text-white/70">The simulator still works, but predictions need the Flask API (./start.sh).</span></span>
      <button className="btn py-1.5" onClick={retry}><RefreshCw size={14} />Retry</button>
    </div>)
  if (health && health.dataset.synthetic) return (
    <div className="mb-6 border border-cyan/30 bg-cyan/5 p-3 text-sm text-white/70" style={{ borderRadius: 4 }}>
      <b className="text-cyan">Demo data.</b> The models were trained on a synthetic dataset, not real match history. Probabilities show how the pipeline behaves, not real-world cricket results. See the README to train on real data.
    </div>)
  if (health && !health.modelsLoaded.win) return <div className="mb-6 card border-alert/40 p-3 text-sm"><b className="text-alert">Model not trained yet.</b> Run <code className="num">python -m ml.train_all</code> in backend/.</div>
  return null
}
