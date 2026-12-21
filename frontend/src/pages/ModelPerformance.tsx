import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'
import { C, grid, tip } from '../utils/chart'
import { ErrorBox, PageHead, Skeleton, Stat, Tag, useAsync } from '../components/ui'

const pct = (n: number) => `${(n * 100).toFixed(1)}%`

export default function ModelPerformance() {
  const { data: m, loading, error, retry } = useAsync(api.metrics, [])
  if (loading) return <div><PageHead title="Model Performance" /><Skeleton h={300} /></div>
  if (error || !m) return <div><PageHead title="Model Performance" /><div className="card p-8 text-center"><div className="font-display text-3xl uppercase">Model not trained yet</div><p className="text-white/60 mt-2">Run <code className="num text-neon">python -m ml.train_all</code> inside backend/, then retry.</p><button className="btn mt-4" onClick={retry}>Retry</button></div>{error && !error.includes('not trained') && <div className="mt-4"><ErrorBox msg={error} retry={retry} /></div>}</div>
  const c = m.classification, r = m.regression, d = m.dataset, cm = c.confusion_matrix
  const sc = r.actual_vs_predicted_at_10_overs
  const lo = Math.min(...sc.map(s => Math.min(s.actual, s.predicted))), hi = Math.max(...sc.map(s => Math.max(s.actual, s.predicted)))
  const cal = [...c.calibration.map(x => ({ x: x.mean_predicted, observed: x.observed, ideal: x.mean_predicted }))]
  return (
    <div>
      <PageHead title="Model Performance" sub={`Every number comes from running evaluation code on held-out matches (${c.test_matches} test matches, split by match ID). Evaluated ${new Date(m.evaluated_at).toLocaleString()}.`} />
      {d.synthetic && <div className="mb-6 border border-cyan/30 bg-cyan/5 p-3 text-sm text-white/70" style={{ borderRadius: 4 }}><b className="text-cyan">Synthetic demo data.</b> These scores measure how well the forest learned the simulator, so they say nothing about accuracy on real cricket. Retrain on real data to get meaningful numbers.</div>}

      <h2 className="display text-3xl mb-4">Win model · Random Forest Classifier</h2>
      <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
        {[['Accuracy', pct(c.accuracy)], ['Precision', pct(c.precision)], ['Recall', pct(c.recall)], ['F1', c.f1.toFixed(3)], ['ROC-AUC', c.roc_auc.toFixed(3)], ['Brier', c.brier.toFixed(3)]].map(([l, v]) => <div key={l} className="card p-4"><Stat label={l} value={v} tone="text-neon" /></div>)}
      </div>
      <p className="text-xs text-white/45 mt-2">Brier score of always guessing the training win rate: {c.brier_baseline_train_base_rate.toFixed(3)}. Lower is better, so the model should sit below it.</p>
      <div className="grid lg:grid-cols-3 gap-6 mt-6">
        <div className="card p-6"><div className="label mb-4">Confusion matrix (test states: {c.n_test_states.toLocaleString()})</div>
          <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-center text-sm num"><div /><div className="label">Pred. defend</div><div className="label">Pred. chase win</div>
            <div className="label self-center">Actual defend</div><div className="p-4 bg-neon/15 border border-neon/30">{cm.tn.toLocaleString()}</div><div className="p-4 bg-alert/10 border border-alert/30">{cm.fp.toLocaleString()}</div>
            <div className="label self-center">Actual chase win</div><div className="p-4 bg-alert/10 border border-alert/30">{cm.fn.toLocaleString()}</div><div className="p-4 bg-neon/15 border border-neon/30">{cm.tp.toLocaleString()}</div></div></div>
        <div className="card p-6"><div className="label mb-3">Calibration: predicted vs observed win rate</div>
          <div className="h-56"><ResponsiveContainer><LineChart data={cal}><CartesianGrid stroke={grid} /><XAxis dataKey="x" type="number" domain={[0, 1]} tickFormatter={(v: number) => v.toFixed(1)} /><YAxis domain={[0, 1]} /><Tooltip {...tip} formatter={(v: number) => v.toFixed(2)} />
            <Line dataKey="ideal" stroke="rgba(255,255,255,.3)" strokeDasharray="4 4" dot={false} name="Perfect" /><Line dataKey="observed" stroke={C.neon} strokeWidth={2} name="Model" dot={{ r: 3 }} /></LineChart></ResponsiveContainer></div></div>
        <div className="card p-6"><div className="label mb-3">Accuracy by balls left in the chase</div>
          <div className="h-56"><ResponsiveContainer><BarChart data={c.accuracy_by_balls_left}><CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="range" /><YAxis domain={[0.5, 1]} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} /><Tooltip {...tip} formatter={(v: number) => pct(v)} /><Bar dataKey="accuracy" fill={C.neon} radius={[2, 2, 0, 0]} /></BarChart></ResponsiveContainer></div></div>
      </div>

      <h2 className="display text-3xl mt-12 mb-4">Score model · Random Forest Regressor</h2>
      <div className="grid grid-cols-3 gap-4">{[['Mean absolute error', `${r.mae.toFixed(1)} runs`], ['Root mean squared error', `${r.rmse.toFixed(1)} runs`], ['R²', r.r2.toFixed(3)]].map(([l, v]) => <div key={l} className="card p-4"><Stat label={l} value={v} tone="text-cyan" /></div>)}</div>
      <div className="grid lg:grid-cols-2 gap-6 mt-6">
        <div className="card p-6"><div className="label mb-3">Actual vs predicted final score (at 10 overs, held-out innings)</div>
          <div className="h-72"><ResponsiveContainer><ScatterChart><CartesianGrid stroke={grid} /><XAxis dataKey="predicted" type="number" name="Predicted" domain={[Math.floor(lo / 10) * 10, Math.ceil(hi / 10) * 10]} /><YAxis dataKey="actual" type="number" name="Actual" domain={[Math.floor(lo / 10) * 10, Math.ceil(hi / 10) * 10]} /><Tooltip {...tip} cursor={{ strokeDasharray: '3 3' }} />
            <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="rgba(255,255,255,.35)" strokeDasharray="4 4" /><Scatter data={sc} fill={C.cyan} fillOpacity={0.6} /></ScatterChart></ResponsiveContainer></div></div>
        <div className="card p-6"><div className="label mb-3">Error by overs completed (MAE, runs)</div>
          <div className="h-72"><ResponsiveContainer><BarChart data={r.mae_by_overs_completed.map(x => ({ ...x, range: `${x.range.split('-').map(n => (+n / 6).toFixed(0)).join('-')} ov` }))}><CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey="range" /><YAxis /><Tooltip {...tip} formatter={(v: number) => v.toFixed(1)} /><Bar dataKey="mae" fill={C.cyan} radius={[2, 2, 0, 0]} /></BarChart></ResponsiveContainer></div></div>
      </div>

      <div className="grid lg:grid-cols-2 gap-6 mt-6">
        {([['Win model feature importance', c.feature_importance, C.neon], ['Score model feature importance', r.feature_importance, C.cyan]] as const).map(([t, fi, col]) => (
          <div key={t} className="card p-6"><div className="label mb-3">{t}</div>{fi.slice(0, 8).map(f => <div key={f.feature} className="mb-2"><div className="flex justify-between text-xs"><span className="num">{f.feature}</span><span className="num" style={{ color: col }}>{(f.importance * 100).toFixed(1)}%</span></div><div className="h-1 bg-ink-900"><div className="h-full" style={{ width: `${f.importance * 200}%`, background: col }} /></div></div>)}</div>))}
      </div>

      <div className="card p-6 mt-6"><div className="flex justify-between mb-4"><span className="font-display text-2xl uppercase">Dataset overview</span><Tag tone={d.synthetic ? 'cyan' : 'neon'}>{d.synthetic ? 'SYNTHETIC' : 'REAL'}</Tag></div>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-6"><Stat label="Matches" value={d.matches.toLocaleString()} /><Stat label="Deliveries" value={d.deliveries.toLocaleString()} /><Stat label="Teams / venues" value={`${d.teams.length} / ${d.venues.length}`} /><Stat label="Avg 1st innings" value={d.avg_first_innings_score.toFixed(0)} /><Stat label="Chase win rate" value={pct(d.chase_win_rate)} /></div></div>
    </div>
  )
}
