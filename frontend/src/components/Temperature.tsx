import { useEffect, useState } from 'react';
import RunDetails from './RunDetails';
import type { RunMetadata } from './RunDetails';
export type TemperatureKind = 'SimpleRNN' | 'LSTM' | 'GRU';
type History = { epoch: number; loss: number; validation_loss: number; validation_mae: number };
type Report = RunMetadata & { model: string; status: string; active_model: string | null; history: History[]; error?: string; best_epoch?: number; test_mae?: number; test_rmse?: number; baseline_mae?: number; splits?: Record<string, number>; test_predictions?: { date: string; actual: number; predicted: number }[]; dataset: { rows: number; start: string; end: string; missing_days: number; lookback: number; epochs: number } };
type Forecast = { model: string; date: string; temperature: number; recent: { date: string; temperature: number }[] };
export function Chart({ series, labels, unit }: { series: { name: string; values: number[]; color: string }[]; labels: string[]; unit: string }) {
  const values = series.flatMap(s => s.values);
  if (!values.length) return null;
  const low = Math.min(...values), high = Math.max(...values), range = high-low || 1;
  return <><div className="chart-legend">{series.map(s => <span key={s.name} style={{ color: s.color }}>● {s.name}</span>)}</div><svg className="temperature-chart" viewBox="0 0 660 235" role="img" aria-label={`${series.map(s => s.name).join(' versus ')} graph, ${unit}`}>
    {[0,.5,1].map(t => <g key={t}><line x1="52" y1={190-t*160} x2="640" y2={190-t*160} stroke="#e8ecf3"/><text x="44" y={194-t*160} textAnchor="end">{(low+t*range).toFixed(high < 0.1 ? 4 : high < 1 ? 3 : 1)}</text></g>)}
    {series.map(s => <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" points={s.values.map((v,i) => `${52+i*588/Math.max(1,s.values.length-1)},${190-(v-low)/range*160}`).join(' ')}/>)}
    <text x="52" y="218">{labels[0]}</text><text x="640" y="218" textAnchor="end">{labels.at(-1)}</text><text x="345" y="234" textAnchor="middle">{unit}</text>
  </svg></>;
}
export default function Temperature({ kind }: { kind: TemperatureKind }) {
  const [report, setReport] = useState<Report | null>(null);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const response = await fetch(`/api/temperature?model=${kind}`, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Cannot load temperature dataset');
        if (!controller.signal.aborted) {
          setReport(data);
          if (data.active_model) timer = setTimeout(() => void refresh(), 1500);
        }
      } catch(e) { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Backend unavailable'); }
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [kind, revision]);
  async function action(type: 'train' | 'predict') {
    setBusy(true); setError('');
    try {
      const response = await fetch(`/api/temperature/${type}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: kind }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Request failed');
      if (type === 'train') { setReport(data); setForecast(null); setRevision(r => r+1); }
      else setForecast(data);
    } catch(e) { setError(e instanceof Error ? e.message : 'Request failed'); }
    finally { setBusy(false); }
  }
  const current = report?.model === kind ? report : null;
  const currentForecast = forecast?.model === kind ? forecast : null;
  const history = current?.history ?? [];
  const predictions = current?.test_predictions ?? [];
  return <>
    <section className="page-heading"><div><p className="eyebrow">TEMPERATURE FORECASTING</p><h1>{kind === 'SimpleRNN' ? 'Simple RNN' : kind}</h1><p>Use the previous 14 daily readings to predict the next day’s temperature.</p></div></section>
    <section className="model-card"><h2>temperatureDATASET.csv</h2><p>{current ? `${current.dataset.rows.toLocaleString()} readings · ${current.dataset.start} to ${current.dataset.end} · ${current.dataset.missing_days} missing days` : 'Loading dataset…'}</p><div className="architecture">14 daily temperatures → {kind} · 32 hidden units → Linear layer → Next-day temperature</div><p>Trained from scratch for 30 epochs. Earliest 70% for training, next 15% for validation, latest 15% for testing. Scaling uses training data only; windows crossing missing days are excluded.</p><p>{kind === 'SimpleRNN' ? 'A simple recurrent layer carries a hidden state between daily readings.' : kind === 'LSTM' ? 'Memory cells and input, forget and output gates help retain temporal information.' : 'Update and reset gates control how the hidden state changes.'}</p><div className="temperature-actions"><button className="primary" disabled={busy || !!current?.active_model} onClick={() => void action('train')}>{current?.active_model ? `Training ${current.active_model}…` : current?.status === 'completed' ? 'Retrain model' : 'Train model'}</button> <button className="primary" disabled={busy || current?.status !== 'completed'} onClick={() => void action('predict')}>{busy ? 'Working…' : 'Predict next day'}</button><span className="badge">{current?.status ?? 'loading'} · {history.length}/30 epochs</span></div>{current && <RunDetails {...current}/>}<p>Each retrain uses a fresh seed. Chronological data splits remain fixed for comparison.</p></section>
    {(error || current?.error) && <div className="error" role="alert">{error || current?.error}</div>}
    {current?.status === 'stale' && <p>Dataset changed. Click Train model to update the model.</p>}
    {currentForecast && <section className="results" aria-live="polite"><h2>Next-day forecast</h2><div className="metrics"><div><small>PREDICTED TEMPERATURE</small><strong>{currentForecast.temperature.toFixed(2)}</strong></div><div><small>FORECAST DATE</small><strong>{currentForecast.date}</strong></div><div><small>MODEL</small><strong>{kind}</strong></div></div><p>This is the day after the dataset’s final date, not tomorrow’s live weather. Values use the CSV’s temperature units.</p><Chart series={[{name:'Observed history', values:currentForecast.recent.map(r => r.temperature),color:'#6c59d2'}]} labels={currentForecast.recent.map(r => r.date)} unit="Temperature"/></section>}
    {current?.test_mae !== undefined && <section className="results"><h2>Held-out test results</h2><div className="metrics"><div><small>MAE · LOWER IS BETTER</small><strong>{current.test_mae.toFixed(2)}</strong></div><div><small>RMSE</small><strong>{current.test_rmse?.toFixed(2)}</strong></div><div><small>LAST-DAY BASELINE MAE</small><strong>{current.baseline_mae?.toFixed(2)}</strong></div></div><p>Errors are in the dataset’s temperature units. Best weights selected at epoch {current.best_epoch} using validation loss. Test windows: {current.splits?.test}. The baseline predicts the previous day’s temperature.</p><h3>Actual vs predicted · latest 90 test days</h3><Chart series={[{name:'Actual',values:predictions.map(p => p.actual),color:'#2eaa8c'},{name:'Predicted',values:predictions.map(p => p.predicted),color:'#6c59d2'}]} labels={predictions.map(p => p.date)} unit="Temperature"/><p>Each test prediction uses the preceding observed 14 days, rather than recursively using earlier predictions.</p></section>}
    {history.length > 0 && <section className="results"><h2>Training and validation loss</h2><Chart series={[{name:'Train MSE',values:history.map(h => h.loss),color:'#6c59d2'},{name:'Validation MSE',values:history.map(h => h.validation_loss),color:'#2eaa8c'}]} labels={history.map(h => `Epoch ${h.epoch}`)} unit="Mean squared error"/></section>}
  </>;
}
