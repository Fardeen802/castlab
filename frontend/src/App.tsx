import { useEffect, useState } from 'react';
import SideBar from './components/SideBar';
import './App.css';
import Temperature from './components/Temperature';
import Testing from './components/Testing';
import LogicGate from './components/LogicGate';
type Epoch = { epoch: number; loss: number; accuracy: number; validation_accuracy: number };
type Run = { status: string; model: string | null; history: Epoch[]; error: string | null; active_model?: string | null; checkpoint_exists?: boolean; elapsed_seconds?: number };
export default function App() {
  const [selected, setSelected] = useState<'ANN' | 'CNN' | 'ResNet' | 'EfficientNet' | 'ConvNet' | 'AND' | 'OR' | 'XOR' | 'Testing' | 'SimpleRNN' | 'LSTM' | 'GRU'>('ANN');
  const [run, setRun] = useState<Run>({ status: 'idle', model: null, history: [], error: null });
  const [error, setError] = useState('');
  const [sending, setSending] = useState(false);
  const [dataset, setDataset] = useState<{ available_train: number; validation_images: number } | null>(null);
  useEffect(() => {
    if (selected === 'SimpleRNN' || selected === 'LSTM' || selected === 'GRU' || selected === 'Testing' || selected === 'AND' || selected === 'OR' || selected === 'XOR') return;
    let active = true;
    async function refresh() {
      try {
        const response = await fetch(`/api/training?model=${selected}`);
        if (!response.ok) throw new Error('Backend unavailable');
        const data = await response.json();
        if (active) { setRun(data); setError(''); }
      } catch { if (active) setError('Cannot connect to backend. Start the FastAPI server on port 8000.'); }
    }
    void refresh();
    void fetch('/api/dataset').then(r => r.ok ? r.json() : Promise.reject()).then(d => { if (active) setDataset(d); }).catch(() => {});
    const timer = setInterval(() => void refresh(), 1500);
    return () => { active = false; clearInterval(timer); };
  }, [selected]);
  async function start() {
    setSending(true);
    try {
      const response = await fetch('/api/training', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: selected }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Training could not start');
      setRun(data); setError('');
    } catch (e) { setError(e instanceof Error ? e.message : 'Request failed'); }
    finally { setSending(false); }
  }
  const history = run.model === selected ? run.history : [];
  const last = history.at(-1);
  return <div className="layout"><SideBar selected={selected} onSelect={setSelected}/><main>
    <header><span>Workspace <span className="muted"> / Model studio</span></span><span className="badge">LOCAL DATASET</span></header>
    {selected === 'SimpleRNN' || selected === 'LSTM' || selected === 'GRU' ? <Temperature key={selected} kind={selected}/> : selected === 'Testing' ? <Testing/> : selected === 'AND' || selected === 'OR' || selected === 'XOR' ? <LogicGate gate={selected}/> : <>
    <section className="page-heading"><div><p className="eyebrow">BUILD · TRAIN · EVALUATE</p><h1>Model studio</h1><p>Explore neural networks for casting defect detection.</p></div><span className="dataset-tag">◉ &nbsp; Casting images</span></section>
    <div className="model-tabs">{(['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNet'] as const).map(m => <button className={selected === m ? 'chosen' : ''} key={m} onClick={() => setSelected(m)}>{m} model</button>)}</div>
    <section className="model-card"><div className="model-top"><div className="model-symbol">{selected === 'ANN' ? '⌘' : '▦'}</div><div><h2>{selected === 'ANN' ? 'Artificial Neural Network' : selected === 'CNN' ? 'Convolutional Neural Network' : selected === 'ResNet' ? 'Residual Neural Network' : selected === 'EfficientNet' ? 'EfficientNet-B0' : 'Deep Convolutional Network'}</h2><p>{selected === 'ANN' ? 'A dense network that learns from flattened image pixels.' : selected === 'CNN' ? 'Spatial filters that learn patterns and defects in casting images.' : selected === 'ResNet' ? 'A compact ResNet with skip connections, trained from scratch.' : selected === 'EfficientNet' ? 'Frozen ImageNet backbone with a trained two-class classifier.' : 'Six convolution layers with batch normalization and dropout.'}</p></div><span className="badge">{selected}</span></div>
    <div className="architecture">{(selected === 'ANN' ? ['64 × 64 grayscale', 'Flatten', 'Dense 128 → 32', '2 classes'] : selected === 'CNN' ? ['64 × 64 grayscale', 'Conv 8 → 16 + Pool', 'Dense 32', '2 classes'] : selected === 'ResNet' ? ['64 × 64 grayscale', 'Residual blocks 16 → 32', 'Global average pool', '2 classes'] : selected === 'EfficientNet' ? ['64px grayscale → 224px RGB', 'Frozen EfficientNet-B0', 'Train classifier', '2 classes'] : ['64 × 64 grayscale', 'Conv 16 → 32 → 64', 'Dense 128 + Dropout', '2 classes']).map((s,i) => <span key={s}>{i > 0 && <b>→</b>}{s}</span>)}</div>
    <div className="stats"><div><small>TRAINING IMAGES</small><strong>1,000</strong><span>500 per class</span></div><div><small>EPOCHS</small><strong>30</strong><span>Full training passes</span></div><div><small>BATCH SIZE</small><strong>32</strong><span>Adam · LR {selected === 'EfficientNet' ? '0.003' : '0.001'}{selected === 'EfficientNet' || selected === 'ConvNet' ? ' · cosine decay' : ''}</span></div><div><small>VALIDATION IMAGES</small><strong>{dataset?.validation_images ?? '—'}</strong><span>Separate test folder</span></div></div>
    <div className="train-bar"><span>{last && run.status === 'completed' ? 'Saved training results · retained after restart.' : 'Images are loaded and trained on the backend.'}</span><button className="primary" disabled={sending || !!run.active_model || !dataset || dataset.available_train < 1000} onClick={() => void start()}>{sending ? 'Starting…' : run.active_model ? `Training ${run.active_model}…` : last ? `↻  Retrain ${selected}` : `▶  Train ${selected}`}</button></div></section>
    {(error || run.error) && <div role="alert" className="error">{error || run.error}</div>}
    <section className="results"><div className="section-title"><h2>Training overview</h2><span className="badge">{run.model === selected ? run.status : 'idle'}</span></div><div className="progress-label"><span>Epoch {last?.epoch ?? 0} of 30</span><span>{run.model === selected ? run.elapsed_seconds ?? 0 : 0}s elapsed</span></div><progress aria-label="Training epochs completed" max={30} value={last?.epoch ?? 0}/><div className="metrics"><div><small>TRAIN ACCURACY</small><strong>{last ? `${(last.accuracy * 100).toFixed(1)}%` : '—'}</strong></div><div><small>VALIDATION ACCURACY</small><strong>{last ? `${(last.validation_accuracy * 100).toFixed(1)}%` : '—'}</strong></div><div><small>TRAINING LOSS</small><strong>{last?.loss ?? '—'}</strong></div></div>
    {!last ? <div className="empty">▥<h3>Ready when you are</h3><p>Choose a model and start training to see live epoch metrics here.</p></div> : <div className="table-wrap"><table><thead><tr><th>Epoch</th><th>Loss</th><th>Train accuracy</th><th>Validation accuracy</th></tr></thead><tbody>{[...history].reverse().map(h => <tr key={h.epoch}><td>{h.epoch}</td><td>{h.loss}</td><td>{(h.accuracy * 100).toFixed(1)}%</td><td>{(h.validation_accuracy * 100).toFixed(1)}%</td></tr>)}</tbody></table></div>}
    </section></>}<footer>Dataset: casting_data · Defective / OK · Saved models: backend/checkpoints</footer>
  </main></div>
}
