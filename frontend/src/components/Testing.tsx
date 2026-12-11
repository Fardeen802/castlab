import { useEffect, useRef, useState } from 'react';
type Model = { name: string; trained: boolean };
type Prediction = { model: string; prediction: string; confidence: number; scores: { label: string; probability: number }[] };
export default function Testing() {
  const [models, setModels] = useState<Model[]>([]);
  const [model, setModel] = useState('EfficientNet');
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/testing/models', { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error('Could not load available models. Start the backend.');
      return response.json() as Promise<{ models: Model[] }>;
    }).then(data => {
      setModels(data.models);
      setModel(data.models.find(m => m.name === 'EfficientNet' && m.trained)?.name ?? data.models.find(m => m.trained)?.name ?? 'EfficientNet');
    }).catch(e => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Backend unavailable'); });
    return () => { controller.abort(); request.current?.abort(); };
  }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  function clearResult() {
    request.current?.abort();
    request.current = null;
    setBusy(false); setResult(null); setError('');
  }
  async function predict() {
    if (!file) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true); setError(''); setResult(null);
    try {
      const response = await fetch(`/api/predict?model=${encodeURIComponent(model)}`, {
        method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file, signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Prediction failed.');
      if (!controller.signal.aborted) setResult(data);
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Cannot connect to the backend.');
    } finally { if (request.current === controller) setBusy(false); }
  }
  return <>
    <section className="page-heading"><div><p className="eyebrow">TEST A TRAINED MODEL</p><h1>Image testing</h1><p>Upload a casting image to predict whether it is defective or OK.</p></div></section>
    <section className="model-card"><h2>Choose model and image</h2>
      <div className="testing-fields"><label>Trained model<select value={model} onChange={e => { clearResult(); setModel(e.target.value); }}>
        {models.map(m => <option key={m.name} value={m.name} disabled={!m.trained}>{m.name}{m.trained ? '' : ' — train first'}</option>)}
      </select></label><label>Import image<input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => {
        clearResult(); const selected = e.target.files?.[0] ?? null;
        setFile(null); setPreview('');
        if (selected && selected.size > 5 * 1024 * 1024) { setError('Image must be 5 MB or smaller.'); e.target.value = ''; return; }
        setFile(selected);
        if (selected) setPreview(URL.createObjectURL(selected));
      }}/></label></div>
      <p>JPEG, PNG or WebP · up to 5 MB. Images are processed locally by the backend and are not saved.</p>
      {file && <div className="testing-preview"><img src={preview} alt={`Uploaded image: ${file.name}`}/><span>{file.name}</span></div>}
      <button className="primary" disabled={!file || busy || !models.some(m => m.name === model && m.trained)} onClick={() => void predict()}>{busy ? 'Predicting…' : 'Predict image'}</button>
    </section>
    {error && <div className="error" role="alert">{error}</div>}
    <section className="results" aria-live="polite"><h2>Prediction</h2>{result ? <>
      <div className="metrics"><div><small>RESULT</small><strong>{result.prediction}</strong></div><div><small>MODEL</small><strong>{result.model}</strong></div><div><small>CONFIDENCE</small><strong>{(result.confidence*100).toFixed(1)}%</strong></div></div>
      <div className="prediction-scores">{result.scores.map(score => <div key={score.label}><label>{score.label}<span>{(score.probability*100).toFixed(1)}%</span></label><progress aria-label={`${score.label} score`} max={1} value={score.probability}/></div>)}</div>
      <p>Confidence is the model’s score for this image, not a guarantee of correctness. Use casting inspection images similar to the training data.</p>
    </> : <div className="empty"><h3>{busy ? 'Evaluating your image…' : 'Ready to test'}</h3><p>Select a model, import an image, then click Predict image.</p></div>}</section>
  </>;
}
