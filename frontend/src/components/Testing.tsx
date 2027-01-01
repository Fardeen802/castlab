import { useEffect, useRef, useState } from 'react';
import { modelNames } from '../navigation';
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
      setModels(data.models.filter(m => m.trained));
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
    <section className="page-heading"><div><p className="eyebrow">TEST A TRAINED MODEL</p><h1>Casting image prediction</h1><p>Upload a casting image to predict whether it is defective or OK.</p></div></section>
    {!models.length && <p role="status">Train a CNN model or the Vision Transformer to enable prediction.</p>}
    <div className="prediction-model-grid" aria-label="Available prediction models">{models.map((item,index) => <button key={item.name} disabled={!item.trained} aria-pressed={model===item.name} className={`prediction-model-choice ${model===item.name ? 'selected' : ''}`} onClick={() => {clearResult();setModel(item.name);}}><span className={`tile-icon ${['blue','green','purple','orange','cyan','purple'][index]}`}>{item.name.slice(0,1)}</span><strong>{modelNames[item.name]??item.name}</strong><span className={`availability ${item.trained ? 'ready' : ''}`}>{item.trained ? 'Trained' : 'Train first'}</span></button>)}</div>
    <div className="prediction-layout"><section className="model-card prediction-form"><h2>Upload a casting image</h2><p>Select a trained model and import a sample to classify its quality.</p>
      <div className="testing-fields"><label>Trained model<select value={model} onChange={e => { clearResult(); setModel(e.target.value); }}>
        {models.map(m => <option key={m.name} value={m.name} disabled={!m.trained}>{modelNames[m.name] ?? m.name}{m.trained ? '' : ' — train first'}</option>)}
      </select></label><label className="image-upload-field"><span className="upload-symbol" aria-hidden="true">⇧</span><strong>Choose an image to inspect</strong><span>JPEG, PNG or WebP · up to 5 MB</span><input aria-label="Import image" type="file" accept="image/jpeg,image/png,image/webp" onChange={e => {
        clearResult(); const selected = e.target.files?.[0] ?? null;
        setFile(null); setPreview('');
        if (selected && selected.size > 5 * 1024 * 1024) { setError('Image must be 5 MB or smaller.'); e.target.value = ''; return; }
        setFile(selected);
        if (selected) setPreview(URL.createObjectURL(selected));
      }}/></label></div>
      <p>JPEG, PNG or WebP · up to 5 MB. Images are processed locally by the backend and are not saved.</p>
      {file && <div className="testing-preview"><img src={preview} alt={`Uploaded image: ${file.name}`}/><span>{file.name}</span></div>}
      {error && <div role="alert" className="error">{error}</div>}
      <button className="primary" disabled={!file || busy || !models.some(m => m.name === model && m.trained)} onClick={() => void predict()}>{busy ? 'Predicting…' : 'Predict image'}</button>
    </section>
    <section className="results prediction-result" aria-live="polite"><h2>Prediction</h2>{result ? <>
      <div className="metrics"><div><small>RESULT</small><strong>{result.prediction}</strong></div><div><small>MODEL</small><strong>{result.model}</strong></div><div><small>CONFIDENCE</small><strong>{(result.confidence*100).toFixed(1)}%</strong></div></div>
      <div className="prediction-scores">{result.scores.map(score => <div key={score.label}><label>{score.label}<span>{(score.probability*100).toFixed(1)}%</span></label><progress aria-label={`${score.label} score`} max={1} value={score.probability}/></div>)}</div>
      <p>Confidence is the model’s score for this image, not a guarantee of correctness. Use casting inspection images similar to the training data.</p>
    </> : <div className="empty"><h3>{busy ? 'Evaluating your image…' : 'Ready to test'}</h3><p>Select a model, import an image, then click Predict image.</p></div>}</section></div>
    <section className="results"><h2>How prediction works</h2><div className="workflow-grid">{[['Upload','Select a casting inspection image.'],['Prepare','Use the same preprocessing as model training.'],['Predict','Run the selected in-memory model without retraining.'],['Review','Read the predicted class and both model scores.']].map(([title,text])=><div className="workflow-card" key={title}><h3>{title}</h3><p>{text}</p></div>)}</div></section>
  </>;
}
