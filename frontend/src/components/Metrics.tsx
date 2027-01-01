import { useEffect, useState } from 'react';
import type { RunMetadata } from './RunDetails';
type ImageModel = RunMetadata & { model: string; architecture: string; strategy: string; status: string; epochs_completed: number; epochs_total: number; training_images: number; training_per_class: number; available_training_images: number; validation_images: number; train_accuracy: number | null; validation_accuracy: number | null; train_error_rate: number | null; validation_error_rate: number | null; generalization_gap: number | null; loss: number | null; elapsed_seconds?: number; error?: string };
type SequenceModel = RunMetadata & { model: string; status: string; epochs_completed?: number; epochs_total?: number; best_epoch?: number; splits?: Record<string,number>; dataset_rows?: number; lookback?: number; loss?: number; validation_loss?: number; validation_mae?: number; test_mae?: number; test_rmse?: number; baseline_mae?: number; mae_improvement?: number; error?: string };
type Gate = { model: string; cases: number; correct: number; accuracy: number; epochs_completed: number; strategy: string };
type Comparison = { images: ImageModel[]; temperature: SequenceModel[]; gates: Gate[]; image_note: string; temperature_note: string };
function number(value: number | null | undefined, digits=2) { return value==null ? '—' : value.toFixed(digits); }
function percent(value: number | null | undefined) { return value==null ? '—' : `${(value*100).toFixed(2)}%`; }
function Metric({ label, value }: { label: string; value: string | number }) { return <div><small>{label}</small><strong>{value}</strong></div>; }
export default function Metrics() {
  const [data,setData] = useState<Comparison | null>(null);
  const [error,setError] = useState('');
  const [revision,setRevision] = useState(0);
  const [loaded,setLoaded] = useState(-1);
  const [tab,setTab] = useState<'images'|'temperature'|'gates'>('images');
  const [sort,setSort] = useState('name');
  useEffect(()=>{
    const controller = new AbortController();
    void fetch('/api/metrics',{signal:controller.signal}).then(async response=>{
      const result=await response.json();
      if(!response.ok) throw new Error(result.detail || 'Cannot load model metrics');
      if(!controller.signal.aborted) {setData(result);setError('');setLoaded(revision);}
    }).catch(e=>{if(!controller.signal.aborted){setError(e instanceof Error ? e.message : 'Backend unavailable');setLoaded(revision);}});
    return ()=>controller.abort();
  },[revision]);
  const images = [...(data?.images ?? [])].sort((a,b)=>sort==='score' ? (b.validation_accuracy??-1)-(a.validation_accuracy??-1) : a.model.localeCompare(b.model));
  const sequences = [...(data?.temperature ?? [])].sort((a,b)=>sort==='score' ? (a.test_mae??Infinity)-(b.test_mae??Infinity) : a.model.localeCompare(b.model));
  return <>
    <section className="page-heading"><div><p className="eyebrow">COMPARE RECORDED RESULTS</p><h1>Model metrics</h1><p>Compare dataset sizes, training results and evaluation errors side by side.</p></div><button className="primary" disabled={loaded!==revision} onClick={()=>setRevision(r=>r+1)}>Refresh metrics</button></section>
    <div className="model-tabs">{(['images','temperature','gates'] as const).map(value=><button key={value} className={tab===value?'chosen':''} aria-pressed={tab===value} onClick={()=>setTab(value)}>{value==='images'?'Image models':value==='temperature'?'Temperature models':'Logic gates'}</button>)}</div>
    {error&&<div className="error" role="alert">{error}</div>}
    {loaded!==revision ? <p role="status">Loading session metrics…</p> : !error&&data&&<>
      {tab!=='gates'&&<div className="explore-controls"><label>Sort cards<select value={sort} onChange={e=>setSort(e.target.value)}><option value="name">Model name</option><option value="score">{tab==='images'?'Validation accuracy: highest first':'Test MAE: lowest first'}</option></select></label><span>Refresh after training to load the latest results.</span></div>}
      {tab==='images'&&<><p>{data.image_note}</p><div className="comparison-grid">{images.map(model=><article className="comparison-card" key={model.model}>
        <div className="section-title"><h2>{model.model}</h2><span className="badge">{model.status}</span></div><p>{model.architecture}<br/>{model.strategy}</p>
        <div className="comparison-values"><Metric label="TRAINING IMAGES" value={model.training_images.toLocaleString()}/><Metric label="VALIDATION IMAGES" value={model.validation_images.toLocaleString()}/><Metric label="TRAIN ACCURACY" value={percent(model.train_accuracy)}/><Metric label="VALIDATION ACCURACY" value={percent(model.validation_accuracy)}/><Metric label="TRAIN ERROR RATE" value={percent(model.train_error_rate)}/><Metric label="VALIDATION ERROR RATE" value={percent(model.validation_error_rate)}/></div>
        {model.error&&<p role="alert">{model.error}</p>}
      </article>)}</div><section className="results metrics-table"><h2>Image comparison table</h2><div className="table-scroll"><table><thead><tr><th>Model</th><th>Train images</th><th>Validation images</th><th>Train accuracy</th><th>Validation accuracy</th><th>Train error rate</th><th>Validation error rate</th></tr></thead><tbody>{images.map(m=><tr key={m.model}><td>{m.model}</td><td>{m.training_images}</td><td>{m.validation_images}</td><td>{percent(m.train_accuracy)}</td><td>{percent(m.validation_accuracy)}</td><td>{percent(m.train_error_rate)}</td><td>{percent(m.validation_error_rate)}</td></tr>)}</tbody></table></div><p>Error rate = 100% − accuracy.</p></section></>}
      {tab==='temperature'&&<><p>{data.temperature_note}</p><div className="comparison-grid">{sequences.map(model=><article className="comparison-card" key={model.model}><div className="section-title"><h2>{model.model==='SimpleRNN'?'Simple RNN':model.model}</h2><span className="badge">{model.status}</span></div><p>Trained from scratch · {model.lookback??14}-day input window</p><div className="comparison-values"><Metric label="DATASET ROWS" value={model.dataset_rows?.toLocaleString()??'—'}/><Metric label="TRAIN WINDOWS" value={model.splits?.train??'—'}/><Metric label="VALIDATION WINDOWS" value={model.splits?.validation??'—'}/><Metric label="TEST WINDOWS" value={model.splits?.test??'—'}/><Metric label="TEST MAE" value={number(model.test_mae,4)}/><Metric label="TEST RMSE" value={number(model.test_rmse,4)}/></div>{model.error&&<p role="alert">{model.error}</p>}</article>)}</div></>}
      {tab==='gates'&&<>
      {/* <p>These scores check the four binary truth-table cases. They are not held-out dataset accuracy and cannot be compared with image or temperature results.</p> */}
      <div className="comparison-grid">{data.gates.map(model=><article className="comparison-card" key={model.model}><h2>{model.model}</h2><p>{model.strategy}</p><div className="comparison-values"><Metric label="TRUTH-TABLE CASES" value={model.cases}/><Metric label="CORRECT OUTPUTS" value={model.correct}/><Metric label="TRUTH-TABLE ACCURACY" value={percent(model.accuracy)}/><Metric label="TRUTH-TABLE ERRORS" value={model.cases-model.correct}/><Metric label="PERCEPTRON TRAINING EPOCHS" value={model.model==='XOR'?'Not trained':model.epochs_completed}/></div></article>)}</div></>}
    </>}
  </>;
}
