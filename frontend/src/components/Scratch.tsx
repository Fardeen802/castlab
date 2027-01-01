import { useEffect, useState } from 'react';
import { Chart } from './Temperature';

type Step = {step:number; loss:number; validation:number};
type Report = {
  status:string; history:Step[]; steps:number; elapsed:number; error?:string;
  train_articles?:number; val_articles?:number; vocabulary?:number; parameters?:number; train_chars?:number; val_chars?:number;
};

async function request(path:string, body?:object) {
  const response = await fetch('/api/scratch'+path, body ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  } : {});
  const data=await response.json();
  if (!response.ok) throw Error(data.detail || 'Request failed');
  return data;
}

export default function Scratch() {
  const [run,setRun]=useState<Report>({status:'idle',history:[],steps:1000,elapsed:0});
  const [prompt,setPrompt]=useState('The government announced ');
  const [length,setLength]=useState(300);
  const [output,setOutput]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const training=run.status==='training';
  const ready=run.status==='completed';
  const last=run.history.at(-1);

  useEffect(()=>{
    if (busy) return;
    let active=true;
    let timer:number;
    async function refresh(){
      try {
        const data=await request('');
        if (active) setRun(data);
      } catch(e) { if(active) setError(String(e)); }
      if(active) timer=window.setTimeout(refresh,training ? 450 : 3000);
    }
    void refresh();
    return ()=>{active=false;window.clearTimeout(timer);};
  },[busy,training]);

  async function action(train:boolean){
    setBusy(true); setError(''); setOutput('');
    try {
      if(train) setRun(await request('/train',{}));
      else setOutput((await request('/generate',{text:prompt,length})).text);
    } catch(e){ setError(String(e)); }
    finally {setBusy(false);}
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">NEWS SUMMARY · DATASET 02</span>
      <h1>Transformer from Scratch</h1>
      <p>Predict the next character in news headlines and articles using masked self-attention.</p>
    </div></div>
    {(error || run.error) && <div role="alert" className="error">{error || run.error}</div>}
    <section className="model-card">
      <div className="section-title"><h2>Character language model</h2><span className="badge">{run.status}</span></div>
      <div className="architecture"><span>64-dimensional embeddings</span><span>2 decoder blocks</span><span>4 heads per block</span><span>64-character context</span></div>
      <div className="stats">
        <div><small>TRAINING STEPS</small><strong>{run.steps.toLocaleString()}</strong></div>
        <div><small>BATCH SIZE</small><strong>16</strong></div>
        <div><small>LEARNING RATE</small><strong>0.001</strong><span>AdamW</span></div>
        <div><small>DATA SPLIT</small><strong>90 / 10</strong><span>Split by article</span></div>
      </div>

      <div className="train-bar"><button className="primary" disabled={busy || training} onClick={()=>action(true)}>
        {training ? 'Training…' : ready ? 'Retrain' : 'Train'}</button></div>
      {(training || last) && <><div className="progress-label" role="status"><span>Step {last?.step ?? 0} of {run.steps}</span><span>{run.elapsed}s elapsed</span></div>
        <progress max={run.steps} value={last?.step ?? 0} aria-label="Training progress"/></>}
    </section>
    {ready && <section className="model-card"><h2>Generate text</h2>
      <p>Enter a news prompt. Generated text is fictional and may be incomplete.</p>
      <textarea aria-label="Starting passage" value={prompt} maxLength={256} disabled={busy} rows={3}
        style={{width:'100%',padding:12,boxSizing:'border-box'}} onChange={e=>{setPrompt(e.target.value);setOutput('');}}/>
      <div style={{display:'flex',gap:16,alignItems:'center',flexWrap:'wrap',marginTop:12}}>
        <label>New characters <select disabled={busy} value={length} onChange={e=>setLength(Number(e.target.value))}>
          {[100,300,500].map(n=><option key={n}>{n}</option>)}</select></label>
        <button className="primary" disabled={!prompt || busy} onClick={()=>action(false)}>Generate text</button>
      </div>
      {output && <pre aria-live="polite" style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere',lineHeight:1.6}}>{output}</pre>}
    </section>}
    {last && <section className="results"><h2>Training and validation loss</h2>
      <p>Cross-entropy on the current training batch and a fixed validation batch. Lower is better.</p>
      <Chart unit="Step" labels={run.history.map(h=>String(h.step))} series={[
        {name:'Training',values:run.history.map(h=>h.loss),color:'#6754cf'},
        {name:'Validation',values:run.history.map(h=>h.validation),color:'#15977e'}]}/>
      <div className="table-wrap"><table><thead><tr><th>Step</th><th>Training loss</th><th>Validation loss</th></tr></thead>
        <tbody>{[...run.history].reverse().map(h=><tr key={h.step}><td>{h.step}</td><td>{h.loss.toFixed(4)}</td><td>{h.validation.toFixed(4)}</td></tr>)}</tbody></table></div>
    </section>}
  </>;
}
