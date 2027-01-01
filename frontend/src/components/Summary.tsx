import { useEffect, useState } from 'react';

import { Chart } from './Temperature';
type Epoch = {epoch:number; loss:number; validation:number; train_score:number; val_score:number};
type Report = {status:string; history:Epoch[]; elapsed:number; error?:string; processed?:number; total?:number};
type Example = {article:string; headline:string};
const endpoint = '/api/news/gpt2';

export default function Summary() {
  const [report,setReport] = useState<Report>({status:'idle',history:[],elapsed:0});
  const training = report.status==='training';
  const trained = report.status==='completed';
  const history = report.history;
  const last = history.at(-1);
  const [rows, setRows] = useState<Example[]>([]);
  const [index, setIndex] = useState(-1);
  const [text, setText] = useState('');
  const [summary, setSummary] = useState('');
  const [headline, setHeadline] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  function load(row:Example, i:number) {
    setIndex(i); setText(row.article); setSummary(''); setHeadline(''); setError('');
  }
  useEffect(() => {
    let active = true;
    fetch(endpoint).then(async r => {
      const data = await r.json();
      if (!r.ok) throw Error(data.detail);
      if (active) { setRows(data.examples); }
    }).catch(e => { if (active) setError(String(e)); });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    let active=true;
    let timer:number;
    async function refresh() {
      try {
        const r=await fetch(endpoint+'/training');
        if (!r.ok) throw Error('Cannot read training progress');
        const data=await r.json();
        if (active) setReport(data);
      } catch(e) { if(active) setError(String(e)); }
      if (active) timer=window.setTimeout(refresh,training ? 600 : 3000);
    }
    void refresh();
    return ()=>{active=false;window.clearTimeout(timer);};
  },[training]);
  async function run(mode:'train'|'summary'|'headline') {
    if (mode === 'train') { setSummary(''); }
    if (mode === 'summary') setSummary('');
    setHeadline('');
    setBusy(mode); setError('');
    try {
      const r = await fetch(endpoint, {method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({mode,text:mode==='train' ? 'train' : mode==='headline' ? summary || text : text})});
      const data = await r.json();
      if (!r.ok) throw Error(data.detail);
      if (mode==='train') setReport({status:'training',history:[],elapsed:0});
      else if (mode==='summary') { setSummary(data.text); setHeadline(''); }
      else setHeadline(data.text || 'No headline generated.');
    } catch(e) { setError(String(e)); }
    finally { setBusy(''); }
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">NEWS SUMMARY · GPT-2</span>
      <h1>News summarization</h1>
      <p>Choose a news article </p></div></div>
    {(error || report.error) && <div role="alert" className="error">{error || report.error}</div>}
    <section className="model-card">
      <div className="section-title"><h2>GPT-2 sentence ranker</h2><span className="badge">{report.status}</span></div>
      <p> GPT-2 · Adam · 32 sentences per batch</p>
      <div className="stats">
        <div><small>TRAINING ARTICLES</small><strong>96</strong></div>
        <div><small>VALIDATION ARTICLES</small><strong>24</strong></div>
        <div><small>EPOCHS</small><strong>30</strong></div>
        <div><small>LEARNING RATE</small><strong>0.0002</strong></div>
      </div>
      <div className="train-bar">
        <button className="primary" disabled={!!busy || training} onClick={()=>run('train')}>{training ? 'Training…' : trained ? 'Retrain' : 'Train'}</button>

      </div>
      {(training || last) && <>
        <div className="progress-label" role="status"><span>Epoch {last?.epoch ?? 0} of 30</span><span>{report.elapsed}s elapsed</span></div>
        <progress aria-label="Completed epochs" max={30} value={last?.epoch ?? 0}/>
        {training && !last && <p>Preparing GPT-2 embeddings {report.total ? '· '+report.processed+' / '+report.total+' sentences' : '…'}</p>}
      </>}
      {last && <div className="metrics overview-metrics">
        <div><small>TRAIN LOSS</small><strong>{last.loss.toFixed(5)}</strong></div>
        <div><small>VALIDATION LOSS</small><strong>{last.validation.toFixed(5)}</strong></div>
        <div><small>TRAIN ROUGE-1</small><strong>{last.train_score.toFixed(3)}</strong></div>
        <div><small>VALIDATION ROUGE-1</small><strong>{last.val_score.toFixed(3)}</strong></div>
      </div>}
    </section>
    <section className="model-card">
      <h2>Source article</h2>
      <select aria-label="Example article" disabled={!!busy} value={index}
        style={{width:'100%',margin:'16px 0',padding:10}}
        onChange={e=>{const i=Number(e.target.value); if(i<0){ setIndex(-1);setText('');setSummary('');setHeadline(''); }
          else load(rows[i],i);}}>
        <option value={-1}>Custom article</option>
        {rows.map((r,i)=><option key={i} value={i}>{i+1}. {r.headline}</option>)}
      </select>
      <textarea aria-label="Article text" placeholder="Paste your article here" disabled={!!busy}
        style={{width:'100%',boxSizing:'border-box',padding:14,lineHeight:1.6,resize:'vertical',border:'1px solid #ccd3e0',borderRadius:8}}
        rows={8} maxLength={30000} value={text} onChange={e=>{setIndex(-1);setText(e.target.value);setSummary('');setHeadline('');}}/>
      <p> Ranks up to eight sentences of five or more words.</p>
      <div style={{display:'flex',gap:10,flexWrap:'wrap'}}>
        <button className="primary" disabled={!trained || !!busy || !text.trim()} onClick={()=>run('summary')}>Summarise</button>
        <button className="primary" disabled={!trained || !!busy || !summary} onClick={()=>run('headline')}>Draft headline</button>
        {busy && <p role="status">Running GPT-2 locally…</p>}
      </div>
    </section>
    {headline && <section className="model-card"><h2>{headline}</h2><p>Generated draft · Check names and facts against the article.</p></section>}
    {summary && <section className="model-card" aria-live="polite">
      <h2>Summary</h2><p style={{fontSize:16}}>{summary}</p>
    </section>}
    {last && <section className="results">
      <h2>Training and validation</h2>
      <p>Lower mean squared error indicates closer sentence scores. Higher ROUGE-1 F1 indicates greater word overlap with the reference summary.</p>
      <div className="comparison-grid">
        {(['loss','score'] as const).map(metric=><div key={metric} style={{minWidth:0}}>
          <h3>{metric==='loss' ? 'Mean squared error' : 'ROUGE-1 F1'}</h3>
          <Chart unit="Epoch" labels={history.map(h=>String(h.epoch))} series={[
            {name:'Training',color:'#6754cf',values:history.map(h=>metric==='loss'?h.loss:h.train_score)},
            {name:'Validation',color:'#15977e',values:history.map(h=>metric==='loss'?h.validation:h.val_score)}
          ]}/>
        </div>)}
      </div>
      <div className="table-wrap"><table><thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Train ROUGE-1</th><th>Validation ROUGE-1</th></tr></thead>
        <tbody>{[...history].reverse().map(h=><tr key={h.epoch}><td>{h.epoch}</td><td>{h.loss.toFixed(5)}</td><td>{h.validation.toFixed(5)}</td><td>{h.train_score.toFixed(3)}</td><td>{h.val_score.toFixed(3)}</td></tr>)}</tbody>
      </table></div>
    </section>}
  </>;
}
