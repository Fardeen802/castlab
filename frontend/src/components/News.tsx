import { useEffect, useState } from 'react';

import { Chart } from './Temperature';
type Row = {
  text: string; words: string[]; tags: string[]; tokens: string[];
  ids: number[]; mask: number[]; labels: number[];
};
type Report = {
  running: boolean; stage?:number; error?: string; names?: string[]; rows?: Row[];
  predictions?: Record<number, string[]>;
  history?: {epoch:number; loss:number; validation:number; agreement:number; f1:number}[];
};

export default function News() {
  const [report, setReport] = useState<Report>({running:false});
  const [error, setError] = useState('');
  const [index, select] = useState(0);
  const [pending, setPending] = useState(false);
  useEffect(() => {
    let active = true;
    async function refresh() {
      try {
        const response = await fetch('/api/news');
        if (!response.ok) throw Error('Unable to load NLP results. Restart the backend.');
        const data = await response.json();
        if (active) setReport(data);
      } catch (e) { if (active) setError(String(e)); }
    }
    void refresh();
    const timer = setInterval(refresh, 1200);
    return () => { active = false; clearInterval(timer); };
  }, []);
  async function train() {
    setPending(true);
    setError('');
    try {
      const response = await fetch('/api/news', {method:'POST'});
      if (!response.ok) throw Error((await response.json()).detail);
      select(0); setReport({running:true});
    } catch (e) { setError(String(e)); }
    finally { setPending(false); }
  }
  const row = report.rows?.[index];
  const validation = Object.keys(report.predictions ?? {});
  const predicted = report.predictions?.[index];
  return <>
    <div className="page-heading"><div><span className="eyebrow">NEWS SUMMARY · DATASET 02</span>
      <h1>Named entity recognition</h1>
      <p>Tag 120 headlines, align their tokens and train BERT in one run.</p>
    </div>
    <button className="primary" disabled={pending || report.running} onClick={train}>
      {pending || report.running ? 'Training…' : report.history ? 'Retrain' : 'Train'}
    </button></div>
    <p role="status">{report.running
      ? report.stage===20 ? 'Step 3 of 3 · Fine-tuning BERT' : report.stage===19 ? 'Step 2 of 3 · Aligning tokens' : 'Step 1 of 3 · Tagging headlines'
      : report.stage===21 ? 'Training complete' : ''}</p>
    {(error || report.error) && <div className="error" role="alert">{error || report.error}</div>}
    <section className="model-card">
      <h2>19 · Headline and BIO tags</h2>
      <p>News Summary has no human entity labels. dslim/bert-base-NER generates the tags.
        B starts an entity, I continues it and O marks other words.</p>
      {row && <><select aria-label="Headline" style={{width:'100%',padding:10}} value={index}
        onChange={e => select(Number(e.target.value))}>
        {report.rows?.map((r,i) => <option key={i} value={i}>{i+1}. {r.text}</option>)}
      </select>
      <div className="architecture">{row.words.map((word,i) =>
        <span key={i} style={{fontSize:14, color: row.tags[i]==='O' ? 'inherit' : '#6651cb'}}>
          {word}<br/><small>{row.tags[i]}</small></span>)}</div>
      {(['B','I','O']).map(tag => <span key={tag} style={{marginRight:20}}>{tag} · {row.tags.filter(t=>t.startsWith(tag)).length}</span>)}
      </>}
    </section>
    {!row?.mask && <section className="model-card"><h2>20 · WordPiece alignment</h2><p>Match each word’s BIO tag to its first token.</p></section>}
    {row?.mask && <section className="model-card">
      <h2>20 · WordPiece alignment</h2>
      <p>{row.mask.filter(Boolean).length} active tokens out of {row.ids.length}. The loss skips special tokens, continuation pieces and padding (−100).</p>
      <div className="table-wrap"><table><thead><tr><th>Token</th><th>ID</th><th>Attention mask</th><th>Label ID</th><th>BIO</th></tr></thead>
        <tbody>{row.tokens.map((token,i) => <tr key={i}><td>{token}</td><td>{row.ids[i]}</td><td>{row.mask[i]}</td>
          <td>{row.labels[i]}</td><td>{report.names?.[row.labels[i]] ?? '—'}</td></tr>)}</tbody></table></div>
    </section>}
    <section className="model-card"><h2>21 · BERT fine-tuning</h2>
      <p>96 training headlines · 24 validation headlines · 5 epochs · batch size 8</p>
      <p>Agreement and entity token F1 measure how closely BERT matches the generated labels. They cannot establish accuracy against human annotations.</p>
      {(report.stage===20 || report.history) && <><div className="progress-label">Epoch {report.history?.length ?? 0} of 5</div><progress max={5} value={report.history?.length ?? 0}/></>}
      {report.history && <Chart series={[{name:'Training loss',values:report.history.map(h=>h.loss),color:'#6754cf'},{name:'Validation loss',values:report.history.map(h=>h.validation),color:'#15977e'}]} labels={report.history.map(h=>String(h.epoch))} unit="Epoch"/>}
      {report.history && <div className="table-scroll"><table><thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Agreement</th><th>Entity F1</th></tr></thead>
        <tbody>{report.history.map(h => <tr key={h.epoch}><td>{h.epoch}</td><td>{h.loss.toFixed(4)}</td><td>{h.validation.toFixed(4)}</td>
          <td>{(100*h.agreement).toFixed(1)}%</td><td>{h.f1.toFixed(3)}</td></tr>)}</tbody></table></div>}
      {validation.length > 0 && <><p>Compare validation predictions</p>
        <select style={{width:'100%',padding:10}} aria-label="Validation headline" value={predicted ? index : ''}
          onChange={e=>select(Number(e.target.value))}><option disabled value="">Select a validation headline</option>
          {validation.map(k=><option key={k} value={k}>{report.rows?.[Number(k)].text}</option>)}</select></>}
      {predicted && row && <table><thead><tr><th>Word</th><th>Generated</th><th>Predicted</th></tr></thead>
        <tbody>{predicted.map((tag,i)=><tr key={i}><td>{row.words[i]}</td><td>{row.tags[i]}</td><td>{tag}</td></tr>)}</tbody></table>}
    </section>
  </>;
}
