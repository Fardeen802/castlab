import { useEffect, useState } from 'react';
type Casting = { total: number; source: string; note: string; counts: { split: string; class_key: string; label: string; count: number }[]; samples: { split: string; class_key: string; index: number; filename: string; width: number; height: number; url: string }[] };
type Temperature = { source: string; note: string; rows: number; valid_rows: number; start: string; end: string; statistics: Record<string, number>; quality: { missing_fields_rows: number; invalid_dates: number; invalid_temperatures: number; duplicate_dates: number; missing_days: number; gaps: { start: string; end: string; days: number }[] }; monthly: { date: string; mean: number; count: number }[]; yearly: { label: string; value: number }[]; seasonal: { label: string; value: number }[]; histogram: { label: string; value: number }[]; preview: { date: string; temperature: number }[] };
function Bars({ rows, title }: { rows: { label: string; value: number }[]; title: string }) {
  const max = Math.max(...rows.map(row => row.value), 1);
  return <div className="explore-bars" role="img" aria-label={`${title}: ${rows.map(row => `${row.label} ${row.value.toFixed(1)}`).join(', ')}`}>{rows.map(row => <div className="explore-bar" key={row.label}><span>{row.label}</span><div><i style={{ width: `${Math.max(0,row.value)/max*100}%` }}/></div><strong>{Number.isInteger(row.value) ? row.value.toLocaleString() : row.value.toFixed(2)}</strong></div>)}</div>;
}
export default function Exploration() {
  const [dataset, setDataset] = useState<'casting' | 'temperature' | 'news'>('casting');
  const [news,setNews] = useState<{total:number;usable:number;examples:{headline:string;article:string}[]} | null>(null);
  const [casting, setCasting] = useState<Casting | null>(null);
  const [temperature, setTemperature] = useState<Temperature | null>(null);
  const [split, setSplit] = useState('train');
  const [classKey, setClassKey] = useState('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [revision] = useState(0);
  const [loaded, setLoaded] = useState('');
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    void fetch(dataset === 'news' ? '/api/news/gpt2' : `/api/exploration?dataset=${dataset}`, { signal: controller.signal }).then(async response => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not explore dataset');
      if (!controller.signal.aborted) {
        if (dataset === 'casting') setCasting(data); else if (dataset === 'news') setNews(data); else setTemperature(data);
        setLoaded(`${dataset}-${revision}`); setError('');
      }
    }).catch(e => { if (!controller.signal.aborted) { setError(e instanceof Error ? e.message : 'Backend unavailable'); setLoaded(`${dataset}-${revision}`); } });
    return () => controller.abort();
  }, [dataset, revision]);
  const loading = loaded !== `${dataset}-${revision}`;
  const preview = temperature?.preview.filter(row => `${row.date} ${row.temperature}`.includes(search.trim())) ?? [];
  const pageCount = Math.max(1,Math.ceil(preview.length/15));
  const safePage = Math.min(page,pageCount-1);
  const monthly = temperature?.monthly ?? [];
  const low = Math.min(...monthly.map(row => row.mean));
  const high = Math.max(...monthly.map(row => row.mean));
  return <>
    <section className="page-heading"><div>
      {/* <p className="eyebrow">UNDERSTAND YOUR DATA</p> */}
      <h1>Dataset exploration</h1>
    {/* <p>Inspect the local data before training a model.</p> */}
    </div>
    {/* <button className="primary" disabled={loading} onClick={() => setRevision(r => r+1)}>Refresh data</button> */}
    </section>
    <div className="model-tabs">{(['casting','temperature','news'] as const).map(value => <button key={value} aria-pressed={dataset===value} className={dataset===value?'chosen':''} onClick={() => {setDataset(value);setError('');}}>{({casting:'Casting images',temperature:'Temperature',news:'News Summary'})[value]}</button>)}</div>
    {error && <div className="error" role="alert">{error}</div>}
    {dataset==='news' && !loading && !error && news && <section className="results">
      <h2>News Summary</h2><p>{news.total.toLocaleString()} rows · {news.usable.toLocaleString()} with both headline and article</p>
      {news.examples.map((r,i)=><details key={i} style={{padding:'12px 0'}}><summary style={{cursor:'pointer'}}>{r.headline}</summary><p>{r.article}</p></details>)}
    </section>}
    {loading ? <p role="status">Reading dataset…</p> : !error && (dataset==='casting' && casting ? <>
      <section className="results"><h2>Casting dataset</h2><p>{casting.source}</p><div className="metrics"><div><small>TOTAL IMAGES</small><strong>{casting.total.toLocaleString()}</strong></div><div><small>TRAIN FOLDER</small><strong>{casting.counts.filter(r=>r.split==='train').reduce((n,r)=>n+r.count,0).toLocaleString()}</strong></div><div><small>VALIDATION / TEST FOLDER</small><strong>{casting.counts.filter(r=>r.split==='test').reduce((n,r)=>n+r.count,0).toLocaleString()}</strong></div></div><p>Each training run samples 1,000 images: 500 defective and 500 OK. The counts below describe the full folders.</p></section>
      <section className="results"><h2>Class distribution</h2><Bars title="Images by class and folder" rows={casting.counts.map(r=>({label:`${r.split} · ${r.label}`,value:r.count}))}/><table><thead><tr><th>Folder</th><th>Class</th><th>Images</th><th>Share within folder</th></tr></thead><tbody>{casting.counts.map(r=><tr key={`${r.split}${r.class_key}`}><td>{r.split}</td><td>{r.label}</td><td>{r.count.toLocaleString()}</td><td>{(r.count/Math.max(1,casting.counts.filter(c=>c.split===r.split).reduce((n,c)=>n+c.count,0))*100).toFixed(1)}%</td></tr>)}</tbody></table></section>
      <section className="results"><h2>Sample images</h2><div className="explore-controls"><label>Folder<select value={split} onChange={e=>setSplit(e.target.value)}><option value="train">Train</option><option value="test">Test / validation</option></select></label><label>Class<select value={classKey} onChange={e=>setClassKey(e.target.value)}><option value="all">All classes</option><option value="def_front">Defective</option><option value="ok_front">OK</option></select></label></div><div className="explore-gallery">{casting.samples.filter(s=>s.split===split&&(classKey==='all'||s.class_key===classKey)).map(sample=><figure key={sample.url}><img src={sample.url} alt={`${sample.class_key==='def_front'?'Defective':'OK'} casting sample`} loading="lazy"/><figcaption><strong>{sample.class_key==='def_front'?'Defective':'OK'}</strong><span>{sample.filename}</span><span>Original: {sample.width} × {sample.height}px</span></figcaption></figure>)}</div><p>{casting.note}</p></section>
    </> : dataset==='temperature' && temperature ? <>
      <section className="results"><h2>{temperature.source}</h2><p>{temperature.start} to {temperature.end}</p><div className="metrics"><div><small>CSV ROWS</small><strong>{temperature.rows.toLocaleString()}</strong></div><div><small>VALID READINGS</small><strong>{temperature.valid_rows.toLocaleString()}</strong></div><div><small>MISSING DAYS</small><strong>{temperature.quality.missing_days}</strong></div></div><p>{temperature.note}</p><div className="explore-stats">{Object.entries(temperature.statistics).map(([label,value])=><div key={label}><small>{label.toUpperCase()}</small><strong>{value.toFixed(2)}</strong></div>)}</div></section>
      <section className="results"><h2>Temperature over time · monthly mean</h2><svg className="temperature-chart" viewBox="0 0 660 235" role="img" aria-label={`Monthly mean temperature from ${temperature.start} to ${temperature.end}`}>
        {[0,.5,1].map(t=><g key={t}><line x1="48" y1={190-t*160} x2="640" y2={190-t*160} stroke="#e8ecf3"/><text x="42" y={194-t*160} textAnchor="end">{(low+t*(high-low)).toFixed(1)}</text></g>)}<polyline fill="none" stroke="#6c59d2" strokeWidth="2" points={monthly.map((r,i)=>`${48+i*592/Math.max(1,monthly.length-1)},${190-(r.mean-low)/(high-low||1)*160}`).join(' ')}/><text x="48" y="218">{monthly[0]?.date}</text><text x="640" y="218" textAnchor="end">{monthly.at(-1)?.date}</text>
      </svg></section>
      <section className="results"><h2>Temperature distribution</h2><p>Number of readings in each temperature range.</p><Bars rows={temperature.histogram} title="Temperature histogram"/></section>



      <section className="results"><h2>Browse readings</h2>
      <label className="explore-search">Search date or temperature<input type="search" value={search} placeholder="e.g. 1990-12" onChange={e=>{setSearch(e.target.value);setPage(0);}}/>
      </label><table><thead><tr><th>Date</th><th>Temperature</th></tr></thead><tbody>{preview.slice(safePage*15,safePage*15+15).map((r,i)=><tr key={`${r.date}-${i}`}><td>{r.date}</td><td>{r.temperature}</td></tr>)}</tbody></table><div className="explore-controls"><button className="primary" disabled={safePage===0} onClick={()=>setPage(safePage-1)}>Previous</button><span>Page {safePage+1} / {pageCount}</span><button className="primary" disabled={safePage+1>=pageCount} onClick={()=>setPage(safePage+1)}>Next</button></div></section>
    </> : null)}
  </>;
}
