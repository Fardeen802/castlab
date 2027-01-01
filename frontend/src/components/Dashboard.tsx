import { useEffect, useState } from 'react';
import type { View } from '../navigation';
import { modelNames } from '../navigation';
type Summary = { images: { model: string; status: string; training_images: number; validation_images: number; train_accuracy: number | null; validation_accuracy: number | null; train_error_rate: number | null; validation_error_rate: number | null }[]; temperature: { dataset_rows?: number }[] };
type Dataset = { available_train: number; validation_images: number };
const links: { view: View; icon: string; title: string; text: string; color: string }[] = [
  {view:'Exploration',icon:'▤',title:'Data Exploration',text:'Inspect casting images, temperature readings and news articles.',color:'blue'},
  {view:'AND',icon:'⋈',title:'Basic Models',text:'Train AND, OR and XOR gates and explore their decision boundaries.',color:'purple'},
  {view:'ANN',icon:'▷',title:'CNN Models',text:'Train casting classifiers and review their validation results.',color:'blue'},
  {view:'SimpleRNN',icon:'≋',title:'Sequential Models',text:'Forecast the next day’s temperature with Simple RNN, LSTM and GRU.',color:'green'},
  {view:'Scratch',icon:'◇',title:'Transformers',text:'Generate news text or classify casting images with a Vision Transformer.',color:'purple'},
  {view:'News NER',icon:'Aa',title:'NLP Models',text:'Explore BIO tagging, token alignment and BERT training in Skills 19–21.',color:'green'},
  {view:'Testing',icon:'⌕',title:'Prediction',text:'Upload a casting image to check for defects with a trained model.',color:'green'},
  {view:'GPT-2',icon:'Aa',title:'Summarisation NLP',text:'Train a sentence ranker and summarise a news article with GPT-2.',color:'blue'},
];
export default function Dashboard({ onSelect }: { onSelect: (view: View) => void }) {
  const [summary,setSummary]=useState<Summary|null>(null);
  const [dataset,setDataset]=useState<Dataset|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{
    const controller=new AbortController();
    async function load() {
      try {
        const responses=await Promise.all(['/api/metrics','/api/dataset'].map(url=>fetch(url,{signal:controller.signal})));
        if(responses.some(r=>!r.ok)) throw new Error('Could not load project statistics. Check the backend is running.');
        const [metrics,data]=await Promise.all(responses.map(r=>r.json()));
        if(!controller.signal.aborted){setSummary(metrics);setDataset(data);}
      }catch(e){if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Backend unavailable');}
    }
    void load();return()=>controller.abort();
  },[]);
  const best=summary?.images.filter(m=>m.status==='completed'&&m.validation_accuracy!==null).sort((a,b)=>(b.validation_accuracy??0)-(a.validation_accuracy??0))[0];
  const stats=[{icon:'▤',label:'Total casting images',value:dataset?(dataset.available_train+dataset.validation_images).toLocaleString():'—',detail:'Across training and validation folders',color:'blue'},{icon:'▦',label:'Images per training run',value:dataset?'1,000':'—',detail:'500 defective + 500 OK images',color:'green'},{icon:'▥',label:'Validation images',value:dataset?.validation_images.toLocaleString()??'—',detail:'Separate casting evaluation folder',color:'purple'},{icon:'≋',label:'Temperature readings',value:summary?.temperature.find(m=>m.dataset_rows)?.dataset_rows?.toLocaleString()??'—',detail:'14 observed days predict the next day',color:'orange'}];
  return <>
    <div className="section-heading"><h2>Project overview</h2><p>Explore the data, understand the models and put your trained networks to work.</p></div>
    <section className="project-hero"><div className="project-hero-copy"><span className="hero-kicker">DEEP LEARNING PROJECT</span><h2>Casting quality inspection<br/>using deep learning</h2><p>A workspace for identifying casting defects, forecasting daily temperatures and exploring how neural networks learn.</p><div className="hero-actions"><button onClick={()=>onSelect('Testing')}>Test an image</button><button onClick={()=>onSelect('Exploration')}>Explore datasets</button></div></div><div className="hero-network" aria-hidden="true"><svg viewBox="0 0 260 200"><g stroke="currentColor" opacity=".4">{[45,100,155].flatMap(y=>[35,78,122,165].map(z=><line key={`${y}-${z}`} x1="35" y1={y} x2="130" y2={z}/>))}{[35,78,122,165].map(y=><line key={y} x1="130" y1={y} x2="225" y2="100"/>)}</g>{[45,100,155].map(y=><circle key={`a${y}`} cx="35" cy={y} r="9"/>)}{[35,78,122,165].map(y=><circle key={`b${y}`} cx="130" cy={y} r="9"/>)}<circle cx="225" cy="100" r="13"/></svg><span>DATA → FEATURES → PREDICTION</span></div></section>
    {error&&<div className="error" role="alert">{error}</div>}
    <div className="dashboard-stats">{stats.map(stat=><div className="dashboard-stat" key={stat.label}><span className={`tile-icon ${stat.color}`} aria-hidden="true">{stat.icon}</span><span>{stat.label}</span><strong>{stat.value}</strong><small>{stat.detail}</small></div>)}</div>
    <div className="section-heading"><h2>Project sections</h2><p>One workflow, from understanding the dataset to making a prediction.</p></div>
    <div className="quick-links-grid">{links.map(link=><button className="quick-link-card" key={link.view} onClick={()=>onSelect(link.view)}><span className={`tile-icon ${link.color}`} aria-hidden="true">{link.icon}</span><h3>{link.title}</h3><p>{link.text}</p><span className="quick-link-action">Open {link.title}</span></button>)}</div>
    <section className="dashboard-highlight"><div><span className="eyebrow">HIGHEST RECORDED VALIDATION SCORE</span><h2>{best?modelNames[best.model]: 'Model results'}</h2><p>Recorded casting validation results. Runs can use different samples and seeds.</p></div><div><small>Validation accuracy</small><strong>{best?`${((best.validation_accuracy??0)*100).toFixed(2)}%`:'—'}</strong></div></section>
    

  </>;
}
