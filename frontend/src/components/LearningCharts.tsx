type Epoch={epoch:number;loss:number;accuracy:number;validation_accuracy:number;validation_loss?:number};
export default function LearningCharts({history}:{history:Epoch[]}) {
  if(history.length===0)return null;
  return <div className="learning-charts">{['accuracy','loss'].map(kind=>{
    const series=kind==='accuracy'?[{name:'Training',color:'#2563eb',values:history.map(h=>h.accuracy*100)},{name:'Validation',color:'#16a36a',values:history.map(h=>h.validation_accuracy*100)}]:[{name:'Training loss',color:'#8053d6',values:history.map(h=>h.loss)},...(history.every(h=>h.validation_loss!==undefined)?[{name:'Validation loss',color:'#16a36a',values:history.map(h=>h.validation_loss!)}]:[])];
    const max=kind==='accuracy'?100:Math.max(...series.flatMap(s=>s.values),.01)*1.15;
    return <section className="results" key={kind}><h2>{kind==='accuracy'?'Accuracy by epoch':'Loss by epoch'}</h2><div className="chart-legend">{series.map(s=><span key={s.name} style={{color:s.color}}>● {s.name}</span>)}</div><svg viewBox="0 0 480 215" role="img" aria-label={`${kind} across ${history.length} epochs`}>
      {[0,.5,1].map(t=><g key={t}><line x1="44" y1={170-t*140} x2="460" y2={170-t*140} stroke="#e8edf4"/><text x="36" y={174-t*140} textAnchor="end">{(t*max).toFixed(kind==='accuracy'?0:2)}{kind==='accuracy'?'%':''}</text></g>)}
      {series.map(s=><polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2.5" points={s.values.map((v,i)=>`${44+i*416/Math.max(1,history.length-1)},${170-v/max*140}`).join(' ')}/>)}<text x="44" y="197">Epoch 1</text><text x="460" y="197" textAnchor="end">Epoch {history.at(-1)?.epoch}</text>
    </svg></section>;
  })}</div>;
}
