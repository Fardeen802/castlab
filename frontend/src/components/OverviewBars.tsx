type Epoch={loss:number;accuracy:number;validation_accuracy:number;validation_loss?:number};
export default function OverviewBars({epoch,evaluation}:{epoch?:Epoch;evaluation?:{accuracy:number;loss:number;images:number}}) {
  if(!epoch)return null;
  const panels=[{title:'Accuracy comparison',percentage:true,rows:[{name:'Training',value:epoch.accuracy,color:'#2563eb'},{name:'Validation',value:epoch.validation_accuracy,color:'#16a36a'},{name:'Test folder',value:evaluation?.accuracy,color:'#8053d6'}]},
    {title:'Loss comparison',percentage:false,rows:[{name:'Training',value:epoch.loss,color:'#2563eb'},{name:'Validation',value:epoch.validation_loss??evaluation?.loss,color:'#16a36a'},{name:'Test folder',value:evaluation?.loss,color:'#8053d6'}]}];
  return <div className="overview-bars">{panels.map(panel=>{const max=panel.percentage?1:Math.max(...panel.rows.map(row=>row.value??0),.01);return <div className="overview-bar-card" key={panel.title}><h3>{panel.title}</h3>{panel.rows.map(row=><div className="overview-bar-row" key={row.name}><span>{row.name}</span><div><i style={{width:`${(row.value??0)/max*100}%`,background:row.color}}/></div><strong>{row.value===undefined?'Not recorded':panel.percentage?`${(row.value*100).toFixed(2)}%`:row.value.toFixed(4)}</strong></div>)}</div>;})}</div>;
}
