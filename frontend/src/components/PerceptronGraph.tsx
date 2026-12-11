import { useId } from 'react';
type Node = { id: string; label: string; value: number; layer: number; sum?: number; bias?: number; inclusive?: boolean };
type Boundary = { weights: number[]; bias: number; label: string };
export type GateVisuals = { nodes: Node[]; edges: { source: string; target: string; weight: number }[]; decision: { min: number; max: number; size: number; values: number[][]; boundaries: Boundary[] } };
function sumLabel(value: number) {
  return value !== 0 && Math.abs(value) < 1e-6 ? value.toExponential(2) : Number(value.toFixed(6)).toString();
}
type Row = { a: number; b: number; output: number };
function boundaryPoints(boundary: Boundary, low: number, high: number) {
  const [w1,w2] = boundary.weights;
  const candidates: number[][] = [];
  if (Math.abs(w2) > 1e-9) for (const x of [low,high]) candidates.push([x,(-boundary.bias-w1*x)/w2]);
  if (Math.abs(w1) > 1e-9) for (const y of [low,high]) candidates.push([(-boundary.bias-w2*y)/w1,y]);
  const inside = candidates.filter(([x,y]) => x >= low-1e-8 && x <= high+1e-8 && y >= low-1e-8 && y <= high+1e-8);
  return inside.filter((point,index) => inside.findIndex(other => Math.hypot(point[0]-other[0],point[1]-other[1]) < 1e-8) === index).slice(0,2);
}
export default function PerceptronGraph({ gate, data, rows, a, b }: { gate: string; data: GateVisuals; rows: Row[]; a: number; b: number }) {
  const marker = useId();
  const depth = Math.max(...data.nodes.map(node => node.layer));
  function position(node: Node) {
    const peers = data.nodes.filter(n => n.layer === node.layer);
    return { x: 100+node.layer*560/depth, y: peers.length === 1 ? 160 : 90+peers.indexOf(node)*150 };
  }
  const decision = data.decision;
  const scale = (v: number) => 65+(v-decision.min)/(decision.max-decision.min)*310;
  const scaleY = (v: number) => 345-(v-decision.min)/(decision.max-decision.min)*310;
  return <>
    <section className="results"><h2>{gate === 'XOR' ? 'Multilayer perceptron graph' : 'Perceptron graph'}</h2><p>Change the inputs above to see signals flow through the network. Connection labels are weights; each neuron shows its bias and weighted sum.</p>
      <svg className="perceptron-network" viewBox="0 0 770 345" role="img" aria-label={`${gate} network: ${data.nodes.map(n => `${n.label} outputs ${n.value}${n.sum === undefined ? '' : `, weighted sum ${n.sum}`}`).join('; ')}`}>
        <defs><marker id={marker} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#9aa3b6"/></marker></defs>
        {data.edges.map(edge => {
          const source = data.nodes.find(n => n.id === edge.source)!;
          const target = data.nodes.find(n => n.id === edge.target)!;
          const start = position(source), end = position(target);
          const length = Math.hypot(end.x-start.x,end.y-start.y);
          const dx = (end.x-start.x)/length, dy = (end.y-start.y)/length;
          const x1 = start.x+dx*37, y1=start.y+dy*37, x2=end.x-dx*42, y2=end.y-dy*42;
          // Separate crossing edge labels by placing them near their source.
          const tx=x1+(x2-x1)*.3, ty=y1+(y2-y1)*.3;
          return <g key={`${edge.source}-${edge.target}`}><line x1={x1} y1={y1} x2={x2} y2={y2} stroke={source.value ? '#7965d8' : '#ccd2df'} strokeWidth={source.value ? 3 : 2} markerEnd={`url(#${marker})`}/><rect x={tx-28} y={ty-12} width="56" height="22" rx="5" fill="white"/><text x={tx} y={ty+3} textAnchor="middle">w={Number(edge.weight.toFixed(3))}</text></g>;
        })}
        {data.nodes.map(node => {
          const {x,y}=position(node);
          return <g key={node.id}><text x={x} y={y-49} textAnchor="middle" className="neuron-label">{node.label}</text><circle cx={x} cy={y} r="35" fill={node.value ? '#6c59d2' : '#f0edf9'} stroke="#9e90df" strokeWidth="2"/><text x={x} y={y+8} textAnchor="middle" className={`neuron-value ${node.value ? 'firing' : ''}`}>{node.value}</text>{node.sum !== undefined && <><text x={x} y={y+57} textAnchor="middle">bias = {Number(node.bias?.toFixed(3))}</text><text x={x} y={y+76} textAnchor="middle">z = {sumLabel(node.sum)}</text><text x={x} y={y+95} textAnchor="middle">step: z {node.inclusive ? '≥' : '>'} 0</text></>}</g>;
        })}
      </svg>
      <div className="gate-formulas">{data.nodes.filter(n => n.sum !== undefined).map(node => <p key={node.id}><strong>{node.label}:</strong> z = {data.edges.filter(e => e.target === node.id).map(e => `${Number(e.weight.toFixed(3))} × ${data.nodes.find(n => n.id === e.source)?.value}`).join(' + ')} + ({Number(node.bias?.toFixed(3))}) = {sumLabel(node.sum!)} → output {node.value}</p>)}</div>
      <p>Weight and bias labels are rounded. Activations use full precision; very small weighted sums are shown in scientific notation.</p>
    </section>
    <section className="results"><h2>Decision boundary graph</h2><p>{gate === 'XOR' ? 'XOR cannot be separated by one straight line. Its OR and NAND hidden neurons create two boundaries; the output combines them.' : 'The line shows w₁ × A + w₂ × B + bias = 0. The coloured regions show the perceptron’s output.'}</p>
      <div className="decision-layout"><svg className="decision-graph" viewBox="0 0 440 405" role="img" aria-label={`${gate} decision regions with binary truth-table points; selected input ${a}, ${b}`}>
        {decision.values.flatMap((row,y) => row.map((value,x) => <rect key={`${x}-${y}`} x={65+x*310/decision.size} y={35+(decision.size-y-1)*310/decision.size} width={310/decision.size+.2} height={310/decision.size+.2} fill={value ? '#ded7fa' : '#eef3f5'}/>))}
        <rect x="65" y="35" width="310" height="310" fill="none" stroke="#c7cfdd"/>
        {decision.boundaries.map((boundary,index) => {
          const points=boundaryPoints(boundary,decision.min,decision.max);
          return points.length === 2 ? <line key={boundary.label} x1={scale(points[0][0])} y1={scaleY(points[0][1])} x2={scale(points[1][0])} y2={scaleY(points[1][1])} stroke={index ? '#dc8d40' : '#6c59d2'} strokeWidth="2" strokeDasharray={index ? '7 4' : undefined}/> : null;
        })}
        {[0,1].map(tick => <g key={tick}><text x={scale(tick)} y="365" textAnchor="middle">{tick}</text><text x="49" y={scaleY(tick)+4} textAnchor="end">{tick}</text></g>)}
        {rows.map(row => <g key={`${row.a}-${row.b}`}>{row.a === a && row.b === b && <circle cx={scale(row.a)} cy={scaleY(row.b)} r="16" fill="none" stroke="#e58b2d" strokeWidth="3"/>}<circle cx={scale(row.a)} cy={scaleY(row.b)} r="10" fill={row.output ? '#6c59d2' : '#657286'} stroke="white" strokeWidth="2"/><text x={scale(row.a)} y={scaleY(row.b)-22} textAnchor="middle">({row.a}, {row.b}) → {row.output}</text></g>)}
        <text x="220" y="392" textAnchor="middle">Input A</text><text x="17" y="190" transform="rotate(-90 17 190)" textAnchor="middle">Input B</text>
      </svg><div className="decision-key"><p><span className="legend-swatch output-zero"/> Output 0</p><p><span className="legend-swatch output-one"/> Output 1</p><p><span className="legend-swatch selected-point"/> Selected inputs</p>{decision.boundaries.map((boundary,i) => <p key={boundary.label} style={{color:i ? '#b76d27' : '#6c59d2'}}>{i ? '┄' : '━'} {boundary.label}</p>)}<p>Gate inputs are binary. The background extends the same weighted-sum rules to continuous values for illustration.</p></div></div>
    </section>
  </>;
}
