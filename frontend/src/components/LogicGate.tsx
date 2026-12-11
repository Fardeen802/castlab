import { useEffect, useState } from 'react';
import PerceptronGraph from './PerceptronGraph';
import type { GateVisuals } from './PerceptronGraph';
export type Gate = 'AND' | 'OR' | 'XOR';
type Result = { visuals: GateVisuals; gate: Gate; a: number; b: number; output: number; parameters: Record<string, unknown>; history: { epoch: number; mistakes: number }[]; truth_table: { a: number; b: number; output: number }[] };
export default function LogicGate({ gate }: { gate: Gate }) {
  const [a, setA] = useState(0);
  const [b, setB] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    void fetch(`/api/gates/${gate}?a=${a}&b=${b}`, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error('Could not evaluate gate. Check the backend is running.');
      return response.json() as Promise<Result>;
    }).then(data => { setResult(data); setError(''); }).catch(e => {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Request failed');
    });
    return () => controller.abort();
  }, [gate, a, b]);
  const current = result?.gate === gate && result.a === a && result.b === b ? result : null;
  return <>
    <section className="page-heading"><div><p className="eyebrow">PERCEPTRON PLAYGROUND</p><h1>{gate} gate</h1><p>{gate === 'AND' ? 'Output is 1 only when both inputs are 1.' : gate === 'OR' ? 'Output is 1 when at least one input is 1.' : 'Output is 1 when the two inputs are different.'}</p></div></section>
    <section className="model-card"><h2>Try the inputs</h2><p>Predictions come from the Python gate implementations.</p>
      <div className="gate-controls"><label>Input A<select value={a} onChange={e => setA(Number(e.target.value))}><option value={0}>0</option><option value={1}>1</option></select></label><span>{gate}</span><label>Input B<select value={b} onChange={e => setB(Number(e.target.value))}><option value={0}>0</option><option value={1}>1</option></select></label><span>=</span><div className="gate-output" aria-live="polite">{error ? '—' : current?.output ?? '…'}</div></div>
      {error && <div className="error" role="alert">{error}</div>}
    </section>
    {current && <PerceptronGraph gate={gate} data={current.visuals} rows={current.truth_table} a={a} b={b}/>}
    <section className="results"><h2>Truth table</h2><table><thead><tr><th>Input A</th><th>Input B</th><th>{gate} output</th></tr></thead><tbody>{current?.truth_table.map(row => <tr className={row.a === a && row.b === b ? 'gate-selected' : ''} key={`${row.a}${row.b}`}><td>{row.a}</td><td>{row.b}</td><td>{row.output}</td></tr>)}</tbody></table></section>
    {current && <section className="results"><h2>Output graph</h2><p>Each bar shows the model’s prediction for one input pair.</p>
      <svg className="gate-chart" viewBox="0 0 520 210" role="img" aria-label={`${gate} output graph: ${current.truth_table.map(row => `${row.a}${row.b} gives ${row.output}`).join(', ')}`}>
        <line x1="40" y1="160" x2="500" y2="160" stroke="#cbd2df"/><line x1="40" y1="35" x2="40" y2="160" stroke="#cbd2df"/>
        <text x="20" y="164">0</text><text x="20" y="54">1</text>
        {current.truth_table.map((row, i) => <g key={`${row.a}${row.b}`}><rect x={75+i*110} y={row.output ? 50 : 157} width="48" height={row.output ? 110 : 3} rx="3" fill={row.a === a && row.b === b ? '#6c59d2' : '#b8afe8'}/><text x={99+i*110} y={row.output ? 40 : 147} textAnchor="middle">{row.output}</text><text x={99+i*110} y="185" textAnchor="middle">{row.a}, {row.b}</text></g>)}
      </svg>
      {current.history.length > 0 ? <><h2>Training mistakes by epoch</h2><p>The perceptron stops when it completes an epoch with zero mistakes.</p><svg className="gate-chart" viewBox="0 0 520 210" role="img" aria-label={current.history.map(h => `Epoch ${h.epoch}: ${h.mistakes} mistakes`).join(', ')}>
        {[0,1,2,3,4].map(n => <g key={n}><line x1="40" y1={160-n*30} x2="490" y2={160-n*30} stroke="#edf0f5"/><text x="20" y={164-n*30}>{n}</text></g>)}
        <polyline fill="none" stroke="#6c59d2" strokeWidth="3" points={current.history.map((h,i) => `${55+i*420/Math.max(1,current.history.length-1)},${160-h.mistakes*30}`).join(' ')}/>
        {current.history.map((h,i) => <g key={h.epoch}><circle cx={55+i*420/Math.max(1,current.history.length-1)} cy={160-h.mistakes*30} r="4" fill="#6c59d2"/><text x={55+i*420/Math.max(1,current.history.length-1)} y="185" textAnchor="middle">{h.epoch}</text></g>)}<text x="260" y="207" textAnchor="middle">Epoch</text>
      </svg></> : <p>XOR uses fixed multilayer weights, so it has no training curve.</p>}
    </section>}
    <section className="model-card"><h2>{gate === 'XOR' ? 'Multilayer network' : 'Learned perceptron'}</h2><p>{gate === 'XOR' ? 'XOR is not linearly separable. This network uses fixed OR and NAND hidden neurons followed by an AND output neuron.' : 'The backend learns weights and a bias from the four truth-table examples using the perceptron update rule.'}</p><div className="architecture">{gate === 'XOR' ? 'Inputs → OR + NAND hidden layer → AND → XOR output' : 'Inputs → weighted sum + bias → step activation → output'}</div><h3>Model parameters</h3><pre className="gate-parameters">{current ? JSON.stringify(current.parameters, null, 2) : 'Waiting for backend…'}</pre></section>
  </>;
}
