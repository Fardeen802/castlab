type Props = { selected: string; onSelect: (model: 'ANN' | 'CNN' | 'ResNet' | 'EfficientNet' | 'ConvNet' | 'AND' | 'OR' | 'XOR' | 'Testing' | 'SimpleRNN' | 'LSTM' | 'GRU') => void }
export default function SideBar({ selected, onSelect }: Props) {
  return <aside className="sidebar">
    <div className="brand"><span className="brand-icon">◈</span> CastLab</div>
    <p className="nav-label">WORKSPACE</p><div className="nav-title">◫ &nbsp; Model studio</div>
    <button className={`model-nav ${selected === 'Testing' ? 'active' : ''}`} onClick={() => onSelect('Testing')}><span>◉ &nbsp; Testing</span><small>Upload and predict</small></button>
    <p className="nav-label">YOUR MODELS</p>
    {(['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNet'] as const).map(model => <button key={model} className={`model-nav ${selected === model ? 'active' : ''}`} onClick={() => onSelect(model)}><span> {model === 'ANN' ? '⌘' : '▦'} &nbsp; {model}</span><small>{model === 'ANN' ? 'Neural network' : model === 'CNN' ? 'Convolutional' : model === 'ResNet' ? 'Residual network' : model === 'EfficientNet' ? 'Transfer learning' : 'Deep convolutional'}</small></button>)}
    <p className="nav-label">LOGIC &amp; SEQUENCE MODELS</p>
    {(['AND', 'OR', 'XOR'] as const).map(gate => <button key={gate} className={`model-nav ${selected === gate ? 'active' : ''}`} onClick={() => onSelect(gate)}><span>⋈ &nbsp; {gate}</span><small>{gate === 'XOR' ? 'Multilayer network' : 'Perceptron'}</small></button>)}
    {(['SimpleRNN', 'LSTM', 'GRU'] as const).map(kind => <button key={kind} className={`model-nav ${selected === kind ? 'active' : ''}`} onClick={() => onSelect(kind)}><span>↗ &nbsp; {kind === 'SimpleRNN' ? 'Simple RNN' : kind}</span><small>Next-day temperature</small></button>)}
    <div className="sidebar-footer"><span className="dot"/> Local workspace<small>Casting quality inspection</small></div>
  </aside>
}
