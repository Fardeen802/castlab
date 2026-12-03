type Props = { selected: string; onSelect: (model: 'ANN' | 'CNN' | 'ResNet') => void }
export default function SideBar({ selected, onSelect }: Props) {
  return <aside className="sidebar">
    <div className="brand"><span className="brand-icon">◈</span> CastLab</div>
    <p className="nav-label">WORKSPACE</p><div className="nav-title">◫ &nbsp; Model studio</div>
    <p className="nav-label">YOUR MODELS</p>
    {(['ANN', 'CNN', 'ResNet'] as const).map(model => <button key={model} className={`model-nav ${selected === model ? 'active' : ''}`} onClick={() => onSelect(model)}><span> {model === 'ANN' ? '⌘' : '▦'} &nbsp; {model}</span><small>{model === 'ANN' ? 'Neural network' : model === 'CNN' ? 'Convolutional' : 'Residual network'}</small></button>)}
    <div className="sidebar-footer"><span className="dot"/> Local workspace<small>Casting quality inspection</small></div>
  </aside>
}
