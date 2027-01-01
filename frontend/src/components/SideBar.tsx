import { gates, imageModels, modelNames, sequenceModels } from '../navigation';
import type { View } from '../navigation';
type Props = { selected: View; onSelect: (view: View) => void };
export default function SideBar({ selected, onSelect }: Props) {
  function item(view: View, icon: string, label: string) {
    return <button type="button" className={`nav-link ${selected === view ? 'active' : ''}`} aria-current={selected === view ? 'page' : undefined} onClick={() => onSelect(view)}><span className="nav-icon" aria-hidden="true">{icon}</span>{label}</button>;
  }
  return <aside className="sidebar" aria-label="Main navigation">
    <button className="brand" onClick={() => onSelect('Dashboard')} aria-label="CastLab dashboard"><span className="brand-icon">C</span><span><strong>CastLab</strong><small>Deep Learning Studio</small></span></button>
    <p className="nav-heading">MAIN MENU</p>
    <nav className="navigation">
      {item('Dashboard','▦','Dashboard')}
      {item('Exploration','▤','Data Exploration')}
      <details className="nav-group" open={gates.some(m => m === selected)}><summary className="nav-link"><span className="nav-icon" aria-hidden="true">⋈</span>Perceptron<span className="nav-chevron" aria-hidden="true">⌄</span></summary><div className="nav-submenu">{gates.map((gate,index) => <button key={gate} className={`model-nav ${selected === gate ? 'active' : ''}`} aria-current={selected === gate ? 'page' : undefined} onClick={() => onSelect(gate)}><span className={`model-dot tone-${index}`} aria-hidden="true"/>{gate}</button>)}</div></details>
      <details className="nav-group" open={imageModels.some(m => m === selected)}><summary className={`nav-link ${imageModels.some(m => m === selected) ? 'group-active' : ''}`}><span className="nav-icon" aria-hidden="true">▷</span>CNN Models<span className="nav-chevron" aria-hidden="true">⌄</span></summary><div className="nav-submenu">{imageModels.map((model,index) => <button key={model} aria-current={selected === model ? 'page' : undefined} className={`model-nav ${selected === model ? 'active' : ''}`} onClick={() => onSelect(model)}><span className={`model-dot tone-${index}`} aria-hidden="true"/>{modelNames[model]}</button>)}</div></details>
      <details className="nav-group" open={sequenceModels.some(m => m === selected)}><summary className="nav-link"><span className="nav-icon" aria-hidden="true">≋</span>Sequential Models<span className="nav-chevron" aria-hidden="true">⌄</span></summary><div className="nav-submenu">{sequenceModels.map((model,index) => <button key={model} className={`model-nav ${selected === model ? 'active' : ''}`} aria-current={selected === model ? 'page' : undefined} onClick={() => onSelect(model)}><span className={`model-dot tone-${index}`} aria-hidden="true"/>{modelNames[model]}</button>)}</div></details>
      <details className="nav-group" open={selected === 'Scratch' || selected === 'ViT'}>
        <summary className="nav-link"><span className="nav-icon" aria-hidden="true">◇</span>Transformers<span className="nav-chevron" aria-hidden="true">⌄</span></summary>
        <div className="nav-submenu">
          <button className={selected === 'Scratch' ? 'model-nav active' : 'model-nav'} aria-current={selected === 'Scratch' ? 'page' : undefined} onClick={()=>onSelect('Scratch')}>
            <span className="model-dot tone-0" aria-hidden="true"/>Transformer from Scratch
          </button>
          <button className={selected === 'ViT' ? 'model-nav active' : 'model-nav'} aria-current={selected === 'ViT' ? 'page' : undefined} onClick={()=>onSelect('ViT')}>
            <span className="model-dot tone-1" aria-hidden="true"/>Vision Transformer
          </button>
        </div>
      </details>
      {item('News NER','Aa','NLP Models')}
      {item('Testing','⌕','Prediction')}
      {item('GPT-2','Aa','Summarisation NLP')}
    </nav>
    <div className="sidebar-bottom"><p>PROJECT</p><strong>Deep Learning Studio</strong><span>Images, sequences &amp; text</span></div>
  </aside>;
}
