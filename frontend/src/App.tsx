import { useEffect } from 'react'
import { useStore } from './store'
import UploadScreen from './components/UploadScreen'
import Viewer from './components/Viewer'
import ToolPanel from './components/ToolPanel'
import ViewBar from './components/ViewBar'
import ExportMenu from './components/ExportMenu'
import { TOOLS } from './deform/tools'
import { VIEW_BY_ID, type ViewId } from './views'
import { buildPafta } from './pafta'

function useShortcuts() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== 'z') return
      e.preventDefault()
      const s = useStore.getState()
      if (e.shiftKey) s.redo()
      else s.undo()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
}

/** Geliştirme/test: ?view=r90&mode=side&hump=-4 gibi parametreleri model açılınca uygular. */
function useUrlState() {
  const model = useStore((s) => s.model)
  useEffect(() => {
    if (!model) return
    const q = new URLSearchParams(location.search)
    const s = useStore.getState()
    for (const t of TOOLS) {
      const v = q.get(t.id)
      if (v != null && !Number.isNaN(Number(v))) s.setValue(t.id, Number(v))
    }
    s.commit()
    const view = q.get('view')
    if (view && view in VIEW_BY_ID) s.setView(view as ViewId)
    const mode = q.get('mode')
    if (mode === 'side' || mode === 'curtain' || mode === 'edit') s.setMode(mode)
    if (q.get('measures') === '1') useStore.setState({ showMeasures: true })
    if (q.get('diff') === '1') useStore.setState({ showDiff: true })
    // ?pafta=preview → paftayı üretip sayfada göster (geliştirme/test için)
    if (q.get('pafta') === 'preview') {
      setTimeout(() => {
        const url = buildPafta().toDataURL('image/png')
        document.body.innerHTML = `<img src="${url}" style="width:100%;display:block">`
      }, 1500)
    }
  }, [model])
}

function Editor() {
  const model = useStore((s) => s.model)!
  const genTimeMs = useStore((s) => s.genTimeMs)
  useShortcuts()
  useUrlState()
  return (
    <div className="editor">
      <header className="topbar">
        <button className="link" onClick={() => useStore.getState().clearModel()}>← Yeni fotoğraflar</button>
        <h1>Burun Simülasyonu</h1>
        {model.source === 'template' && <span className="pill">Şablon kafa (demo)</span>}
        {genTimeMs != null && (
          <span className="pill ok" title="Yüklemeden düzenlenebilir modelin ekranda görünmesine kadar geçen süre">
            Model {(genTimeMs / 1000).toFixed(1)} sn'de hazır
          </span>
        )}
        <div className="spacer" />
        <ExportMenu />
      </header>
      <main className="workspace">
        <section className="stage">
          <Viewer />
          <ViewBar />
        </section>
        <ToolPanel />
      </main>
    </div>
  )
}

export default function App() {
  const model = useStore((s) => s.model)
  return model ? <Editor /> : <UploadScreen />
}
