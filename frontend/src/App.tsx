import { useEffect, useRef, useState } from 'react'
import { updateModel } from './api'
import { useStore } from './store'
import UploadScreen from './components/UploadScreen'
import Viewer from './components/Viewer'
import ToolPanel from './components/ToolPanel'
import ViewBar from './components/ViewBar'
import ExportMenu from './components/ExportMenu'
import ModelInfo from './components/ModelInfo'
import Logo from './components/Logo'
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
    const light = q.get('light')
    if (light === 'photo' || light === 'studio') s.setLightMode(light)
    // ?fun=1&jewelry=hizma&place=septum&metal=gumus → eğlence modu (test için)
    if (q.get('fun') === '1') {
      useStore.setState({ funMode: true })
      const kind = q.get('jewelry')
      if (kind === 'hizma') {
        const place = q.get('place')
        const metal = q.get('metal')
        s.setJewelry({
          kind,
          ...((place === 'sol' || place === 'sag' || place === 'septum') && { place }),
          ...((metal === 'altin' || metal === 'gumus') && { metal }),
        })
      }
    }
    // ?pafta=preview → paftayı üretip sayfada göster (geliştirme/test için)
    if (q.get('pafta') === 'preview') {
      setTimeout(() => {
        const url = buildPafta().toDataURL('image/png')
        document.body.innerHTML = `<img src="${url}" style="width:100%;display:block">`
      }, 1500)
    }
  }, [model])
}

type SaveState = 'idle' | 'saving' | 'saved' | 'error'

/** Kaydedilen (commit) araç değerlerini ve adı sunucudaki model kaydına otomatik yazar. */
function useAutoSave(): SaveState {
  const model = useStore((s) => s.model)
  const committed = useStore((s) => s.committed)
  const name = useStore((s) => s.modelName)
  const [state, setState] = useState<SaveState>('idle')
  const first = useRef(true)
  useEffect(() => { first.current = true; setState('idle') }, [model])
  useEffect(() => {
    if (!model || model.source !== 'reconstruct') return
    if (first.current) { first.current = false; return }   // açılıştaki ilk durum zaten kayıtlı
    setState('saving')
    const id = setTimeout(() => {
      updateModel(model.id, { name, edits: committed })
        .then(() => setState('saved'))
        .catch(() => setState('error'))
    }, 600)
    return () => clearTimeout(id)
  }, [model, committed, name])
  return state
}

function ModelName() {
  const model = useStore((s) => s.model)!
  const name = useStore((s) => s.modelName)
  if (model.source !== 'reconstruct') return null
  return (
    <input
      className="model-name"
      value={name}
      placeholder="Model adı (ör. Ayşe – 6 Ara)"
      maxLength={80}
      onChange={(e) => useStore.getState().setModelName(e.target.value)}
    />
  )
}

const SAVE_TEXT: Record<SaveState, string> = { idle: 'Kayıtlı', saving: 'Kaydediliyor…', saved: 'Kaydedildi', error: 'Kaydedilemedi' }

function Editor() {
  const model = useStore((s) => s.model)!
  const genTimeMs = useStore((s) => s.genTimeMs)
  useShortcuts()
  useUrlState()
  const save = useAutoSave()
  return (
    <div className="editor">
      <header className="topbar">
        <div className="brand">
          <Logo size={32} />
          <h1>Burun Simülasyonu</h1>
        </div>
        <button className="link back" onClick={() => useStore.getState().clearModel()}>← Modeller / yeni fotoğraflar</button>
        <ModelName />
        {model.source === 'template' && <span className="pill">Şablon kafa (demo)</span>}
        {model.source === 'reconstruct' && (
          <span className={`pill ${save === 'error' ? 'off' : 'ok'}`} title="Model ve burun ayarları bu bilgisayarda saklanır">
            {SAVE_TEXT[save]}
          </span>
        )}
        {genTimeMs != null && (
          <span className="pill ok" title="Yüklemeden düzenlenebilir modelin ekranda görünmesine kadar geçen süre">
            Model {(genTimeMs / 1000).toFixed(1)} sn'de hazır
          </span>
        )}
        <ModelInfo />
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
