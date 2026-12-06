import { useEffect, useState } from 'react'
import { absUrl, deleteModel, getModel, listModels, updateModel, type SavedModel } from '../api'
import { loadModel } from '../model/loadModel'
import { useStore } from '../store'
import { TOOLS, type ToolValues } from '../deform/tools'

const dateFmt = new Intl.DateTimeFormat('tr-TR', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

function editSummary(edits: Record<string, number>): string {
  const n = TOOLS.filter((t) => edits[t.id]).length
  return n ? `${n} burun ayarı` : 'Düzenlenmemiş'
}

/** Sunucuda (bu bilgisayarda) kayıtlı modeller: aç, yeniden adlandır, sil. */
export default function SavedModels({ enabled }: { enabled: boolean }) {
  const [items, setItems] = useState<SavedModel[] | null>(null)
  const [opening, setOpening] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = () => listModels().then(setItems).catch((e) => setError((e as Error).message))
  useEffect(() => { if (enabled) refresh() }, [enabled])

  if (!enabled || !items || items.length === 0) return error ? <p className="error">⚠ {error}</p> : null

  const open = async (id: string) => {
    setError(null)
    setOpening(id)
    try {
      const m = await getModel(id)
      const model = await loadModel(absUrl(m.glb_url), { id: m.id, source: 'reconstruct', meta: m.meta })
      useStore.getState().setModel(model, null, m.edits as Partial<ToolValues>, m.name)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setOpening(null)
    }
  }

  const rename = async (m: SavedModel) => {
    const name = window.prompt('Model adı', m.name)
    if (name == null) return
    try { await updateModel(m.id, { name }); refresh() } catch (e) { setError((e as Error).message) }
  }

  const remove = async (m: SavedModel) => {
    if (!window.confirm(`"${m.name || 'Adsız model'}" silinsin mi? Bu geri alınamaz.`)) return
    try { await deleteModel(m.id); refresh() } catch (e) { setError((e as Error).message) }
  }

  return (
    <section className="saved">
      <h2>Kaydedilmiş modeller</h2>
      {error && <p className="error">⚠ {error}</p>}
      <div className="saved-grid">
        {items.map((m) => (
          <div key={m.id} className="saved-card">
            <button className="saved-open" disabled={!!opening} onClick={() => open(m.id)} title="Modeli aç">
              {m.thumb_url ? <img src={absUrl(m.thumb_url)} alt="" /> : <span className="saved-noimg">3D</span>}
              {opening === m.id && <span className="saved-loading">Açılıyor…</span>}
            </button>
            <div className="saved-info">
              <strong>{m.name || 'Adsız model'}</strong>
              <small>{dateFmt.format(new Date(m.created_at))} · {editSummary(m.edits)}</small>
            </div>
            <div className="saved-actions">
              <button className="link" onClick={() => rename(m)}>Adlandır</button>
              <button className="link danger" onClick={() => remove(m)}>Sil</button>
            </div>
          </div>
        ))}
      </div>
    </section>
  )
}
