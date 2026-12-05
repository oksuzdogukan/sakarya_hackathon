import { useEffect, useState } from 'react'
import { API_URL, checkPhoto, health, reconstruct, type PoseId } from '../api'
import { loadModel } from '../model/loadModel'
import { useStore } from '../store'
import { isHeic, localPhotoCheck } from '../photoCheck'
import PoseIcon from './PoseIcon'
import type { ViewId } from '../views'

type SlotId = PoseId | 'video'

interface SlotDef {
  id: SlotId
  label: string
  hint: string
  required: boolean
  icon: ViewId | null
}

const SLOTS: SlotDef[] = [
  { id: 'front', label: 'Ön', hint: 'Yüz kameraya dönük, nötr ifade', required: true, icon: 'front' },
  { id: 'right45', label: 'Sağ çapraz (~45°)', hint: 'Baş sağa yaklaşık 45° dönük', required: true, icon: 'r45' },
  { id: 'left45', label: 'Sol çapraz (~45°)', hint: 'Baş sola yaklaşık 45° dönük', required: true, icon: 'l45' },
  { id: 'right90', label: 'Sağ profil (90°)', hint: 'İsteğe bağlı — burun profilini netleştirir', required: false, icon: 'r90' },
  { id: 'left90', label: 'Sol profil (90°)', hint: 'İsteğe bağlı — burun profilini netleştirir', required: false, icon: 'l90' },
  { id: 'video', label: 'Kısa video (5–10 sn)', hint: 'İsteğe bağlı — baş sağdan sola yavaşça döner', required: false, icon: null },
]

interface SlotState {
  file: File
  preview: string
  checking: boolean
  warnings: string[]
  /** Tarayıcı gösterebiliyor mu (Chrome'da HEIC gösterilemez). */
  previewable: boolean
}

export default function UploadScreen() {
  const [slots, setSlots] = useState<Partial<Record<SlotId, SlotState>>>({})
  const [backendOk, setBackendOk] = useState<boolean | null>(null)
  const [busy, setBusy] = useState<null | { step: string; t0: number }>(null)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { health().then(setBackendOk) }, [])
  // Geliştirme: ?demo=1 → şablon kafayı doğrudan aç (diğer parametreler App'te uygulanır).
  useEffect(() => {
    if (new URLSearchParams(location.search).has('demo')) runDemo()
  }, [])
  useEffect(() => {
    if (!busy) return
    const id = setInterval(() => setElapsed(performance.now() - busy.t0), 100)
    return () => clearInterval(id)
  }, [busy])

  const setSlot = (id: SlotId, s: SlotState | undefined) =>
    setSlots((prev) => ({ ...prev, [id]: s }))

  const onFile = async (slot: SlotDef, file: File | undefined) => {
    if (!file) return
    setError(null)
    const old = slots[slot.id]
    if (old) URL.revokeObjectURL(old.preview)
    const preview = URL.createObjectURL(file)
    if (slot.id === 'video') {
      const ok = file.type.startsWith('video/') || /\.(mp4|mov|m4v|webm)$/i.test(file.name)
      setSlot(slot.id, { file, preview, checking: false, warnings: ok ? [] : ['Bu dosya bir video değil.'], previewable: ok })
      return
    }
    setSlot(slot.id, { file, preview, checking: true, warnings: [], previewable: !isHeic(file) })
    const local = await localPhotoCheck(file)
    let warnings = local.warnings
    if (backendOk) {
      try {
        const r = await checkPhoto(file, slot.id as PoseId)
        warnings = [...warnings, ...r.warnings]
      } catch { /* backend kontrolü opsiyonel */ }
    }
    setSlot(slot.id, { file, preview, checking: false, warnings, previewable: local.previewable })
  }

  const missing = SLOTS.filter((s) => s.required && !slots[s.id])
  const canRun = missing.length === 0 && !busy && backendOk

  const finish = (t0: number) => {
    // Model ekranda çizildikten sonra süreyi durdur (2 kare bekle).
    requestAnimationFrame(() => requestAnimationFrame(() =>
      useStore.setState({ genTimeMs: performance.now() - t0 })))
  }

  const run = async () => {
    const t0 = performance.now()
    setError(null)
    setElapsed(0)
    try {
      setBusy({ step: 'Fotoğraflar gönderiliyor ve 3D model üretiliyor…', t0 })
      const files = Object.fromEntries(Object.entries(slots).map(([k, s]) => [k, s!.file]))
      const res = await reconstruct(files)
      setBusy({ step: 'Model yükleniyor…', t0 })
      const model = await loadModel(res.glbAbsUrl, { id: res.id, source: 'reconstruct', meta: res.meta })
      useStore.getState().setModel(model, null)
      finish(t0)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const runDemo = async () => {
    const t0 = performance.now()
    try {
      const model = await loadModel('/template/head.glb', { id: 'template', source: 'template' })
      useStore.getState().setModel(model, null)
      finish(t0)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <div className="upload">
      <header className="upload-head">
        <h1>Fotoğraftan 3D Burun Simülasyonu</h1>
        <p>Önden, sağ çaprazdan ve sol çaprazdan çekilmiş üç fotoğraf yükleyin. İyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz; yüz kadrajın büyük bölümünü kaplasın.</p>
        <span className={`pill ${backendOk ? 'ok' : backendOk === false ? 'off' : ''}`}>
          {backendOk === null ? 'Sunucu kontrol ediliyor…' : backendOk ? 'Sunucu bağlı' : API_URL ? 'Sunucuya ulaşılamıyor' : 'Sunucu ayarlı değil (VITE_API_URL)'}
        </span>
      </header>

      <div className="slots">
        {SLOTS.map((s) => {
          const st = slots[s.id]
          return (
            <label key={s.id} className={`slot ${s.required ? 'req' : 'opt'} ${st ? 'filled' : ''} ${st?.warnings.length ? 'warn' : ''}`}>
              <input
                type="file"
                accept={s.id === 'video' ? 'video/*,.mov,.mp4' : 'image/*,.heic,.heif'}
                hidden
                onChange={(e) => onFile(s, e.target.files?.[0])}
              />
              <div className="slot-media">
                {st && st.previewable ? (
                  s.id === 'video' ? <video src={st.preview} muted /> : <img src={st.preview} alt={s.label} />
                ) : s.icon ? <PoseIcon view={s.icon} size={72} /> : <span className="video-icon">▶</span>}
                {st && !st.previewable && s.id !== 'video' && <span className="format-tag">HEIC</span>}
              </div>
              <div className="slot-text">
                <strong>{s.label}</strong>
                <span className={`badge ${s.required ? 'must' : ''}`}>{s.required ? 'Zorunlu' : 'İsteğe bağlı'}</span>
                <small>{s.hint}</small>
                {st?.checking && <small className="checking">Kontrol ediliyor…</small>}
                {st?.warnings.map((w) => <small key={w} className="warning">⚠ {w}</small>)}
                {st && !st.checking && !st.warnings.length && (
                  st.previewable || s.id === 'video'
                    ? <small className="good">✓ Uygun</small>
                    : <small className="good">✓ Yüklendi{backendOk ? '' : ' — kontrol sunucuda yapılacak'}</small>
                )}
              </div>
              {st && (
                <button className="slot-remove" onClick={(e) => { e.preventDefault(); URL.revokeObjectURL(st.preview); setSlot(s.id, undefined) }}>
                  Kaldır
                </button>
              )}
            </label>
          )
        })}
      </div>

      <div className="upload-actions">
        {busy ? (
          <Progress step={busy.step} elapsed={elapsed} />
        ) : (
          <>
            <button className="primary big" disabled={!canRun} onClick={run}>3D Modeli Oluştur</button>
            {missing.length > 0 && (
              <p className="muted">
                {Object.keys(slots).length === 0 ? 'Henüz fotoğraf yüklenmedi. ' : ''}
                Eksik zorunlu fotoğraf: {missing.map((m) => m.label).join(', ')}
              </p>
            )}
            {missing.length === 0 && !backendOk && <p className="muted">Model üretmek için sunucu bağlantısı gerekli.</p>}
            <button className="link" onClick={runDemo}>Şablon kafa ile araçları dene (geliştirme)</button>
          </>
        )}
        {error && <p className="error">⚠ {error}</p>}
      </div>
      <DevSetHint />
    </div>
  )
}

function Progress({ step, elapsed }: { step: string; elapsed: number }) {
  return (
    <div className="progress">
      <div className="bar"><div className="bar-fill" /></div>
      <div className="progress-text">
        <span>{step}</span>
        <strong>{(elapsed / 1000).toFixed(1)} sn</strong>
      </div>
    </div>
  )
}

function DevSetHint() {
  return <p className="privacy">Fotoğraflar yalnızca bu bilgisayardaki sunucuya gönderilir; internete yüklenmez.</p>
}
