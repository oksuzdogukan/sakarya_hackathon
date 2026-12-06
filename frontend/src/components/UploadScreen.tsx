import { useEffect, useState, type DragEvent as ReactDragEvent } from 'react'
import { API_URL, checkPhoto, health, reconstruct, type PoseId } from '../api'
import { loadModel } from '../model/loadModel'
import { useStore } from '../store'
import { isHeic, localPhotoCheck } from '../photoCheck'
import PoseIcon from './PoseIcon'
import SavedModels from './SavedModels'
import Logo from './Logo'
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
  { id: 'right90', label: 'Sağ profil (90°)', hint: 'Burun profilini netleştirir', required: false, icon: 'r90' },
  { id: 'left90', label: 'Sol profil (90°)', hint: 'Burun profilini netleştirir', required: false, icon: 'l90' },
  { id: 'bottom', label: 'Alttan (burun delikleri)', hint: 'Baş geriye eğik, kamera çeneden yukarı bakar; burun delikleri görünsün', required: false, icon: 'bottom' },
  { id: 'video', label: 'Kısa video (5–10 sn)', hint: 'Baş sağdan sola yavaşça döner', required: false, icon: null },
]

/**
 * Dosya adından slot: "front.jpg", "Left45.HEIC", "ali_right-90.jpeg", "on.jpg", "sag_profil.jpg" …
 * Ad küçük harfe çevrilip harf/rakam dışı karakterler atılır; takma ad adın tamamı, başı ya da sonu olmalı.
 */
const NAME_ALIASES: [SlotId, string[]][] = [
  ['right45', ['right45', 'sag45', 'r45', 'sagcapraz']],
  ['left45', ['left45', 'sol45', 'l45', 'solcapraz']],
  ['right90', ['right90', 'sag90', 'r90', 'sagprofil', 'rightprofile']],
  ['left90', ['left90', 'sol90', 'l90', 'solprofil', 'leftprofile']],
  ['bottom', ['bottom', 'alttan', 'alt', 'asagidan', 'below', 'under', 'nostril', 'nostrils']],
  ['front', ['front', 'onden', 'frontal', 'on']],
  ['video', ['video']],
]
const isVideoFile = (f: File) => f.type.startsWith('video/') || /\.(mp4|mov|m4v|webm)$/i.test(f.name)

function slotFromName(file: File): SlotId | null {
  const base = file.name.replace(/\.[^.]+$/, '')
  const norm = base
    .toLocaleLowerCase('tr')
    .replace(/ğ/g, 'g').replace(/ü/g, 'u').replace(/ş/g, 's').replace(/ı/g, 'i').replace(/ö/g, 'o').replace(/ç/g, 'c')
    .replace(/[^a-z0-9]/g, '')
  for (const [id, aliases] of NAME_ALIASES) {
    for (const a of aliases) {
      if (norm === a) return id
      // kısa takma adlar ("on", "r45") yalnız tam eşleşir: "jonathan" ön sayılmasın
      if (a.length >= 4 && (norm.startsWith(a) || norm.endsWith(a))) return id
    }
  }
  return isVideoFile(file) ? 'video' : null
}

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
  const [dragSlot, setDragSlot] = useState<SlotId | 'bulk' | null>(null)
  const [bulkNote, setBulkNote] = useState<{ ok: string[]; skipped: string[] } | null>(null)
  /** Saç hacmi: kafa derisi fotoğraftaki saç siluetine kadar büyütülür (profilde daha benzer). */
  const [hair, setHair] = useState(true)

  useEffect(() => { health().then(setBackendOk) }, [])
  // Bırakma alanı dışına düşen dosyayı tarayıcı açıp sayfadan çıkmasın.
  useEffect(() => {
    const stop = (e: DragEvent) => { if (e.dataTransfer?.types.includes('Files')) e.preventDefault() }
    window.addEventListener('dragover', stop)
    window.addEventListener('drop', stop)
    return () => { window.removeEventListener('dragover', stop); window.removeEventListener('drop', stop) }
  }, [])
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

  const onBulk = (list: FileList | null | undefined) => {
    const files = Array.from(list ?? [])
    if (!files.length) return
    const assigned = new Map<SlotId, File>()
    const skipped: string[] = []
    for (const f of files) {
      const id = slotFromName(f)
      if (!id || assigned.has(id)) skipped.push(f.name)
      else assigned.set(id, f)
    }
    for (const [id, f] of assigned) onFile(SLOTS.find((s) => s.id === id)!, f)
    const label = (id: SlotId) => SLOTS.find((s) => s.id === id)!.label
    setBulkNote({ ok: [...assigned].map(([id, f]) => `${f.name} → ${label(id)}`), skipped })
  }

  // Sürükle-bırak olayları: hem toplu alan hem tek tek kutular
  const dropProps = (target: SlotId | 'bulk', onFiles: (files: FileList) => void) => ({
    onDragOver: (e: ReactDragEvent) => { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; if (dragSlot !== target) setDragSlot(target) },
    onDragLeave: (e: ReactDragEvent) => {
      if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragSlot(null)
    },
    onDrop: (e: ReactDragEvent) => { e.preventDefault(); setDragSlot(null); onFiles(e.dataTransfer.files) },
  })

  const missing = SLOTS.filter((s) => s.required && !slots[s.id])
  const requiredTotal = SLOTS.filter((s) => s.required).length
  const requiredDone = requiredTotal - missing.length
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
      const res = await reconstruct(files, { hair })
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

  const renderSlot = (s: SlotDef) => {
    const st = slots[s.id]
    return (
      <label
        key={s.id}
        className={`slot ${s.required ? 'req' : 'opt'} ${st ? 'filled' : ''} ${st?.warnings.length ? 'warn' : ''} ${dragSlot === s.id ? 'dragover' : ''}`}
        {...dropProps(s.id, (fl) => onFile(s, fl[0]))}
      >
        <input
          type="file"
          accept={s.id === 'video' ? 'video/*,.mov,.mp4' : 'image/*,.heic,.heif'}
          hidden
          onChange={(e) => { onFile(s, e.target.files?.[0]); e.target.value = '' }}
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
          {!st && <small className="drop-hint">Tıklayın ya da dosyayı buraya sürükleyin</small>}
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
  }

  return (
    <div className="upload">
      <header className="upload-head">
        <div className="hero">
          <Logo size={56} />
          <div className="hero-text">
            <h1>Fotoğraftan <span className="hl">3D</span> Burun Simülasyonu</h1>
            <p>Önden, sağ çaprazdan ve sol çaprazdan çekilmiş üç fotoğraf yükleyin. İyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz; yüz kadrajın büyük bölümünü kaplasın.</p>
          </div>
          <div className="hero-status">
            <span className={`pill status ${backendOk ? 'ok' : backendOk === false ? 'off' : ''}`}>
              {backendOk === null ? 'Sunucu kontrol ediliyor…' : backendOk ? 'Sunucu bağlı' : API_URL ? 'Sunucuya ulaşılamıyor' : 'Sunucu ayarlı değil (VITE_API_URL)'}
            </span>
          </div>
        </div>
        <ol className="flow">
          <li className={requiredDone === requiredTotal ? 'done' : 'active'}>
            <span className="flow-n">1</span>
            <span>Fotoğrafları yükle <small>{requiredDone}/{requiredTotal} zorunlu</small></span>
          </li>
          <li className={busy ? 'active' : ''}>
            <span className="flow-n">2</span>
            <span>3D modeli oluştur <small>bu bilgisayarda</small></span>
          </li>
          <li>
            <span className="flow-n">3</span>
            <span>Burnu düzenle, karşılaştır <small>öncesi / sonrası</small></span>
          </li>
        </ol>
      </header>

      <label className={`bulk-drop ${dragSlot === 'bulk' ? 'dragover' : ''}`} {...dropProps('bulk', onBulk)}>
        <input
          type="file"
          multiple
          accept="image/*,.heic,.heif,video/*,.mov,.mp4"
          hidden
          onChange={(e) => { onBulk(e.target.files); e.target.value = '' }}
        />
        <svg className="bulk-icon" width="40" height="40" viewBox="0 0 24 24" aria-hidden>
          <path d="M7 18a4.5 4.5 0 0 1-.6-8.96A6 6 0 0 1 18 8.5a4 4 0 0 1-.5 9.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M12 11v9M8.5 14.5 12 11l3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <strong>Tüm dosyaları buraya sürükleyin ya da tıklayıp birlikte seçin</strong>
        <small>
          Dosya adları pozu belirtmeli: <code>front</code>, <code>right45</code>, <code>left45</code>,{' '}
          <code>right90</code>, <code>left90</code>, <code>bottom</code>, <code>video</code> (ör. <code>front.jpg</code>, <code>ali_left45.heic</code>).
          Adı uymayanları aşağıdaki kutulara tek tek bırakın.
        </small>
        {bulkNote && (
          <div className="bulk-note">
            {bulkNote.ok.map((t) => <small key={t} className="good">✓ {t}</small>)}
            {bulkNote.skipped.map((t) => (
              <small key={t} className="warning">⚠ {t}: hangi poz olduğu anlaşılamadı, ilgili kutuya sürükleyin</small>
            ))}
          </div>
        )}
      </label>

      <h2 className="slots-title">Zorunlu fotoğraflar</h2>
      <div className="slots slots-req">{SLOTS.filter((s) => s.required).map(renderSlot)}</div>
      <h2 className="slots-title">İsteğe bağlı <small>profil, alttan ve video benzerliği artırır</small></h2>
      <div className="slots slots-opt">{SLOTS.filter((s) => !s.required).map(renderSlot)}</div>

      <div className="upload-actions">
        {busy ? (
          <Progress step={busy.step} elapsed={elapsed} />
        ) : (
          <>
            <label className="option" title="Kafa derisi fotoğraftaki saç siluetine kadar büyütülür; kapalıyken saç yalnız doku olarak görünür">
              <input type="checkbox" checked={hair} onChange={(e) => setHair(e.target.checked)} />
              <span>
                <strong>Saç hacmi ekle</strong>
                <small>Profilde saçın hacmi fotoğraftaki gibi olur</small>
              </span>
            </label>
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
      <SavedModels enabled={!!backendOk && !busy} />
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
