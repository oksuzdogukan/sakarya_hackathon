import { useStore } from '../store'

/** Backend meta.json alanları (hepsi opsiyonel: eski kayıtlı modellerde bazıları yok). */
interface Meta {
  fit_error_px?: Record<string, number>
  silhouette_error_pct?: Record<string, [number | null, number | null]>
  video_frames?: { name: string; yaw_deg: number; fit_error_px: number }[]
  timings?: Record<string, number>
  warnings?: string[]
  photo_warnings?: Record<string, string[]>
  focal_mm?: number | null
  safe_mode?: boolean
  hair?: boolean
}

const POSE_LABEL: Record<string, string> = {
  front: 'Ön', right45: 'Sağ çapraz', left45: 'Sol çapraz', right90: 'Sağ profil', left90: 'Sol profil', bottom: 'Alttan',
}
const STEP_LABEL: Record<string, string> = {
  load: 'Fotoğrafları okuma', landmarks: 'Yüz noktaları', video: 'Video kareleri', focal: 'Odak tahmini',
  fit: '3D şekil', scale: 'Gerçek ölçek', hair: 'Saç hacmi', video_pose: 'Video hizalama', texture: 'Doku',
  export: 'GLB', debug: 'Kontrol görselleri', nostril: 'Burun altı şekli',
}
const pose = (k: string) => POSE_LABEL[k] ?? k
const deg = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(Math.round(x))}°`
const sec = (x: number) => `${x.toFixed(1)} sn`

/** Modelin nasıl üretildiği: kullanılan fotoğraflar, profil siluet, video kareleri, süreler ve uyarılar. */
export default function ModelInfo() {
  const model = useStore((s) => s.model)
  if (!model || model.source !== 'reconstruct' || !model.meta) return null
  const m = model.meta as Meta

  const photos = Object.keys(m.fit_error_px ?? {})
  const sil = Object.entries(m.silhouette_error_pct ?? {})
  // yüzü bulunamayan profil fotoğrafları fit'e girmez, yalnız siluet için kullanılır
  const silOnly = sil.map(([k]) => k).filter((k) => !photos.includes(k))
  const frames = m.video_frames ?? []
  const { total, ...steps } = m.timings ?? {}
  const warnings = [
    ...(m.warnings ?? []),
    ...Object.entries(m.photo_warnings ?? {}).flatMap(([k, ws]) => ws.map((w) => `${pose(k)}: ${w}`)),
  ]

  return (
    <details className="dropdown info-menu">
      <summary className={warnings.length ? 'has-warn' : ''}>
        ℹ Model bilgisi{warnings.length > 0 && <span className="info-badge">⚠ {warnings.length}</span>}
      </summary>
      <div className="dropdown-menu info-body">
        <dl className="info-list">
          {m.safe_mode && (
            <>
              <dt>Mod</dt>
              <dd className="warning">Güvenli mod (bazı ayrıntılar atlandı)</dd>
            </>
          )}
          <dt>Fotoğraflar</dt>
          <dd>
            {photos.map(pose).join(', ') || '—'}
            {silOnly.length > 0 && <small> + {silOnly.map(pose).join(', ')} (yalnız siluet)</small>}
          </dd>
          <dt>Profilden burun hattı</dt>
          <dd>
            {sil.length
              ? sil.map(([k, e]) => `${pose(k)} ${e[1] != null ? '✓' : '✗'}`).join(' · ')
              : 'Profil fotoğrafı kullanılmadı'}
          </dd>
          <dt>Video</dt>
          <dd className={frames.length ? 'good' : ''}>
            {frames.length
              ? `✓ ${frames.length} kare dokuya eklendi (${frames.map((f) => deg(f.yaw_deg)).join(', ')})`
              : 'Kullanılmadı'}
          </dd>
          {m.hair != null && (
            <>
              <dt>Saç hacmi</dt>
              <dd>{m.hair ? 'Eklendi' : 'Eklenmedi'}</dd>
            </>
          )}
          {m.focal_mm != null && (
            <>
              <dt>Odak</dt>
              <dd>{Math.round(m.focal_mm)} mm (fotoğraflardan tahmin)</dd>
            </>
          )}
          {total != null && (
            <>
              <dt>Üretim süresi</dt>
              <dd>
                <strong>{sec(total)}</strong>
                <small className="info-steps">
                  {Object.entries(steps).map(([k, v]) => `${STEP_LABEL[k] ?? k} ${sec(v)}`).join(' · ')}
                </small>
              </dd>
            </>
          )}
        </dl>
        {warnings.length > 0 && (
          <div className="info-warnings">
            <strong>Uyarılar</strong>
            <ul>{warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
          </div>
        )}
      </div>
    </details>
  )
}
