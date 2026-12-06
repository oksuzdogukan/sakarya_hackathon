/**
 * Backend sözleşmesi (arkadaşın prompt'undaki ile aynı):
 *   GET  /health
 *   POST /check        multipart: photo, pose            → CheckResult
 *   POST /reconstruct  multipart: front,right45,left45 (+ right90,left90,bottom,video) → ReconstructResult
 * GLB, tools/flame_glb.write_glb ile yazılmalı (aynı FLAME topolojisi).
 */
// Build (npm run build) FastAPI'den aynı adresten sunulur → API her zaman sayfanın kendi adresi;
// .env'deki IP değişse de bozulmaz. Geliştirmede (npm run dev, :5173) VITE_API_URL kullanılır.
const sameOrigin = /^https?:$/.test(window.location.protocol) ? window.location.origin : undefined
export const API_URL: string | undefined = import.meta.env.PROD
  ? sameOrigin
  : (import.meta.env.VITE_API_URL as string | undefined) || undefined

/** bottom: alttan çekim (baş geriye eğik, burun delikleri görünür). */
export type PoseId = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'bottom'

export interface CheckResult {
  ok: boolean
  warnings: string[]
  yaw_deg?: number
}

export interface ReconstructResult {
  id: string
  glb_url: string
  texture_url?: string
  meta: {
    units?: 'm'
    timings?: Record<string, number>
    warnings?: string[]
    [k: string]: unknown
  }
}

const url = (p: string) => new URL(p, API_URL).toString()

const NETWORK_ERROR = 'Sunucuya ulaşılamadı. Sunucunun açık olduğundan emin olup tekrar deneyin.'

/** fetch; ağ hatasında tarayıcının "Failed to fetch" mesajı yerine Türkçe, teknik olmayan açıklama. */
async function request(input: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init)
  } catch (e) {
    if ((e as Error)?.name === 'AbortError') throw e
    throw new Error(NETWORK_ERROR)
  }
}

export async function health(): Promise<boolean> {
  if (!API_URL) return false
  try {
    const ctl = new AbortController()
    const t = setTimeout(() => ctl.abort(), 2000)
    const r = await fetch(url('/health'), { signal: ctl.signal })
    clearTimeout(t)
    return r.ok
  } catch {
    return false
  }
}

export async function checkPhoto(photo: File, pose: PoseId): Promise<CheckResult> {
  const fd = new FormData()
  fd.append('photo', photo)
  fd.append('pose', pose)
  const r = await fetch(url('/check'), { method: 'POST', body: fd })
  if (!r.ok) throw new Error(`Kontrol başarısız (${r.status})`)
  return r.json()
}

/** opts.hair: saç hacmi eklensin mi (verilmezse sunucu varsayılanı). */
export async function reconstruct(
  files: Partial<Record<PoseId | 'video', File>>,
  opts: { hair?: boolean } = {},
): Promise<ReconstructResult & { glbAbsUrl: string }> {
  const fd = new FormData()
  for (const [k, f] of Object.entries(files)) if (f) fd.append(k, f)
  if (opts.hair !== undefined) fd.append('hair', opts.hair ? '1' : '0')
  const r = await request(url('/reconstruct'), { method: 'POST', body: fd })
  if (!r.ok) {
    let msg = `Model üretilemedi (${r.status})`
    try {
      const j = await r.json()
      if (j?.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* yanıt JSON değil */ }
    throw new Error(msg)
  }
  const res: ReconstructResult = await r.json()
  return { ...res, glbAbsUrl: url(res.glb_url) }
}

/** Sunucuda kayıtlı model (outputs/<id>/). Yalnız bu bilgisayarda durur. */
export interface SavedModel {
  id: string
  name: string
  created_at: string
  glb_url: string
  thumb_url: string | null
  edits: Record<string, number>
  warnings: string[]
  meta?: ReconstructResult['meta']
}

async function jsonOrThrow<T>(r: Response, fallback: string): Promise<T> {
  if (!r.ok) {
    let msg = `${fallback} (${r.status})`
    try {
      const j = await r.json()
      if (typeof j?.detail === 'string') msg = j.detail
    } catch { /* yanıt JSON değil */ }
    throw new Error(msg)
  }
  return r.json()
}

export const absUrl = (p: string) => url(p)

export async function listModels(): Promise<SavedModel[]> {
  return jsonOrThrow(await request(url('/models')), 'Kayıtlı modeller alınamadı')
}

export async function getModel(id: string): Promise<SavedModel> {
  return jsonOrThrow(await request(url(`/models/${id}`)), 'Model açılamadı')
}

export async function updateModel(id: string, patch: { name?: string; edits?: Record<string, number> }): Promise<SavedModel> {
  const r = await request(url(`/models/${id}`), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
  return jsonOrThrow(r, 'Model kaydedilemedi')
}

export async function deleteModel(id: string): Promise<void> {
  await jsonOrThrow(await request(url(`/models/${id}`), { method: 'DELETE' }), 'Model silinemedi')
}
