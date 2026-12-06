import type { NosePrep } from './weights'
import type { ViewId } from '../views'
import { funRange } from '../fun/presets'

export type ToolId = 'hump' | 'tipProjection' | 'tipRotation' | 'tipWidth' | 'alarBase' | 'dorsumWidth'

export interface ToolDef {
  id: ToolId
  label: string
  hint: string
  unit: 'mm' | '°'
  min: number
  max: number
  step: number
  refView: ViewId
}

/** Rapor Bölüm 6'daki 6 temel araç. Aralıklar −8…+8, 1'er adım. */
export const TOOLS: ToolDef[] = [
  { id: 'hump', label: 'Burun sırtı kemeri', hint: 'Yandan görünen kemeri azaltır (−) ya da artırır (+)', unit: 'mm', min: -8, max: 8, step: 1, refView: 'r90' },
  { id: 'tipProjection', label: 'Burun ucu çıkıklığı', hint: 'Burun ucunu öne (+) ya da geriye (−) alır', unit: 'mm', min: -8, max: 8, step: 1, refView: 'r90' },
  { id: 'tipRotation', label: 'Burun ucu kalkıklığı', hint: 'Burun ucunu yukarı (+) kaldırır ya da aşağı (−) indirir', unit: '°', min: -8, max: 8, step: 1, refView: 'r90' },
  { id: 'tipWidth', label: 'Burun ucu genişliği', hint: 'Burun ucunu inceltir (−) ya da genişletir (+)', unit: 'mm', min: -8, max: 8, step: 1, refView: 'front' },
  { id: 'alarBase', label: 'Kanat tabanı genişliği', hint: 'Kanatların yüze birleştiği genişlik', unit: 'mm', min: -8, max: 8, step: 1, refView: 'bottom' },
  { id: 'dorsumWidth', label: 'Burun sırtı genişliği', hint: 'Önden bakışta sırt çizgisinin genişliği', unit: 'mm', min: -8, max: 8, step: 1, refView: 'front' },
]

export type ToolValues = Record<ToolId, number>

export const ZERO_VALUES: ToolValues = {
  hump: 0, tipProjection: 0, tipRotation: 0, tipWidth: 0, alarBase: 0, dorsumWidth: 0,
}

export const isZero = (v: ToolValues) => TOOLS.every((t) => v[t.id] === 0)

/** Kaydırıcı aralığı: normal modda rapordaki aralık, eğlence modunda geniş aralık. */
export function toolRange(t: ToolDef, funMode: boolean, prep: NosePrep | null): { min: number; max: number } {
  return funMode ? funRange(t, prep) : { min: t.min, max: t.max }
}

/** Değerleri normal (rapor) aralıklarına sınırlar. */
export function clampToNormal(v: ToolValues): ToolValues {
  const out = { ...v }
  for (const t of TOOLS) out[t.id] = Math.min(t.max, Math.max(t.min, v[t.id]))
  return out
}

const MM = 0.001

/**
 * base (FLAME sırası, metre) + araç değerleri → deforme pozisyonlar.
 * Önce ötelemeler (kemer, uç çıkıklığı, genişlikler) toplanır, sonra uç kalkıklığı
 * için ağırlıklı açıyla pivot etrafında x ekseninde döndürülür.
 */
export function deform(base: Float32Array, prep: NosePrep, v: ToolValues, out?: Float32Array): Float32Array {
  const res = out ?? new Float32Array(base.length)
  res.set(base)
  const { w, x0, dorsumNormal: dn, pivot, calib } = prep

  const hump = v.hump * MM
  const proj = v.tipProjection * MM
  const sTip = (v.tipWidth * MM) / 2 / calib.tipWidth
  const sAlar = (v.alarBase * MM) / 2 / calib.alarBase
  const sDors = (v.dorsumWidth * MM) / 2 / calib.dorsumWidth
  const theta = (v.tipRotation * Math.PI) / 180

  for (const i of prep.ids) {
    const k = i * 3
    const lx = base[k] - x0
    // x ölçekleri (orta çizgiye göre simetrik)
    res[k] += lx * (sTip * w.tipWidth[i] + sAlar * w.alarBase[i] + sDors * w.dorsumWidth[i])
    // kemer: sırta dik yönde
    const h = hump * w.hump[i]
    res[k + 1] += h * dn[1]
    res[k + 2] += h * dn[2] + proj * w.tip[i]
    // uç kalkıklığı: +θ → uç yukarı
    if (theta !== 0 && w.rot[i] > 1e-4) {
      const a = -theta * w.rot[i]
      const y = res[k + 1] - pivot[1], z = res[k + 2] - pivot[2]
      const c = Math.cos(a), s = Math.sin(a)
      res[k + 1] = pivot[1] + y * c - z * s
      res[k + 2] = pivot[2] + y * s + z * c
    }
  }
  return res
}
