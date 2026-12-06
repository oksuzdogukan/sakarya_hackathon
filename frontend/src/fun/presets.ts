import type { NosePrep } from '../deform/weights'
import type { ToolDef, ToolId, ToolValues } from '../deform/tools'

/**
 * Eğlence modunda araç aralıkları. Gerçekçi değil, gösteri amaçlı.
 * Genişlik araçlarının alt sınırı ayrıca modele göre daraltılır (funRange).
 */
export const FUN_RANGE: Record<ToolId, { min: number; max: number }> = {
  hump: { min: -10, max: 15 },
  tipProjection: { min: -10, max: 60 },
  tipRotation: { min: -40, max: 45 },
  tipWidth: { min: -4, max: 20 },
  alarBase: { min: -4, max: 20 },
  dorsumWidth: { min: -4, max: 20 },
  radix: { min: -8, max: 15 },
  noseLength: { min: -10, max: 15 }, // üstünde taban dudağa katlanıyor
  alarFlare: { min: -4, max: 20 },
}

const WIDTH_CALIB: Partial<Record<ToolId, keyof NosePrep['calib']>> = {
  tipWidth: 'tipWidth', alarBase: 'alarBase', dorsumWidth: 'dorsumWidth', alarFlare: 'alarFlare',
}

/**
 * Genişlik araçlarında ölçek katsayısı −1'e yaklaşırsa burun kendi içine katlanır;
 * alt sınır modelin kalibrasyonunun %60'ı ile sınırlanır (mm).
 */
export function funRange(t: ToolDef, prep: NosePrep | null): { min: number; max: number } {
  const r = FUN_RANGE[t.id]
  const c = WIDTH_CALIB[t.id]
  if (!c || !prep) return r
  const safeMin = -0.6 * 2 * prep.calib[c] * 1000
  return { min: Math.max(r.min, Math.ceil(safeMin / t.step) * t.step), max: r.max }
}

export interface Preset {
  id: string
  label: string
  emoji: string
  values: Partial<ToolValues> | 'random'
}

export const PRESETS: Preset[] = [
  { id: 'pinokyo', label: 'Pinokyo', emoji: '🤥', values: { tipProjection: 55, tipWidth: -1 } },
  { id: 'domuzcuk', label: 'Domuzcuk', emoji: '🐷', values: { tipRotation: 40, alarBase: 12, tipWidth: 8, tipProjection: -4 } },
  { id: 'kartal', label: 'Kartal', emoji: '🦅', values: { hump: 12, tipRotation: -35, tipProjection: 14 } },
  { id: 'patates', label: 'Patates', emoji: '🥔', values: { tipWidth: 14, alarBase: 12, dorsumWidth: 8, tipProjection: 4 } },
  { id: 'rastgele', label: 'Rastgele', emoji: '🎲', values: 'random' },
]
