/**
 * Fark haritası: her vertex için öncesi→sonrası yer değişiminin orijinal yüzey normali
 * yönündeki bileşeni (mm). + = dışa/öne (kırmızı), − = içe/geriye (mavi).
 *
 * Doku üzerine YARI SAYDAM katman olarak çizilir: değişmeyen bölgeler tamamen
 * doğal görünür, değişim büyüdükçe renk koyulaşır. Kişi tanınır kalır.
 */
export const DIFF_RANGE_MM = 3
/** Bunun altındaki değişimler hiç boyanmaz. */
export const DIFF_MIN_MM = 0.1
const MAX_ALPHA = 0.8

const POS: [number, number, number] = [0.86, 0.11, 0.15]
const NEG: [number, number, number] = [0.13, 0.35, 0.86]

/** mm → [r, g, b, a]; a = değişimin büyüklüğüne göre opaklık. */
export function diffRGBA(mm: number): [number, number, number, number] {
  const c = mm >= 0 ? POS : NEG
  const t = Math.min(1, Math.max(0, (Math.abs(mm) - DIFF_MIN_MM) / (DIFF_RANGE_MM - DIFF_MIN_MM)))
  return [c[0], c[1], c[2], MAX_ALPHA * t ** 0.7]
}

/** GLB vertex sırasıyla RGBA (0..1) dizisi doldurur. En büyük farkı (mm) döner. */
export function diffColors(
  base: Float32Array,
  after: Float32Array,
  baseNormals: Float32Array,
  g2f: Uint32Array,
  out: Float32Array,
): number {
  let maxAbs = 0
  for (let i = 0; i < g2f.length; i++) {
    const f = g2f[i] * 3
    const d =
      ((after[f] - base[f]) * baseNormals[f] +
        (after[f + 1] - base[f + 1]) * baseNormals[f + 1] +
        (after[f + 2] - base[f + 2]) * baseNormals[f + 2]) * 1000
    maxAbs = Math.max(maxAbs, Math.abs(d))
    const c = diffRGBA(d)
    out.set(c, i * 4)
  }
  return maxAbs
}

/** Legend için CSS gradyanı (ortası saydam = "değişim yok", ten görünür). */
export function diffGradientCss(): string {
  const stops = [-1, -0.5, 0, 0.5, 1].map((t) => {
    const [r, g, b, a] = diffRGBA(t * DIFF_RANGE_MM)
    return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${a.toFixed(2)}) ${((t + 1) / 2) * 100}%`
  })
  return `linear-gradient(90deg, ${stops.join(', ')}), #d9b8a3`
}
