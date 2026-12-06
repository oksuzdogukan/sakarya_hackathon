/**
 * Tarayıcıda hızlı ön kontrol (backend /check'e ek): çözünürlük, parlaklık, bulanıklık.
 * Yüz bulma ve poz kontrolü backend'de (MediaPipe) yapılır.
 */
export interface LocalCheck {
  warnings: string[]
  width: number
  height: number
  /** false: tarayıcı bu dosyayı gösteremiyor (ör. Chrome'da HEIC); kontrol sunucuda yapılır. */
  previewable: boolean
}

/** iPhone fotoğrafları (HEIC/HEIF). Chrome'da file.type boş gelebilir, uzantıya da bakılır. */
export const isHeic = (file: File) =>
  /image\/hei[cf]/i.test(file.type) || /\.(heic|heif)$/i.test(file.name)

export async function localPhotoCheck(file: File): Promise<LocalCheck> {
  const heic = isHeic(file)
  if (!heic && !file.type.startsWith('image/')) {
    return { warnings: ['Bu dosya bir fotoğraf değil. Lütfen JPG, PNG ya da HEIC yükleyin.'], width: 0, height: 0, previewable: false }
  }
  let bmp: ImageBitmap
  try {
    bmp = await createImageBitmap(file)
  } catch {
    // Chrome HEIC açamaz (Safari açar). Dosya bozuk değil; kontrolü sunucu yapar.
    if (heic) return { warnings: [], width: 0, height: 0, previewable: false }
    return { warnings: ['Fotoğraf açılamadı. Farklı bir dosya deneyin (JPG/PNG/HEIC).'], width: 0, height: 0, previewable: false }
  }
  const warnings: string[] = []
  const { width, height } = bmp
  // Yalnız çözünürlük; yüzün kadraja oranını backend /check ölçer.
  if (Math.min(width, height) < 400) warnings.push('Fotoğrafın çözünürlüğü çok düşük. Telefon kamerasıyla çekilmiş orijinal fotoğrafı yükleyin.')

  const S = 256
  const scale = S / Math.max(width, height)
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale))
  const cv = new OffscreenCanvas(w, h)
  const ctx = cv.getContext('2d')!
  ctx.drawImage(bmp, 0, 0, w, h)
  bmp.close()
  const { data } = ctx.getImageData(0, 0, w, h)
  const g = new Float32Array(w * h)
  let sum = 0
  for (let i = 0; i < w * h; i++) {
    g[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]
    sum += g[i]
  }
  const mean = sum / (w * h)
  if (mean < 60) warnings.push('Fotoğraf çok karanlık. Daha aydınlık ve eşit ışıkta çekilmeli.')
  if (mean > 215) warnings.push('Fotoğraf çok parlak. Doğrudan ışık ya da flaş olmadan çekilmeli.')

  // Laplacian varyansı (orta bölge): düşükse bulanık.
  let n = 0, ls = 0, ls2 = 0
  for (let y = Math.floor(h * 0.2); y < h * 0.8; y++) {
    for (let x = Math.floor(w * 0.2); x < w * 0.8; x++) {
      const i = y * w + x
      const l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]
      ls += l; ls2 += l * l; n++
    }
  }
  const variance = ls2 / n - (ls / n) ** 2
  if (variance < 20) warnings.push('Fotoğraf bulanık görünüyor. Telefon sabit tutulup netlenerek yeniden çekilmeli.')

  return { warnings, width, height, previewable: true }
}
