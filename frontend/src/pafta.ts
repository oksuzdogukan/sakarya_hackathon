import { capture } from './capture'
import { useStore } from './store'
import { VIEWS } from './views'
import { TOOLS, deform } from './deform/tools'
import { MEASURES, measure } from './deform/measure'
import { fmt } from './components/ToolPanel'

const ASPECT = 4 / 5
const TILE_W = 380
const TILE_H = TILE_W / ASPECT
const PAD = 28
const LABEL_W = 120
const HEADER_H = 110
const COL_HEAD_H = 40
const FOOTER_H = 230

const INK = '#12323c', MUTED = '#5b6f75', LINE = '#d6dfe1', BEFORE = '#5b6f75', AFTER = '#14a37f'

/** 6 görünüm × öncesi/sonrası paftasını tek canvas'ta üretir. */
export function buildPafta(): HTMLCanvasElement {
  const render = capture.renderTile
  const { model, prep, committed } = useStore.getState()
  if (!render || !model || !prep) throw new Error('Model hazır değil')
  // Not: düğmeye basıldığında kaydırıcı bırakılmış olur, yani sahnedeki değerler = committed.

  const W = PAD * 2 + LABEL_W + VIEWS.length * TILE_W
  const H = PAD * 2 + HEADER_H + COL_HEAD_H + 2 * TILE_H + FOOTER_H
  const cv = document.createElement('canvas')
  cv.width = W
  cv.height = H
  const ctx = cv.getContext('2d')!
  ctx.fillStyle = '#fff'
  ctx.fillRect(0, 0, W, H)

  // Başlık
  ctx.fillStyle = INK
  ctx.font = '700 34px system-ui, -apple-system, Segoe UI, sans-serif'
  ctx.fillText('Burun Simülasyonu — Öncesi / Sonrası', PAD, PAD + 40)
  ctx.font = '400 18px system-ui, -apple-system, Segoe UI, sans-serif'
  ctx.fillStyle = MUTED
  const date = new Date().toLocaleString('tr-TR')
  ctx.fillText(`Model: ${model.id}   ·   ${date}   ·   Simülasyondur; cerrahi sonuç garantisi değildir.`, PAD, PAD + 76)

  const gx = PAD + LABEL_W
  const gy = PAD + HEADER_H

  // Sütun başlıkları
  ctx.font = '600 20px system-ui, -apple-system, Segoe UI, sans-serif'
  ctx.fillStyle = INK
  ctx.textAlign = 'center'
  VIEWS.forEach((v, i) => ctx.fillText(`${v.label} (${v.angle})`, gx + i * TILE_W + TILE_W / 2, gy + 26))
  ctx.textAlign = 'left'

  // Kareler: her görünüm sabit kamerayla, öncesi ve sonrası ayrı katmandan çizilir.
  const rows: ['before' | 'after', string, string][] = [['before', 'ÖNCESİ', BEFORE], ['after', 'SONRASI', AFTER]]
  rows.forEach(([which, label, color], r) => {
    const y = gy + COL_HEAD_H + r * TILE_H
    ctx.fillStyle = color
    roundRect(ctx, PAD, y + TILE_H / 2 - 22, LABEL_W - 16, 44, 8)
    ctx.fill()
    ctx.fillStyle = '#fff'
    ctx.font = '700 18px system-ui, -apple-system, Segoe UI, sans-serif'
    ctx.textAlign = 'center'
    ctx.fillText(label, PAD + (LABEL_W - 16) / 2, y + TILE_H / 2 + 6)
    ctx.textAlign = 'left'
    VIEWS.forEach((v, i) => {
      const tile = render(v.id, which, ASPECT)
      ctx.drawImage(tile, gx + i * TILE_W + 2, y + 2, TILE_W - 4, TILE_H - 4)
    })
  })
  ctx.strokeStyle = LINE
  ctx.lineWidth = 2
  for (let i = 0; i <= VIEWS.length; i++) {
    ctx.beginPath(); ctx.moveTo(gx + i * TILE_W, gy + COL_HEAD_H); ctx.lineTo(gx + i * TILE_W, gy + COL_HEAD_H + 2 * TILE_H); ctx.stroke()
  }
  for (let r = 0; r <= 2; r++) {
    ctx.beginPath(); ctx.moveTo(gx, gy + COL_HEAD_H + r * TILE_H); ctx.lineTo(W - PAD, gy + COL_HEAD_H + r * TILE_H); ctx.stroke()
  }

  // Alt bilgi: değişiklikler + ölçümler
  const fy = gy + COL_HEAD_H + 2 * TILE_H + 40
  ctx.fillStyle = INK
  ctx.font = '700 22px system-ui, -apple-system, Segoe UI, sans-serif'
  ctx.fillText('Uygulanan değişiklikler', PAD, fy)
  ctx.fillText('Ölçümler (öncesi → sonrası)', PAD + W / 2, fy)
  ctx.font = '400 19px system-ui, -apple-system, Segoe UI, sans-serif'
  const changed = TOOLS.filter((t) => committed[t.id] !== 0)
  if (!changed.length) {
    ctx.fillStyle = MUTED
    ctx.fillText('Değişiklik yok', PAD, fy + 36)
  }
  changed.forEach((t, i) => {
    const col = Math.floor(i / 4), row = i % 4
    ctx.fillStyle = INK
    ctx.fillText(`${t.label}: ${fmt(committed[t.id], t.unit)}`, PAD + col * (W / 4), fy + 36 + row * 32)
  })
  const mb = measure(model.base, model.topo)
  const ma = measure(deform(model.base, prep, committed), model.topo)
  MEASURES.forEach((m, i) => {
    const col = Math.floor(i / 3), row = i % 3
    const d = ma[m.id] - mb[m.id]
    const x = PAD + W / 2 + col * (W / 4), yy = fy + 36 + row * 32
    ctx.fillStyle = m.color
    ctx.fillRect(x, yy - 14, 14, 14)
    ctx.fillStyle = INK
    ctx.fillText(
      `${m.label}: ${mb[m.id].toFixed(1)} → ${ma[m.id].toFixed(1)} ${m.unit} (${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(1)})`,
      x + 22, yy,
    )
  })

  return cv
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
}
