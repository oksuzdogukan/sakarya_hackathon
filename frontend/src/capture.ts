import type { ViewId } from './views'

/** Canvas içindeki Capturer bileşeninin kaydettiği yakalama fonksiyonu (Canvas dışından çağrılır). */
export const capture: {
  renderTile: null | ((view: ViewId, which: 'before' | 'after', aspect: number) => HTMLCanvasElement)
} = { renderTile: null }
