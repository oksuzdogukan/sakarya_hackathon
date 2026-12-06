import { create } from 'zustand'
import type { HeadModel } from './model/loadModel'
import { prepareNose, type NosePrep } from './deform/weights'
import { TOOLS, ZERO_VALUES, type ToolId, type ToolValues } from './deform/tools'
import type { ViewId } from './views'

export type CompareMode = 'edit' | 'side' | 'curtain'

interface State {
  model: HeadModel | null
  prep: NosePrep | null
  /** Yüklemeden modelin ekranda görünmesine kadar geçen süre (ms). */
  genTimeMs: number | null

  values: ToolValues          // anlık (kaydırıcı sürüklenirken)
  committed: ToolValues       // son kaydedilen durum
  past: ToolValues[]
  future: ToolValues[]

  activeTool: ToolId | null
  view: ViewId
  viewNonce: number           // aynı görünüme tekrar basınca da kamera dönsün
  mode: CompareMode
  curtain: number             // 0..1 perde çizgisi konumu
  showMeasures: boolean       // 3D ölçüm çizgileri
  showDiff: boolean           // "sonrası" modelinde mm fark haritası
  toggleMeasures: () => void
  toggleDiff: () => void

  /** Kayıtlı modelin adı (kullanıcı verir). */
  modelName: string
  setModelName: (n: string) => void
  /** initial: kayıtlı modelden geri yüklenen araç değerleri. */
  setModel: (m: HeadModel, genTimeMs: number | null, initial?: Partial<ToolValues>, name?: string) => void
  clearModel: () => void
  setValue: (id: ToolId, v: number) => void
  commit: () => void
  undo: () => void
  redo: () => void
  reset: () => void
  selectTool: (id: ToolId) => void
  setView: (v: ViewId) => void
  setMode: (m: CompareMode) => void
  setCurtain: (x: number) => void
}

/** Kayıttan gelen değerleri bilinen araçlara ve güncel aralıklara sınırla. */
function fromSaved(v?: Partial<ToolValues>): ToolValues {
  const out = { ...ZERO_VALUES }
  if (!v) return out
  for (const t of TOOLS) {
    const x = Number(v[t.id])
    if (Number.isFinite(x)) out[t.id] = Math.min(t.max, Math.max(t.min, Math.round(x / t.step) * t.step))
  }
  return out
}

const same = (a: ToolValues, b: ToolValues) => TOOLS.every((t) => a[t.id] === b[t.id])

export const useStore = create<State>((set, get) => ({
  model: null,
  prep: null,
  genTimeMs: null,
  values: { ...ZERO_VALUES },
  committed: { ...ZERO_VALUES },
  past: [],
  future: [],
  activeTool: null,
  view: 'front',
  viewNonce: 0,
  mode: 'edit',
  curtain: 0.5,
  showMeasures: false,
  showDiff: false,
  toggleMeasures: () => set({ showMeasures: !get().showMeasures }),
  toggleDiff: () => set({ showDiff: !get().showDiff }),

  modelName: '',
  setModelName: (modelName) => set({ modelName }),
  setModel: (model, genTimeMs, initial, name = '') => {
    const start = fromSaved(initial)
    set({
      model,
      prep: prepareNose(model),
      genTimeMs,
      modelName: name,
      values: { ...start },
      committed: { ...start },
      past: [],
      future: [],
      activeTool: null,
      view: 'front',
      viewNonce: get().viewNonce + 1,
      mode: 'edit',
    })
  },
  clearModel: () => set({ model: null, prep: null, genTimeMs: null, modelName: '' }),

  setValue: (id, v) => set({ values: { ...get().values, [id]: v } }),
  commit: () => {
    const { values, committed, past } = get()
    if (same(values, committed)) return
    set({ past: [...past, committed].slice(-100), committed: { ...values }, future: [] })
  },
  undo: () => {
    const { past, committed, future } = get()
    if (!past.length) return
    const prev = past[past.length - 1]
    set({ past: past.slice(0, -1), future: [committed, ...future], committed: prev, values: { ...prev } })
  },
  redo: () => {
    const { past, committed, future } = get()
    if (!future.length) return
    const next = future[0]
    set({ past: [...past, committed], future: future.slice(1), committed: next, values: { ...next } })
  },
  reset: () => {
    const { committed, past } = get()
    if (same(committed, ZERO_VALUES)) return
    set({ past: [...past, committed], future: [], committed: { ...ZERO_VALUES }, values: { ...ZERO_VALUES } })
  },

  selectTool: (id) => {
    const tool = TOOLS.find((t) => t.id === id)!
    set({ activeTool: id, view: tool.refView, viewNonce: get().viewNonce + 1 })
  },
  setView: (view) => set({ view, viewNonce: get().viewNonce + 1 }),
  setMode: (mode) => set({ mode }),
  setCurtain: (curtain) => set({ curtain: Math.min(1, Math.max(0, curtain)) }),
}))
