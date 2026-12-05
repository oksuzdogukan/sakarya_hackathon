import type { AnchorName, Topology } from '../model/loadModel'

export type MeasureId = 'nasofrontal' | 'nasolabial' | 'tipProjection' | 'noseLength' | 'alarWidth'

export interface MeasureDef {
  id: MeasureId
  label: string
  unit: 'mm' | '°'
  color: string
  view: string
  hint: string
}

/** Rapor 6.2.4: yandan açılar/uzunluklar, önden genişlik. Renkler 3D çizgilerle aynı. */
export const MEASURES: MeasureDef[] = [
  { id: 'nasofrontal', label: 'Alın–burun açısı', unit: '°', color: '#2563eb', view: 'Profil', hint: 'Alın–kök–uç arasındaki açı (yan düzlemde)' },
  { id: 'nasolabial', label: 'Burun–dudak açısı', unit: '°', color: '#ea580c', view: 'Profil', hint: 'Kolumella ile üst dudak arasındaki açı (yan düzlemde)' },
  { id: 'tipProjection', label: 'Burun ucu çıkıklığı', unit: 'mm', color: '#9333ea', view: 'Profil', hint: 'Kanat dibinden burun ucuna uzaklık' },
  { id: 'noseLength', label: 'Burun uzunluğu', unit: 'mm', color: '#0d9488', view: 'Profil', hint: 'Kökten (nasion) uca uzaklık' },
  { id: 'alarWidth', label: 'Kanat genişliği', unit: 'mm', color: '#16a34a', view: 'Ön, alt', hint: 'İki kanadın en geniş noktaları arası' },
]

export type Measures = Record<MeasureId, number>

type V3 = [number, number, number]

const get = (pos: Float32Array, i: number): V3 => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]

/** Yan (sagital) düzlemde b köşesindeki açı (derece): sadece y,z kullanılır. */
function sagittalAngle(a: V3, b: V3, c: V3) {
  const u = [a[1] - b[1], a[2] - b[2]]
  const v = [c[1] - b[1], c[2] - b[2]]
  const cos = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(u[0], u[1]) * Math.hypot(v[0], v[1]))
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI
}
const dist = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000

export function anchorPoints(pos: Float32Array, topo: Topology): Record<AnchorName, V3> & { alarCrease: V3 } {
  const A = Object.fromEntries(
    Object.entries(topo.anchors).map(([k, i]) => [k, get(pos, i)]),
  ) as Record<AnchorName, V3>
  const l = A.alar_crease_l, r = A.alar_crease_r
  return { ...A, alarCrease: [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2] }
}

export function measure(pos: Float32Array, topo: Topology): Measures {
  const A = anchorPoints(pos, topo)
  return {
    nasofrontal: sagittalAngle(A.glabella, A.nasion, A.pronasale),
    nasolabial: sagittalAngle(A.columella, A.subnasale, A.labrale_sup),
    tipProjection: dist(A.alarCrease, A.pronasale),
    noseLength: dist(A.nasion, A.pronasale),
    alarWidth: dist(A.alar_l, A.alar_r),
  }
}

/** 3D çizgi parçaları: [başlangıç, bitiş, renk]. Orta çizgi gri. */
export function measureSegments(pos: Float32Array, topo: Topology): [V3, V3, string][] {
  const A = anchorPoints(pos, topo)
  const c = Object.fromEntries(MEASURES.map((m) => [m.id, m.color])) as Record<MeasureId, string>
  return [
    [A.glabella, A.nasion, c.nasofrontal],
    [A.nasion, A.pronasale, c.noseLength],
    [A.columella, A.subnasale, c.nasolabial],
    [A.subnasale, A.labrale_sup, c.nasolabial],
    [A.alarCrease, A.pronasale, c.tipProjection],
    [A.alar_l, A.alar_r, c.alarWidth],
    [[A.glabella[0], A.glabella[1] + 0.02, A.glabella[2]], [A.labrale_sup[0], A.labrale_sup[1] - 0.03, A.labrale_sup[2]], '#94a3b8'],
  ]
}
