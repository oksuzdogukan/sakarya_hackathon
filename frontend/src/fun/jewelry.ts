import * as THREE from 'three'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import type { HeadModel } from '../model/loadModel'
import type { NosePrep } from '../deform/weights'

export type JewelryKind = 'none' | 'hizma'
/** sol/sag: kişinin solu/sağı (sol = +x), burun kanadı. */
export type JewelryPlace = 'sol' | 'sag' | 'septum'
export type Metal = 'altin' | 'gumus'

export interface Jewelry {
  kind: JewelryKind
  place: JewelryPlace
  metal: Metal
}

export const NO_JEWELRY: Jewelry = { kind: 'none', place: 'sol', metal: 'altin' }

export const METALS: Record<Metal, { label: string; color: string }> = {
  altin: { label: 'Altın', color: '#e0b04f' },
  gumus: { label: 'Gümüş', color: '#dfe3e8' },
}

const MM = 0.001
/** Boyutlar (m). Model metrik olduğu için takı gerçek boyutta görünür. */
const SIZE = {
  alaRingR: 5 * MM, alaTube: 0.6 * MM,
  septumRingR: 4.5 * MM, septumTube: 0.7 * MM,
  beadR: 1.2 * MM,
  /** Halkanın delme noktasındaki eğimi: 0 = halka normal yönünde dışarı taşar, büyüdükçe kanada sarılır. */
  alaHugAngle: (30 * Math.PI) / 180,
  /** Septum halkasının üst ucu yüzeyin ne kadar içinden geçer (halka burnun altından ~5 mm sarkar). */
  septumDepth: 4 * MM,
}

interface Anchor {
  vid: number
  /** vid'i içeren üçgenler (FLAME indeksleri, düz dizi). Normal bunlardan hesaplanır. */
  faces: Uint32Array
}
export type JewelryAnchors = Record<JewelryPlace, Anchor>

type V3 = [number, number, number]

function faceNormalSum(pos: Float32Array, faces: Uint32Array, out = new THREE.Vector3()): THREE.Vector3 {
  out.set(0, 0, 0)
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i] * 3, b = faces[i + 1] * 3, c = faces[i + 2] * 3
    const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2]
    const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2]
    out.x += e1y * e2z - e1z * e2y
    out.y += e1z * e2x - e1x * e2z
    out.z += e1x * e2y - e1y * e2x
  }
  return out.normalize()
}

function ringFaces(flameFaces: Uint32Array, vid: number): Uint32Array {
  const out: number[] = []
  for (let i = 0; i < flameFaces.length; i += 3) {
    if (flameFaces[i] === vid || flameFaces[i + 1] === vid || flameFaces[i + 2] === vid) {
      out.push(flameFaces[i], flameFaces[i + 1], flameFaces[i + 2])
    }
  }
  return Uint32Array.from(out)
}

const cache = new WeakMap<HeadModel, JewelryAnchors>()

/**
 * Takı noktaları (model başına bir kez):
 * - sol: burun kanadının dış yüzünde, alar_l ile burun ucu arasında, DIŞA bakan vertex
 *   (FLAME burun maskesi burun deliğinin iç yüzeyini de içerir, onlar normal ile elenir).
 * - sag: sol noktanın ayna eşi (simetri).
 * - septum: orta çizgide, columella–subnasale ortasına en yakın, aşağı bakan vertex.
 */
export function getJewelryAnchors(model: HeadModel, prep: NosePrep): JewelryAnchors {
  const hit = cache.get(model)
  if (hit) return hit
  const { base, topo, flameFaces } = model
  const { A, x0, halfW } = prep
  const P = (i: number): V3 => [base[i * 3], base[i * 3 + 1], base[i * 3 + 2]]
  const d2 = (p: V3, q: V3) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
  const ids = topo.nose_ids
  const nrm = (vid: number) => faceNormalSum(base, ringFaces(flameFaces, vid))

  const side = Math.sign(A.alar_l[0] - x0) || 1
  const alaTarget: V3 = [0, 1, 2].map((k) => A.alar_l[k] + 0.25 * (A.pronasale[k] - A.alar_l[k])) as V3
  let best = -1, bestD = Infinity
  for (const i of ids) {
    const p = P(i)
    if ((p[0] - x0) * side < 0.3 * halfW) continue
    const d = d2(p, alaTarget)
    if (d >= bestD) continue
    if (nrm(i).x * side < 0.6) continue   // dışa (yana) bakmıyor: burun deliği içi
    best = i
    bestD = d
  }
  if (best < 0) best = topo.anchors.alar_l

  const septumTarget: V3 = [0, 1, 2].map((k) => (A.columella[k] + A.subnasale[k]) / 2) as V3
  let sep = -1
  bestD = Infinity
  for (const i of ids) {
    const p = P(i)
    if (Math.abs(p[0] - x0) > 0.1 * halfW) continue
    const d = d2(p, septumTarget)
    if (d >= bestD) continue
    if (nrm(i).y > -0.4) continue   // aşağı bakmıyor
    sep = i
    bestD = d
  }
  if (sep < 0) sep = topo.anchors.columella

  const mk = (vid: number): Anchor => ({ vid, faces: ringFaces(flameFaces, vid) })
  const left = mk(best)
  const right = mk(topo.mirror_map[best])
  const anchors: JewelryAnchors = {
    sol: side > 0 ? left : right,
    sag: side > 0 ? right : left,
    septum: mk(sep),
  }
  cache.set(model, anchors)
  return anchors
}

/** Metal yansımaları için yerel (indirme gerektirmeyen) ortam haritası. Yalnız takı malzemelerinde kullanılır. */
export function makeJewelryEnv(gl: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const pm = new THREE.PMREMGenerator(gl)
  const room = new RoomEnvironment()
  const rt = pm.fromScene(room, 0.04)
  room.dispose()
  pm.dispose()
  return rt
}

/**
 * Takı nesnesini kurar. Tüm parçalar grubun yerel çerçevesinde durur, yerleşimi placeJewelry yapar.
 * Halka: yerel XY düzleminde, merkez orijinde; yerel +Y ucu delme noktası.
 */
export function buildJewelry(j: Jewelry, env: THREE.Texture | null): THREE.Group | null {
  if (j.kind === 'none') return null
  const g = new THREE.Group()
  g.name = `burun_takisi_${j.kind}_${j.place}`
  const metal = new THREE.MeshStandardMaterial({
    color: METALS[j.metal].color, metalness: 1, roughness: 0.22, envMap: env, envMapIntensity: 1.4,
  })
  metal.name = `metal_${j.metal}`

  const septum = j.place === 'septum'
  const r = septum ? SIZE.septumRingR : SIZE.alaRingR
  const ring = new THREE.Mesh(new THREE.TorusGeometry(r, septum ? SIZE.septumTube : SIZE.alaTube, 16, 64), metal)
  const bead = new THREE.Mesh(new THREE.SphereGeometry(SIZE.beadR, 20, 16), metal)
  bead.name = 'bead'
  g.add(ring, bead)
  return g
}

const _n = new THREE.Vector3()
const _d = new THREE.Vector3()
const _h = new THREE.Vector3()
const _x = new THREE.Vector3()
const _y = new THREE.Vector3()
const _z = new THREE.Vector3()
const _p = new THREE.Vector3()
const _m = new THREE.Matrix4()
const DOWN = new THREE.Vector3(0, -1, 0)

/** Takıyı deforme edilmiş yüzeydeki noktasına yerleştirir (pos: FLAME sırası, metre). */
export function placeJewelry(g: THREE.Group, j: Jewelry, anchors: JewelryAnchors, pos: Float32Array) {
  const place = j.place
  const a = anchors[place]
  _p.set(pos[a.vid * 3], pos[a.vid * 3 + 1], pos[a.vid * 3 + 2])
  faceNormalSum(pos, a.faces, _n)

  const bead = g.getObjectByName('bead')!
  if (place === 'septum') {
    // Halka x yönünde septumdan geçer, koronal düzlemde aşağı sarkar.
    const r = SIZE.septumRingR
    _h.copy(_n).setX(0)
    if (_h.lengthSq() < 1e-8) _h.copy(DOWN)
    _h.normalize().add(DOWN).normalize()           // yüzey normali ile aşağının ortası
    const top = _p.clone().addScaledVector(_n, -SIZE.septumDepth)
    g.position.copy(top).addScaledVector(_h, r)
    _x.set(1, 0, 0)
    _y.copy(_h).negate()                             // yerel +Y halkanın üst ucu (septum)
    _z.crossVectors(_x, _y).normalize()
    _y.crossVectors(_z, _x).normalize()
    _m.makeBasis(_x, _y, _z)
    g.quaternion.setFromRotationMatrix(_m)
    bead.position.set(0, -r, 0)
  } else {
    // Halka delme noktasından kanat duvarını geçip burun deliğinin altına sarkar.
    const r = SIZE.alaRingR
    _d.copy(DOWN).addScaledVector(_n, -DOWN.dot(_n))
    if (_d.lengthSq() < 1e-8) _d.set(0, 0, -1)
    _d.normalize()
    const s = Math.sin(SIZE.alaHugAngle), c = Math.cos(SIZE.alaHugAngle)
    _h.copy(_d).multiplyScalar(c).addScaledVector(_n, -s).normalize()   // merkeze doğru
    g.position.copy(_p).addScaledVector(_h, r)
    _y.copy(_h).negate()                                                // yerel +Y → delme noktası
    _z.crossVectors(_n, _d).normalize()
    _x.crossVectors(_y, _z).normalize()
    _m.makeBasis(_x, _y, _z)
    g.quaternion.setFromRotationMatrix(_m)
    // Boncuk halkanın en alt noktasına (dünyada aşağı yöne en yakın nokta)
    const lx = DOWN.dot(_x), ly = DOWN.dot(_y)
    const l = Math.hypot(lx, ly) || 1
    bead.position.set((lx / l) * r, (ly / l) * r, 0)
  }
  g.updateMatrix()
}

export function disposeJewelry(g: THREE.Group | null) {
  g?.traverse((o) => {
    const m = o as THREE.Mesh
    if (!m.isMesh) return
    m.geometry.dispose()
    ;(m.material as THREE.Material).dispose()
  })
}

/** Paneldeki adlandırma ve kamera görünümü için. */
export const PLACE_LABEL: Record<JewelryPlace, string> = { sol: 'Sol kanat', sag: 'Sağ kanat', septum: 'Septum' }
export const PLACE_VIEW = { sol: 'l45', sag: 'r45', septum: 'bottom' } as const
