import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

export type AnchorName =
  | 'glabella' | 'labrale_sup' | 'nasion' | 'rhinion' | 'pronasale' | 'columella' | 'subnasale'
  | 'alar_l' | 'alar_r' | 'alar_crease_l' | 'alar_crease_r'

/** Kişiden bağımsız FLAME topoloji verisi (tools/export_template.py üretir). */
export interface Topology {
  version: number
  units: 'm'
  flame_vertex_count: number
  glb_vertex_count: number
  glb_to_flame: number[]
  anchors: Record<AnchorName, number>
  nose_ids: number[]
  nose_falloff: { ids: number[]; w: number[] }
  mirror_map: number[]
}

export interface HeadModel {
  id: string
  source: 'template' | 'reconstruct'
  /** Orijinal GLB geometrisi (dikişlerde bölünmüş vertex'ler). Değiştirilmez. */
  geometry: THREE.BufferGeometry
  material: THREE.Material
  /** FLAME vertex sırasıyla düzenlenmemiş pozisyonlar (n*3, metre). */
  base: Float32Array
  /** FLAME indeksli üçgenler (dikişsiz normal hesabı için). */
  flameFaces: Uint32Array
  glbToFlame: Uint32Array
  topo: Topology
  /** Düzenlenmemiş modelin GLB baytları (dışa aktarma için aynen indirilir). */
  glbBytes: ArrayBuffer
  meta?: Record<string, unknown>
}

let topoPromise: Promise<Topology> | null = null
export function loadTopology(): Promise<Topology> {
  topoPromise ??= fetch('/flame/topology.json').then((r) => {
    if (!r.ok) throw new Error('topology.json yüklenemedi')
    return r.json() as Promise<Topology>
  })
  return topoPromise
}

export async function loadModel(
  url: string,
  opts: { id: string; source: HeadModel['source']; meta?: Record<string, unknown> },
): Promise<HeadModel> {
  const topo = await loadTopology()
  const res = await fetch(url)
  if (!res.ok) throw new Error(`Model indirilemedi (${res.status})`)
  const glbBytes = await res.arrayBuffer()
  const gltf = await new GLTFLoader().parseAsync(glbBytes.slice(0), '')

  let mesh: THREE.Mesh | null = null
  gltf.scene.traverse((o) => {
    if (!mesh && (o as THREE.Mesh).isMesh) mesh = o as THREE.Mesh
  })
  if (!mesh) throw new Error('GLB içinde mesh bulunamadı')
  const m = mesh as THREE.Mesh
  const geometry = m.geometry as THREE.BufferGeometry
  const pos = geometry.getAttribute('position') as THREE.BufferAttribute
  if (pos.count !== topo.glb_vertex_count) {
    throw new Error(
      `Model topolojisi beklenenden farklı (${pos.count} ≠ ${topo.glb_vertex_count} vertex). ` +
        'Backend GLB\'yi tools/flame_glb.write_glb ile yazmalı.',
    )
  }

  const g2f = pickVertexMapping(pos, topo, opts.meta)
  const base = new Float32Array(topo.flame_vertex_count * 3)
  for (let i = 0; i < pos.count; i++) {
    const f = g2f[i]
    base[f * 3] = pos.getX(i)
    base[f * 3 + 1] = pos.getY(i)
    base[f * 3 + 2] = pos.getZ(i)
  }
  const index = geometry.getIndex()!
  const flameFaces = new Uint32Array(index.count)
  for (let i = 0; i < index.count; i++) flameFaces[i] = g2f[index.getX(i)]

  const srcMat = Array.isArray(m.material) ? m.material[0] : m.material
  const material = srcMat as THREE.MeshStandardMaterial
  if (material.map) material.map.colorSpace = THREE.SRGBColorSpace
  material.roughness = 0.8
  material.metalness = 0

  return { ...opts, geometry, material, base, flameFaces, glbToFlame: g2f, topo, glbBytes }
}

/**
 * GLB vertex → FLAME vertex eşlemesini seçer. Adaylar sırayla denenir:
 *   1. meta.glb_to_flame (backend açıkça gönderdiyse)
 *   2. meta.seam_duplicates: ilk 5023 vertex FLAME sırası + [[glbIdx, flameIdx], ...]
 *   3. topology.json (tools/flame_glb.write_glb sırası)
 * Doğrulama: aynı FLAME vertex'ine düşen dikiş kopyaları aynı konumda olmalı.
 */
function pickVertexMapping(
  pos: THREE.BufferAttribute,
  topo: Topology,
  meta?: Record<string, unknown>,
): Uint32Array {
  const n = topo.flame_vertex_count
  const candidates: [string, Uint32Array][] = []
  const m = meta as { glb_to_flame?: number[]; seam_duplicates?: [number, number][] } | undefined
  if (Array.isArray(m?.glb_to_flame) && m.glb_to_flame.length === pos.count) {
    candidates.push(['meta.glb_to_flame', Uint32Array.from(m.glb_to_flame)])
  }
  if (Array.isArray(m?.seam_duplicates) && n + m.seam_duplicates.length === pos.count) {
    const a = new Uint32Array(pos.count)
    for (let i = 0; i < n; i++) a[i] = i
    for (const [g, f] of m.seam_duplicates) a[g] = f
    candidates.push(['meta.seam_duplicates', a])
  }
  candidates.push(['topology.json', Uint32Array.from(topo.glb_to_flame)])

  for (const [name, g2f] of candidates) {
    const first = new Int32Array(n).fill(-1)
    let ok = true
    for (let i = 0; i < pos.count && ok; i++) {
      const f = g2f[i]
      if (f >= n) { ok = false; break }
      const j = first[f]
      if (j < 0) { first[f] = i; continue }
      const d = Math.hypot(pos.getX(i) - pos.getX(j), pos.getY(i) - pos.getY(j), pos.getZ(i) - pos.getZ(j))
      if (d > 1e-5) ok = false
    }
    if (ok && !first.includes(-1)) {
      if (name !== 'topology.json') console.info(`[model] vertex eşlemesi: ${name}`)
      return g2f
    }
  }
  throw new Error('Model vertex sırası tanınamadı. Backend meta içinde glb_to_flame ya da seam_duplicates göndermeli.')
}

/** FLAME topolojisinde (dikişsiz) birim vertex normalleri. */
export function flameNormals(flamePos: Float32Array, flameFaces: Uint32Array): Float32Array {
  const normals = new Float32Array(flamePos.length)
  for (let i = 0; i < flameFaces.length; i += 3) {
    const a = flameFaces[i] * 3, b = flameFaces[i + 1] * 3, c = flameFaces[i + 2] * 3
    const e1x = flamePos[b] - flamePos[a], e1y = flamePos[b + 1] - flamePos[a + 1], e1z = flamePos[b + 2] - flamePos[a + 2]
    const e2x = flamePos[c] - flamePos[a], e2y = flamePos[c + 1] - flamePos[a + 1], e2z = flamePos[c + 2] - flamePos[a + 2]
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x
    for (const v of [a, b, c]) {
      normals[v] += nx; normals[v + 1] += ny; normals[v + 2] += nz
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1
    normals[i] /= l; normals[i + 1] /= l; normals[i + 2] /= l
  }
  return normals
}

/** FLAME pozisyonlarından GLB geometrisinin pozisyon + normal buffer'larını günceller. */
export function writeFlamePositions(
  geom: THREE.BufferGeometry,
  flamePos: Float32Array,
  flameFaces: Uint32Array,
  g2f: Uint32Array,
) {
  const normals = flameNormals(flamePos, flameFaces)
  const pos = geom.getAttribute('position') as THREE.BufferAttribute
  const nor = geom.getAttribute('normal') as THREE.BufferAttribute
  for (let i = 0; i < pos.count; i++) {
    const f = g2f[i] * 3
    pos.setXYZ(i, flamePos[f], flamePos[f + 1], flamePos[f + 2])
    nor.setXYZ(i, normals[f], normals[f + 1], normals[f + 2])
  }
  pos.needsUpdate = true
  nor.needsUpdate = true
  geom.computeBoundingSphere()
}
