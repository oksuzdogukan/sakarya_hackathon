import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Line, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { useStore, type LightMode } from '../store'
import { deform, isZero } from '../deform/tools'
import { measureSegments } from '../deform/measure'
import { diffColors, diffGradientCss, DIFF_RANGE_MM } from '../deform/diffmap'
import { flameNormals, writeFlamePositions } from '../model/loadModel'
import type { NosePrep } from '../deform/weights'
import { CAMERA_DISTANCE, CAMERA_FOV, MAX_AZIMUTH, VIEW_BY_ID, type ViewId } from '../views'
import { capture } from '../capture'
import { buildJewelry, disposeJewelry, getJewelryAnchors, makeJewelryEnv, placeJewelry } from '../fun/jewelry'

export const LAYER_BEFORE = 1
export const LAYER_AFTER = 2

type Targets = { face: THREE.Vector3; nose: THREE.Vector3 }

/**
 * Kameranın baktığı sabit noktalar.
 * face: burun kökü ile subnasale arası, kafanın içinde (tüm yüz kadrajda).
 * nose: burun ucu ile kanatların ortası (alt görünüm için yakın çekim).
 */
function computeTargets(prep: NosePrep | null): Targets {
  if (!prep) return { face: new THREE.Vector3(0, -0.02, 0), nose: new THREE.Vector3(0, -0.015, 0.06) }
  const { nasion, subnasale, pronasale, alar_l, alar_r } = prep.A
  return {
    face: new THREE.Vector3(prep.x0, (nasion[1] + subnasale[1]) / 2 - 0.015, nasion[2] - 0.06),
    nose: new THREE.Vector3(
      prep.x0,
      (pronasale[1] + (alar_l[1] + alar_r[1]) / 2) / 2,
      (pronasale[2] + (alar_l[2] + alar_r[2]) / 2) / 2,
    ),
  }
}

function useTargets(): Targets {
  const prep = useStore((s) => s.prep)
  return useMemo(() => computeTargets(prep), [prep])
}

/** Standart görünümün sabit kamera konumu (öncesi/sonrası/pafta hep aynı). */
function placeCamera(cam: THREE.PerspectiveCamera, view: ViewId, targets: Targets) {
  const v = VIEW_BY_ID[view]
  const t = targets[v.focus]
  cam.position.set(
    t.x + v.dist * Math.cos(v.el) * Math.sin(v.az),
    t.y + v.dist * Math.sin(v.el),
    t.z + v.dist * Math.cos(v.el) * Math.cos(v.az),
  )
  cam.up.set(0, 1, 0)
  cam.lookAt(t)
  cam.updateMatrixWorld()
}

/**
 * Pafta için: ana canvas'ın sol-alt köşesine tek bir görünümü çizip o bölgeyi bir 2D
 * canvas'a kopyalar (renk uzayı ekrandakiyle birebir aynı kalır).
 */
function Capturer({ targets }: { targets: Targets }) {
  const gl = useThree((s) => s.gl)
  const scene = useThree((s) => s.scene)
  const size = useThree((s) => s.size)
  useEffect(() => {
    capture.renderTile = (view, which, aspect) => {
      const dpr = gl.getPixelRatio()
      const hCss = Math.min(size.height, size.width / aspect)
      const wCss = hCss * aspect
      const cam = new THREE.PerspectiveCamera(CAMERA_FOV, aspect, 0.01, 10)
      placeCamera(cam, view, targets)
      cam.layers.set(which === 'before' ? LAYER_BEFORE : LAYER_AFTER)
      const lights: [THREE.DirectionalLight, THREE.Vector3][] = []
      scene.traverse((o) => {
        if ((o as THREE.DirectionalLight).isDirectionalLight) {
          const l = o as THREE.DirectionalLight
          lights.push([l, l.position.clone()])
          l.position.copy(cam.position).add(new THREE.Vector3(0, 0.15, 0))
        }
      })
      gl.setScissorTest(true)
      gl.setViewport(0, 0, wCss, hCss)
      gl.setScissor(0, 0, wCss, hCss)
      gl.render(scene, cam)
      gl.setScissorTest(false)
      for (const [l, p] of lights) l.position.copy(p)
      const out = document.createElement('canvas')
      out.width = Math.round(wCss * dpr)
      out.height = Math.round(hCss * dpr)
      const src = gl.domElement
      out.getContext('2d')!.drawImage(src, 0, src.height - out.height, out.width, out.height, 0, 0, out.width, out.height)
      return out
    }
    return () => { capture.renderTile = null }
  }, [gl, scene, size, targets])
  return null
}

function HeadPair() {
  const model = useStore((s) => s.model)!
  const prep = useStore((s) => s.prep)!
  const values = useStore((s) => s.values)
  const showDiff = useStore((s) => s.showDiff)
  const showMeasures = useStore((s) => s.showMeasures)
  const before = useRef<THREE.Mesh>(null)
  const after = useRef<THREE.Mesh>(null)
  const overlay = useRef<THREE.Mesh>(null)
  const afterGeom = useMemo(() => model.geometry.clone(), [model])
  // Fark haritası katmanı: "sonrası" ile AYNI pozisyon/indeks buffer'larını paylaşır,
  // sadece kendi RGBA renklerini taşır; dokulu modelin üstüne yarı saydam çizilir.
  const overlayGeom = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', afterGeom.getAttribute('position'))
    g.setIndex(afterGeom.getIndex())
    const n = afterGeom.getAttribute('position').count
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 4), 4))
    return g
  }, [afterGeom])
  const baseNormals = useMemo(() => flameNormals(model.base, model.flameFaces), [model])
  const overlayMat = useMemo(
    () => new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    }),
    [],
  )
  // Render sırasında hesaplanır ki çocuk bileşenler (ölçüm çizgileri) güncel pozisyonu görsün.
  const afterPos = useMemo(
    () => deform(model.base, prep, values),
    [model, prep, values],
  )

  useLayoutEffect(() => {
    before.current?.layers.set(LAYER_BEFORE)
    after.current?.layers.set(LAYER_AFTER)
    overlay.current?.layers.set(LAYER_AFTER)
  })

  useEffect(() => {
    writeFlamePositions(afterGeom, afterPos, model.flameFaces, model.glbToFlame)
    if (showDiff) {
      const col = overlayGeom.getAttribute('color') as THREE.BufferAttribute
      diffColors(model.base, afterPos, baseNormals, model.glbToFlame, col.array as Float32Array)
      col.needsUpdate = true
      overlayGeom.computeBoundingSphere()
    }
  }, [model, afterPos, afterGeom, overlayGeom, showDiff, baseNormals])

  useEffect(() => () => { afterGeom.dispose(); overlayGeom.dispose() }, [afterGeom, overlayGeom])

  return (
    <>
      <mesh ref={before} geometry={model.geometry} material={model.material} />
      <mesh ref={after} geometry={afterGeom} material={model.material} />
      {showDiff && <mesh ref={overlay} geometry={overlayGeom} material={overlayMat} renderOrder={1} />}
      <JewelryMesh pos={afterPos} />
      {showMeasures && <MeasureLines pos={model.base} layer={LAYER_BEFORE} />}
      {showMeasures && <MeasureLines pos={afterPos} layer={LAYER_AFTER} />}
    </>
  )
}

/** Burun takısı: yalnız "sonrası" katmanında, deforme yüzeyle birlikte hareket eder. */
function JewelryMesh({ pos }: { pos: Float32Array }) {
  const model = useStore((s) => s.model)!
  const prep = useStore((s) => s.prep)!
  const jewelry = useStore((s) => s.jewelry)
  const gl = useThree((s) => s.gl)
  const { kind, place, metal } = jewelry
  const active = kind !== 'none'
  const env = useMemo(() => (active ? makeJewelryEnv(gl) : null), [gl, active])
  useEffect(() => () => env?.dispose(), [env])
  const anchors = useMemo(() => getJewelryAnchors(model, prep), [model, prep])
  const group = useMemo(
    () => buildJewelry({ kind, place, metal }, env?.texture ?? null),
    [kind, place, metal, env],
  )
  useEffect(() => () => disposeJewelry(group), [group])
  useLayoutEffect(() => {
    if (!group) return
    placeJewelry(group, jewelry, anchors, pos)
    group.traverse((o) => o.layers.set(LAYER_AFTER))
  }, [group, jewelry, anchors, pos])
  return group ? <primitive object={group} /> : null
}

/** Ölçüm çizgileri: modelin önünde (derinlik testi kapalı), ilgili katmanda. */
function MeasureLines({ pos, layer }: { pos: Float32Array; layer: number }) {
  const topo = useStore((s) => s.model)!.topo
  const ref = useRef<THREE.Group>(null)
  const segs = useMemo(() => measureSegments(pos, topo), [pos, topo])
  const points = useMemo(() => segs.flatMap(([a, b]) => [a, b]), [segs])
  const colors = useMemo(
    () => segs.flatMap(([, , c]) => { const col = new THREE.Color(c); return [col, col] }),
    [segs],
  )
  const dots = useMemo(() => {
    const seen = new Map<string, [number, number, number]>()
    for (const [a, b] of segs.slice(0, -1)) for (const p of [a, b]) seen.set(p.join(','), p)
    return [...seen.values()]
  }, [segs])

  useLayoutEffect(() => {
    ref.current?.traverse((o) => {
      o.layers.set(layer)
      o.renderOrder = 999
    })
  })

  return (
    <group ref={ref}>
      <Line points={points} segments vertexColors={colors} lineWidth={3} depthTest={false} transparent />
      {dots.map((p, i) => (
        <mesh key={i} position={p}>
          <sphereGeometry args={[0.0012, 12, 12]} />
          <meshBasicMaterial color="#111827" depthTest={false} transparent />
        </mesh>
      ))}
    </group>
  )
}

/** Görünüm değişince kamerayı küresel koordinatta yumuşakça hedef açıya döndürür. */
function CameraRig({ targets }: { targets: Targets }) {
  const camera = useThree((s) => s.camera)
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const view = useStore((s) => s.view)
  const nonce = useStore((s) => s.viewNonce)
  const goal = useRef<{ az: number; el: number; dist: number; target: THREE.Vector3 } | null>(null)

  useEffect(() => {
    const v = VIEW_BY_ID[view]
    goal.current = { az: v.az, el: v.el, dist: v.dist, target: targets[v.focus] }
  }, [view, nonce, targets])

  useEffect(() => {
    if (!controls) return
    const cancel = () => { goal.current = null }
    controls.addEventListener('start', cancel)
    return () => controls.removeEventListener('start', cancel)
  }, [controls])

  useFrame((_, dt) => {
    const g = goal.current
    if (!g || !controls) return
    const k = 1 - Math.exp(-dt * 9)
    const tgt = controls.target
    const off = camera.position.clone().sub(tgt)
    const dist = off.length()
    const az = Math.atan2(off.x, off.z)
    const el = Math.asin(THREE.MathUtils.clamp(off.y / dist, -1, 1))
    // en kısa yol değil, doğrudan fark: yatay açı ±MAX_AZIMUTH'ta kısıtlı, kamera hep önden döner
    // (en kısa yol arkadan geçip OrbitControls sınırına takılıyordu)
    const daz = g.az - az
    const del = g.el - el
    const ddist = g.dist - dist
    const dt_ = tgt.distanceTo(g.target)
    const done = Math.abs(daz) < 1e-3 && Math.abs(del) < 1e-3 && Math.abs(ddist) < 1e-4 && dt_ < 1e-4
    if (done) tgt.copy(g.target)
    else tgt.lerp(g.target, k)
    const naz = done ? g.az : az + daz * k
    const nel = done ? g.el : el + del * k
    const nd = done ? g.dist : dist + ddist * k
    camera.position.set(
      tgt.x + nd * Math.cos(nel) * Math.sin(naz),
      tgt.y + nd * Math.sin(nel),
      tgt.z + nd * Math.cos(nel) * Math.cos(naz),
    )
    camera.lookAt(tgt)
    controls.update()
    if (done) goal.current = null
  })
  return null
}

/**
 * Işık şiddetleri. Tone mapping kapalı (Canvas `flat`); three r155+ ışık modelinde kameraya dönük yüzeyin rengi
 * ≈ doku × (ortam + yönlü·cos) / π.
 *  photo:  ortam π, yönlü 0 → doku birebir fotoğraftaki renk ve parlaklıkta (fotoğraf zaten gölgeyi içeriyor;
 *          üstüne ışık eklemek kenarları koyulaştırıyordu). Benzerlik karşılaştırması için.
 *  studio: önden ≈ 1×, kenara doğru yumuşak gölge → burun şekli değişimi gözle okunur.
 */
const LIGHTS: Record<LightMode, { ambient: number; dir: number }> = {
  photo: { ambient: Math.PI, dir: 0 },
  studio: { ambient: 1.6, dir: 1.5 },
}

/** Kamerayı takip eden ışık + ortam ışığı; tüm katmanlarda geçerli. */
function Lights() {
  const camera = useThree((s) => s.camera)
  const lightMode = useStore((s) => s.lightMode)
  const dir = useRef<THREE.DirectionalLight>(null)
  const amb = useRef<THREE.AmbientLight>(null)
  useLayoutEffect(() => {
    dir.current?.layers.enableAll()
    amb.current?.layers.enableAll()
  }, [])
  useFrame(() => {
    dir.current?.position.copy(camera.position).add(new THREE.Vector3(0, 0.15, 0))
  })
  const L = LIGHTS[lightMode]
  return (
    <>
      <ambientLight ref={amb} intensity={L.ambient} />
      <directionalLight ref={dir} intensity={L.dir} />
    </>
  )
}

/**
 * Dar (dikey) viewport'ta yatay görüş açısını korur: telefonda ve yan yana modun yarımlarında kafa yanlardan
 * kesilmesin. Geniş ekranda (aspect ≥ MIN_ASPECT) görüş açısı hep CAMERA_FOV — masaüstü görüntüsü değişmez.
 */
const MIN_ASPECT = 0.8
function fitCamera(cam: THREE.PerspectiveCamera, aspect: number) {
  cam.aspect = aspect
  cam.fov = aspect >= MIN_ASPECT
    ? CAMERA_FOV
    : 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(CAMERA_FOV) / 2) * MIN_ASPECT / aspect))
  cam.updateProjectionMatrix()
}

/**
 * Elle render: düzenleme modunda yalnız "sonrası", yan yana modda iki viewport,
 * perde modunda scissor ile sol=öncesi / sağ=sonrası. Hepsi AYNI kamera.
 */
function CompareRenderer() {
  useFrame(({ gl, scene, camera, size }) => {
    const { mode, curtain } = useStore.getState()
    const cam = camera as THREE.PerspectiveCamera
    const w = size.width, h = size.height
    gl.setScissorTest(false)
    gl.setViewport(0, 0, w, h)
    fitCamera(cam, w / h)

    if (mode === 'edit') {
      cam.layers.set(LAYER_AFTER)
      gl.render(scene, cam)
      return
    }
    gl.setScissorTest(true)
    if (mode === 'side') {
      const half = Math.floor(w / 2)
      fitCamera(cam, half / h)
      for (const [x, layer] of [[0, LAYER_BEFORE], [half, LAYER_AFTER]] as const) {
        gl.setViewport(x, 0, half, h)
        gl.setScissor(x, 0, half, h)
        cam.layers.set(layer)
        gl.render(scene, cam)
      }
      fitCamera(cam, w / h)
    } else {
      const xs = Math.round(curtain * w)
      gl.setScissor(0, 0, xs, h)
      cam.layers.set(LAYER_BEFORE)
      gl.render(scene, cam)
      gl.setScissor(xs, 0, w - xs, h)
      cam.layers.set(LAYER_AFTER)
      gl.render(scene, cam)
    }
    gl.setScissorTest(false)
    gl.setViewport(0, 0, w, h)
    cam.layers.set(LAYER_AFTER)
  }, 1)
  return null
}

function Overlay() {
  const mode = useStore((s) => s.mode)
  const curtain = useStore((s) => s.curtain)
  const setCurtain = useStore((s) => s.setCurtain)
  const values = useStore((s) => s.values)
  const showDiff = useStore((s) => s.showDiff)
  const funMode = useStore((s) => s.funMode)
  const hasJewelry = useStore((s) => s.jewelry.kind !== 'none')
  const ref = useRef<HTMLDivElement>(null)
  const untouched = isZero(values) && !hasJewelry

  const onDrag = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect()
    setCurtain((e.clientX - r.left) / r.width)
  }

  return (
    <div className="overlay" ref={ref}>
      {mode === 'edit' && (
        <span className="tag tag-after tag-tl">{untouched ? 'ORİJİNAL' : funMode ? 'EĞLENCE 🎉' : 'SONRASI'}</span>
      )}
      {mode === 'side' && (
        <>
          <span className="tag tag-before" style={{ left: '25%' }}>ÖNCESİ</span>
          <span className="tag tag-after" style={{ left: '75%' }}>SONRASI</span>
          <div className="divider" style={{ left: '50%' }} />
        </>
      )}
      {mode === 'curtain' && (
        <>
          <span className="tag tag-before tag-tl">ÖNCESİ</span>
          <span className="tag tag-after tag-tr">SONRASI</span>
          <div
            className="curtain-handle"
            style={{ left: `${curtain * 100}%` }}
            onPointerDown={(e) => (e.target as HTMLElement).setPointerCapture(e.pointerId)}
            onPointerMove={(e) => e.buttons === 1 && onDrag(e)}
          >
            <div className="curtain-knob">⟷</div>
          </div>
        </>
      )}
      {showDiff && (
        <div className="legend">
          <div className="legend-title">Fark haritası (sonrası)</div>
          <div className="legend-bar" style={{ background: diffGradientCss() }} />
          <div className="legend-scale">
            <span>−{DIFF_RANGE_MM} mm<br /><small>içe / geriye</small></span>
            <span>0<br /><small>değişim yok</small></span>
            <span>+{DIFF_RANGE_MM} mm<br /><small>dışa / öne</small></span>
          </div>
        </div>
      )}
    </div>
  )
}

/**
 * Stüdyo fonu: ortası açık, kenarlara doğru hafif koyulaşan radyal degrade (her viewport'a ayrı çizilir;
 * yan yana modda iki yarı, paftada her kare kendi fonunu alır).
 */
function studioBackdrop(): THREE.Texture {
  const c = document.createElement('canvas')
  c.width = c.height = 512
  const g = c.getContext('2d')!
  const grd = g.createRadialGradient(256, 210, 10, 256, 256, 400)
  grd.addColorStop(0, '#fbfdfd')
  grd.addColorStop(0.5, '#e8f0f1')
  grd.addColorStop(1, '#c9d8db')
  g.fillStyle = grd
  g.fillRect(0, 0, 512, 512)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

export default function Viewer() {
  const targets = useTargets()
  const t = targets.face
  return (
    <div className="viewer">
      {/* flat: ACES tone mapping kapalı — fotoğraf dokusunun rengi/kontrastı değişmesin */}
      <Canvas
        flat
        dpr={[1, 2]}
        gl={{ preserveDrawingBuffer: true, antialias: true }}
        camera={{ fov: CAMERA_FOV, near: 0.01, far: 10, position: [t.x, t.y, t.z + CAMERA_DISTANCE] }}
        onCreated={({ scene }) => { scene.background = studioBackdrop() }}
      >
        <Lights />
        <HeadPair />
        <OrbitControls
          makeDefault
          enablePan={false}
          minDistance={0.12}
          maxDistance={1.2}
          minAzimuthAngle={-MAX_AZIMUTH}
          maxAzimuthAngle={MAX_AZIMUTH}
          target={[t.x, t.y, t.z]}
        />
        <CameraRig targets={targets} />
        <CompareRenderer />
        <Capturer targets={targets} />
      </Canvas>
      <Overlay />
    </div>
  )
}
