import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { useStore } from '../store'
import { deform, isZero } from '../deform/tools'
import { writeFlamePositions } from '../model/loadModel'
import { CAMERA_DISTANCE, CAMERA_FOV, VIEW_BY_ID } from '../views'

const LAYER_BEFORE = 1
const LAYER_AFTER = 2

type Targets = { face: THREE.Vector3; nose: THREE.Vector3 }

/**
 * Kameranın baktığı sabit noktalar.
 * face: burun kökü ile subnasale arası, kafanın içinde (tüm yüz kadrajda).
 * nose: burun ucu ile kanatların ortası (alt görünüm için yakın çekim).
 */
function useTargets(): Targets {
  const prep = useStore((s) => s.prep)
  return useMemo(() => {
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
  }, [prep])
}

function HeadPair() {
  const model = useStore((s) => s.model)!
  const prep = useStore((s) => s.prep)!
  const values = useStore((s) => s.values)
  const before = useRef<THREE.Mesh>(null)
  const after = useRef<THREE.Mesh>(null)
  const afterGeom = useMemo(() => model.geometry.clone(), [model])
  const buf = useMemo(() => new Float32Array(model.base.length), [model])

  useLayoutEffect(() => {
    before.current?.layers.set(LAYER_BEFORE)
    after.current?.layers.set(LAYER_AFTER)
  }, [model])

  useEffect(() => {
    deform(model.base, prep, values, buf)
    writeFlamePositions(afterGeom, buf, model.flameFaces, model.glbToFlame)
  }, [model, prep, values, afterGeom, buf])

  useEffect(() => () => afterGeom.dispose(), [afterGeom])

  return (
    <>
      <mesh ref={before} geometry={model.geometry} material={model.material} />
      <mesh ref={after} geometry={afterGeom} material={model.material} />
    </>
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
    let daz = g.az - az
    daz = Math.atan2(Math.sin(daz), Math.cos(daz))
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

/** Kamerayı takip eden ışık + ortam ışığı; tüm katmanlarda geçerli. */
function Lights() {
  const camera = useThree((s) => s.camera)
  const dir = useRef<THREE.DirectionalLight>(null)
  const amb = useRef<THREE.AmbientLight>(null)
  useLayoutEffect(() => {
    dir.current?.layers.enableAll()
    amb.current?.layers.enableAll()
  }, [])
  useFrame(() => {
    dir.current?.position.copy(camera.position).add(new THREE.Vector3(0, 0.15, 0))
  })
  return (
    <>
      <ambientLight ref={amb} intensity={1.1} />
      <directionalLight ref={dir} intensity={1.6} />
    </>
  )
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

    if (mode === 'edit') {
      cam.layers.set(LAYER_AFTER)
      gl.render(scene, cam)
      return
    }
    gl.setScissorTest(true)
    if (mode === 'side') {
      const half = Math.floor(w / 2)
      const aspect = cam.aspect
      cam.aspect = half / h
      cam.updateProjectionMatrix()
      for (const [x, layer] of [[0, LAYER_BEFORE], [half, LAYER_AFTER]] as const) {
        gl.setViewport(x, 0, half, h)
        gl.setScissor(x, 0, half, h)
        cam.layers.set(layer)
        gl.render(scene, cam)
      }
      cam.aspect = aspect
      cam.updateProjectionMatrix()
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
  const ref = useRef<HTMLDivElement>(null)

  const onDrag = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect()
    setCurtain((e.clientX - r.left) / r.width)
  }

  return (
    <div className="overlay" ref={ref}>
      {mode === 'edit' && (
        <span className="tag tag-after tag-tl">{isZero(values) ? 'ORİJİNAL' : 'SONRASI'}</span>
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
    </div>
  )
}

export default function Viewer() {
  const targets = useTargets()
  const t = targets.face
  return (
    <div className="viewer">
      <Canvas
        dpr={[1, 2]}
        gl={{ preserveDrawingBuffer: true, antialias: true }}
        camera={{ fov: CAMERA_FOV, near: 0.01, far: 10, position: [t.x, t.y, t.z + CAMERA_DISTANCE] }}
        onCreated={({ scene }) => { scene.background = new THREE.Color('#eef2f3') }}
      >
        <Lights />
        <HeadPair />
        <OrbitControls makeDefault enablePan={false} minDistance={0.12} maxDistance={1.2} target={[t.x, t.y, t.z]} />
        <CameraRig targets={targets} />
        <CompareRenderer />
      </Canvas>
      <Overlay />
    </div>
  )
}
