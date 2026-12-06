import * as THREE from 'three'
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js'
import { useStore } from '../store'
import { TOOLS, deform } from '../deform/tools'
import { writeFlamePositions } from '../model/loadModel'
import { buildPafta } from '../pafta'
import { buildJewelry, disposeJewelry, getJewelryAnchors, placeJewelry } from '../fun/jewelry'

function download(data: BlobPart, name: string, type: string) {
  const url = URL.createObjectURL(new Blob([data], { type }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

const stamp = () => new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)

export default function ExportMenu() {
  const model = useStore((s) => s.model)
  const prep = useStore((s) => s.prep)
  const committed = useStore((s) => s.committed)
  const jewelry = useStore((s) => s.jewelry)
  if (!model || !prep) return null

  const changesJson = () => ({
    model_id: model.id,
    created_at: new Date().toISOString(),
    units: { length: 'mm', angle: 'deg' },
    changes: TOOLS.filter((t) => committed[t.id] !== 0).map((t) => ({
      tool: t.id, label: t.label, value: committed[t.id], unit: t.unit,
    })),
    all_values: committed,
    ...(jewelry.kind !== 'none' && { jewelry }),
  })

  const exportOriginal = () => download(model.glbBytes, `model_${model.id}_orijinal.glb`, 'model/gltf-binary')

  const exportEdited = async () => {
    const geom = model.geometry.clone()
    const pos = deform(model.base, prep, committed)
    writeFlamePositions(geom, pos, model.flameFaces, model.glbToFlame)
    const mesh = new THREE.Mesh(geom, model.material)
    mesh.name = 'head_edited'
    // Takı varsa baş ile aynı sahnede (aynı koordinatlarda) dışa aktarılır.
    const jw = buildJewelry(jewelry, null)
    let root: THREE.Object3D = mesh
    if (jw) {
      placeJewelry(jw, jewelry, getJewelryAnchors(model, prep), pos)
      root = new THREE.Group().add(mesh, jw)
    }
    const out = await new GLTFExporter().parseAsync(root, { binary: true })
    download(out as ArrayBuffer, `model_${model.id}_duzenlenmis.glb`, 'model/gltf-binary')
    geom.dispose()
    disposeJewelry(jw)
  }

  const exportJson = () =>
    download(JSON.stringify(changesJson(), null, 2), `degisiklikler_${model.id}_${stamp()}.json`, 'application/json')

  const paftaPng = () => {
    const cv = buildPafta()
    cv.toBlob((b) => b && download(b, `pafta_${model.id}_${stamp()}.png`, 'image/png'), 'image/png')
  }

  /** PDF: paftayı yeni pencerede açıp tarayıcının "PDF olarak kaydet" yazdırma diyaloğunu kullanır. */
  const paftaPdf = () => {
    const url = buildPafta().toDataURL('image/png')
    const w = window.open('', '_blank')
    if (!w) return alert('Açılır pencere engellendi. Lütfen bu site için açılır pencerelere izin verin.')
    w.document.write(
      `<title>Pafta ${model.id}</title><style>@page{size:A4 landscape;margin:8mm}html,body{margin:0}img{width:100%}</style>` +
        `<img src="${url}" onload="setTimeout(()=>print(),100)">`,
    )
    w.document.close()
  }

  const close = (fn: () => void) => (e: React.MouseEvent) => {
    ;(e.currentTarget.closest('details') as HTMLDetailsElement | null)?.removeAttribute('open')
    fn()
  }

  return (
    <div className="export">
      <button onClick={paftaPng} title="6 görünümün öncesi/sonrası tek sayfada">Pafta (PNG)</button>
      <details className="dropdown">
        <summary>Dışa aktar ▾</summary>
        <div className="dropdown-menu">
          <button onClick={close(exportOriginal)}>Orijinal model (GLB, dokulu)</button>
          <button onClick={close(exportJson)}>Değişiklik listesi (JSON)</button>
          <button onClick={close(exportEdited)}>Düzenlenmiş model (GLB)</button>
          <button onClick={close(paftaPng)}>Pafta (PNG)</button>
          <button onClick={close(paftaPdf)}>Pafta (PDF / yazdır)</button>
        </div>
      </details>
    </div>
  )
}
