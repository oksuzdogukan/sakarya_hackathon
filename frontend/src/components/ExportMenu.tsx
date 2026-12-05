import * as THREE from 'three'
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js'
import { useStore } from '../store'
import { TOOLS, deform } from '../deform/tools'
import { writeFlamePositions } from '../model/loadModel'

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
  if (!model || !prep) return null

  const changesJson = () => ({
    model_id: model.id,
    created_at: new Date().toISOString(),
    units: { length: 'mm', angle: 'deg' },
    changes: TOOLS.filter((t) => committed[t.id] !== 0).map((t) => ({
      tool: t.id, label: t.label, value: committed[t.id], unit: t.unit,
    })),
    all_values: committed,
  })

  const exportOriginal = () => download(model.glbBytes, `model_${model.id}_orijinal.glb`, 'model/gltf-binary')

  const exportEdited = async () => {
    const geom = model.geometry.clone()
    const pos = deform(model.base, prep, committed)
    writeFlamePositions(geom, pos, model.flameFaces, model.glbToFlame)
    const mesh = new THREE.Mesh(geom, model.material)
    mesh.name = 'head_edited'
    const out = await new GLTFExporter().parseAsync(mesh, { binary: true })
    download(out as ArrayBuffer, `model_${model.id}_duzenlenmis.glb`, 'model/gltf-binary')
    geom.dispose()
  }

  const exportJson = () =>
    download(JSON.stringify(changesJson(), null, 2), `degisiklikler_${model.id}_${stamp()}.json`, 'application/json')

  return (
    <div className="export">
      <button onClick={exportOriginal} title="Düzenlenmemiş model, dokusuyla birlikte">Orijinal model (GLB)</button>
      <button onClick={exportJson}>Değişiklikler (JSON)</button>
      <button onClick={exportEdited}>Düzenlenmiş model (GLB)</button>
    </div>
  )
}
