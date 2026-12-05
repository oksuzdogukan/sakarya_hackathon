import { useStore, type CompareMode } from '../store'
import { VIEWS } from '../views'
import PoseIcon from './PoseIcon'

const MODES: { id: CompareMode; label: string }[] = [
  { id: 'edit', label: 'Düzenle' },
  { id: 'side', label: 'Yan yana' },
  { id: 'curtain', label: 'Perde' },
]

export default function ViewBar() {
  const view = useStore((s) => s.view)
  const mode = useStore((s) => s.mode)
  const { setView, setMode } = useStore.getState()
  return (
    <div className="viewbar">
      <div className="seg views">
        {VIEWS.map((v) => (
          <button key={v.id} className={view === v.id ? 'on' : ''} onClick={() => setView(v.id)}>
            <PoseIcon view={v.id} size={26} />
            <span>{v.label}</span>
            <small>{v.angle}</small>
          </button>
        ))}
      </div>
      <div className="seg modes">
        {MODES.map((m) => (
          <button key={m.id} className={mode === m.id ? 'on' : ''} onClick={() => setMode(m.id)}>
            {m.label}
          </button>
        ))}
      </div>
    </div>
  )
}
