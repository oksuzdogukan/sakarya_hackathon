import { useStore } from '../store'
import { TOOLS, isZero } from '../deform/tools'

export const fmt = (v: number, unit: string) =>
  `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(unit === '°' ? 1 : 1)} ${unit}`

export default function ToolPanel() {
  const values = useStore((s) => s.values)
  const committed = useStore((s) => s.committed)
  const active = useStore((s) => s.activeTool)
  const past = useStore((s) => s.past)
  const future = useStore((s) => s.future)
  const { setValue, commit, selectTool, undo, redo, reset } = useStore.getState()

  return (
    <aside className="panel">
      <h2>Burun araçları</h2>
      <div className="tools">
        {TOOLS.map((t) => {
          const v = values[t.id]
          return (
            <div
              key={t.id}
              className={`tool ${active === t.id ? 'active' : ''}`}
              onPointerDown={() => active !== t.id && selectTool(t.id)}
            >
              <div className="tool-head">
                <span className="tool-label" title={t.hint}>{t.label}</span>
                <span className={`tool-value ${v !== 0 ? 'changed' : ''}`}>{fmt(v, t.unit)}</span>
              </div>
              <div className="tool-row">
                <span className="range-end">{t.min}</span>
                <input
                  type="range"
                  min={t.min}
                  max={t.max}
                  step={t.step}
                  value={v}
                  aria-label={t.label}
                  onFocus={() => active !== t.id && selectTool(t.id)}
                  onChange={(e) => setValue(t.id, Number(e.target.value))}
                  onPointerUp={commit}
                  onKeyUp={commit}
                  onBlur={commit}
                  onDoubleClick={() => { setValue(t.id, 0); commit() }}
                />
                <span className="range-end">+{t.max}</span>
              </div>
              <div className="tool-hint">{t.hint}</div>
            </div>
          )
        })}
      </div>
      <div className="history">
        <button onClick={undo} disabled={!past.length} title="Geri al (Ctrl/⌘+Z)">↶ Geri al</button>
        <button onClick={redo} disabled={!future.length} title="İleri al (Ctrl/⌘+Shift+Z)">↷ İleri al</button>
        <button onClick={reset} disabled={isZero(committed)} className="danger">Sıfırla</button>
      </div>
    </aside>
  )
}
