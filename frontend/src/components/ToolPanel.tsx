import { Fragment, useMemo } from 'react'
import { useStore } from '../store'
import { TOOLS, deform, isZero, toolRange } from '../deform/tools'
import { MEASURES, measure } from '../deform/measure'
import FunPanel from './FunPanel'

function MeasureTable() {
  const model = useStore((s) => s.model)
  const prep = useStore((s) => s.prep)
  const values = useStore((s) => s.values)
  const before = useMemo(() => (model ? measure(model.base, model.topo) : null), [model])
  const after = useMemo(
    () => (model && prep ? measure(deform(model.base, prep, values), model.topo) : null),
    [model, prep, values],
  )
  if (!before || !after) return null
  return (
    <div className="measures">
      <h3>Ölçümler</h3>
      <table>
        <thead>
          <tr><th /><th>Öncesi</th><th>Sonrası</th><th>Fark</th></tr>
        </thead>
        <tbody>
          {MEASURES.map((m) => {
            const d = after[m.id] - before[m.id]
            return (
              <tr key={m.id} title={m.hint}>
                <td><span className="swatch" style={{ background: m.color }} />{m.label}</td>
                <td>{before[m.id].toFixed(1)}</td>
                <td>{after[m.id].toFixed(1)}</td>
                <td className={Math.abs(d) >= 0.05 ? 'changed' : ''}>{fmt(d, m.unit)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export const fmt = (v: number, unit: string) => {
  const r = Math.round(v * 10) / 10
  const a = Math.abs(r)
  return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Number.isInteger(a) ? a : a.toFixed(1)} ${unit}`
}

export default function ToolPanel() {
  const values = useStore((s) => s.values)
  const committed = useStore((s) => s.committed)
  const active = useStore((s) => s.activeTool)
  const past = useStore((s) => s.past)
  const future = useStore((s) => s.future)
  const funMode = useStore((s) => s.funMode)
  const prep = useStore((s) => s.prep)
  const { setValue, commit, selectTool, undo, redo, reset } = useStore.getState()

  return (
    <aside className="panel">
      <FunPanel />
      <h2>Burun araçları</h2>
      <div className="tools">
        {TOOLS.map((t, idx) => {
          const v = values[t.id]
          const { min, max } = toolRange(t, funMode, prep)
          // kaydırıcı dolgusu sıfırdan değere doğru (CSS değişkenleri, theme.css)
          const pct = (x: number) => ((x - min) / (max - min || 1)) * 100
          const fill = {
            '--lo': `${Math.min(pct(0), pct(v))}%`,
            '--hi': `${Math.max(pct(0), pct(v))}%`,
            '--c': `${pct(0)}%`,
          } as React.CSSProperties
          const firstExtra = t.level === 'ek' && TOOLS[idx - 1]?.level !== 'ek'
          return (
            <Fragment key={t.id}>
              {firstExtra && <h3 className="tools-group">Ek araçlar</h3>}
              <div
                className={`tool ${active === t.id ? 'active' : ''}`}
                onPointerDown={() => active !== t.id && selectTool(t.id)}
              >
                <div className="tool-head">
                  <span className="tool-label" title={t.hint}>{t.label}</span>
                  <span className={`tool-value ${v !== 0 ? 'changed' : ''}`}>{fmt(v, t.unit)}</span>
                </div>
                <div className="tool-row">
                  <button
                    className="step-btn"
                    aria-label={`${t.label}: azalt`}
                    disabled={v <= min}
                    onClick={() => { setValue(t.id, Math.max(min, v - t.step)); commit() }}
                  >−</button>
                  <input
                    type="range"
                    min={min}
                    max={max}
                    step={t.step}
                    value={v}
                    aria-label={t.label}
                    style={fill}
                    onFocus={() => active !== t.id && selectTool(t.id)}
                    onChange={(e) => setValue(t.id, Number(e.target.value))}
                    onPointerUp={commit}
                    onKeyUp={commit}
                    onBlur={commit}
                    onDoubleClick={() => { setValue(t.id, 0); commit() }}
                  />
                  <button
                    className="step-btn"
                    aria-label={`${t.label}: artır`}
                    disabled={v >= max}
                    onClick={() => { setValue(t.id, Math.min(max, v + t.step)); commit() }}
                  >+</button>
                </div>
                <div className="tool-hint">{t.hint}</div>
              </div>
            </Fragment>
          )
        })}
      </div>
      <MeasureTable />
      <div className="history">
        <button onClick={undo} disabled={!past.length} title="Geri al (Ctrl/⌘+Z)">↶ Geri al</button>
        <button onClick={redo} disabled={!future.length} title="İleri al (Ctrl/⌘+Shift+Z)">↷ İleri al</button>
        <button onClick={reset} disabled={isZero(committed)} className="danger">Sıfırla</button>
      </div>
    </aside>
  )
}
