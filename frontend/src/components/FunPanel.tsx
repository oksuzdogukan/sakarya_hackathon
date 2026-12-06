import { useStore } from '../store'
import { TOOLS, ZERO_VALUES, type ToolValues } from '../deform/tools'
import { PRESETS, funRange, type Preset } from '../fun/presets'
import { METALS, PLACE_LABEL, PLACE_VIEW, type JewelryKind, type JewelryPlace, type Metal } from '../fun/jewelry'

function presetValues(p: Preset): ToolValues {
  const prep = useStore.getState().prep
  const out = { ...ZERO_VALUES }
  for (const t of TOOLS) {
    const r = funRange(t, prep)
    if (p.values === 'random') {
      // Uçlara yığılmasın: aralığın ortalarına doğru ağırlıklı rastgele
      const u = (Math.random() + Math.random()) / 2
      out[t.id] = Math.round((r.min + u * (r.max - r.min)) / t.step) * t.step
    } else {
      out[t.id] = Math.min(r.max, Math.max(r.min, p.values[t.id] ?? 0))
    }
  }
  return out
}

function Chips<T extends string>({ items, value, onPick }: { items: [T, string][]; value: T; onPick: (v: T) => void }) {
  return (
    <div className="chips">
      {items.map(([k, label]) => (
        <button key={k} className={k === value ? 'on' : ''} onClick={() => onPick(k)}>{label}</button>
      ))}
    </div>
  )
}

/** Eğlence modu anahtarı ile hazır şekiller ve burun takısı seçimi. */
export default function FunPanel() {
  const funMode = useStore((s) => s.funMode)
  const jewelry = useStore((s) => s.jewelry)
  const { toggleFun, animateTo, setJewelry, setView } = useStore.getState()

  const pickKind = (kind: JewelryKind) => {
    setJewelry({ kind })
    if (kind !== 'none') setView(PLACE_VIEW[jewelry.place])
  }
  const pickPlace = (place: JewelryPlace) => {
    setJewelry({ place })
    setView(PLACE_VIEW[place])
  }

  const places = (['sol', 'sag', 'septum'] as const).map((p): [JewelryPlace, string] => [p, PLACE_LABEL[p]])

  return (
    <div className={`fun ${funMode ? 'on' : ''}`}>
      <label className="fun-toggle">
        <input type="checkbox" checked={funMode} onChange={toggleFun} />
        <span className="fun-switch" aria-hidden />
        <span>🎉 Eğlence modu</span>
      </label>
      {funMode && (
        <>
          <div className="fun-card">
            <h3>Hazır şekiller</h3>
            <div className="presets">
              {PRESETS.map((p) => (
                <button key={p.id} onClick={() => animateTo(presetValues(p))} title={p.label}>
                  <span className="preset-emoji">{p.emoji}</span>
                  <span>{p.label}</span>
                </button>
              ))}
            </div>
            <small>Kaydırıcılar bu modda çok daha geniş aralıkta çalışır.</small>
          </div>
          <div className="fun-card">
            <h3>Burun takısı</h3>
            <Chips<JewelryKind>
              items={[['none', 'Yok'], ['hizma', '💍 Hızma']]}
              value={jewelry.kind}
              onPick={pickKind}
            />
            {jewelry.kind !== 'none' && (
              <>
                <div className="fun-row"><span>Yer</span><Chips items={places} value={jewelry.place} onPick={pickPlace} /></div>
                <div className="fun-row">
                  <span>Metal</span>
                  <Chips<Metal>
                    items={(Object.keys(METALS) as Metal[]).map((m) => [m, METALS[m].label])}
                    value={jewelry.metal}
                    onPick={(metal) => setJewelry({ metal })}
                  />
                </div>
              </>
            )}
          </div>
        </>
      )}
    </div>
  )
}
