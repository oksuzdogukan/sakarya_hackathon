import { useEffect, useState } from 'react'

const fmt = new Intl.DateTimeFormat('tr-TR', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })

/** Canlı saat (SS:DD:ss). Canlı testte süre ekran kaydıyla ölçülüyor ve saatin görünmesi şart; tarayıcı tam
 *  ekrandayken işletim sisteminin saati gizlenebildiği için uygulama kendi saatini gösterir. */
export default function Clock() {
  const [now, setNow] = useState(() => new Date())
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 250)
    return () => clearInterval(id)
  }, [])
  return <span className="clock" title="Saat (ekran kaydı için)">🕒 {fmt.format(now)}</span>
}
