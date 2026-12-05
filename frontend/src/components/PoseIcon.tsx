import type { ViewId } from '../views'

/** Rapor 6.1'deki gibi basit poz çizimleri. Burun (yeşil) bakış yönünü gösterir. */
export default function PoseIcon({ view, size = 48 }: { view: ViewId; size?: number }) {
  const stroke = 'currentColor'
  const accent = '#14a37f'
  let body: React.ReactNode
  switch (view) {
    case 'front':
      body = (<>
        <ellipse cx="24" cy="24" rx="14" ry="18" fill="none" stroke={stroke} strokeWidth="2.5" />
        <path d="M18 19h4M26 19h4" stroke={stroke} strokeWidth="2" />
        <path d="M24 21l-2 7h4" fill="none" stroke={accent} strokeWidth="2.2" />
      </>)
      break
    case 'r45': case 'l45': {
      const m = view === 'r45' ? 1 : -1
      body = (<g transform={m === -1 ? 'translate(48 0) scale(-1 1)' : undefined}>
        <ellipse cx="23" cy="24" rx="13" ry="18" fill="none" stroke={stroke} strokeWidth="2.5" />
        <path d="M19 19h4M27 19h3" stroke={stroke} strokeWidth="2" />
        <path d="M30 21l4 7h-4" fill="none" stroke={accent} strokeWidth="2.2" />
      </g>)
      break
    }
    case 'r90': case 'l90': {
      const m = view === 'r90' ? 1 : -1
      body = (<g transform={m === -1 ? 'translate(48 0) scale(-1 1)' : undefined}>
        <path d="M30 8c-10-2-19 5-19 16 0 9 5 15 12 17h7c2-3 2-6 2-8l3-1-2-4 4-2-5-6c0-6-1-10-2-12z" fill="none" stroke={stroke} strokeWidth="2.5" strokeLinejoin="round" />
        <path d="M33 19l5 6-4 2" fill="none" stroke={accent} strokeWidth="2.2" />
      </g>)
      break
    }
    case 'bottom':
      body = (<>
        <ellipse cx="24" cy="26" rx="17" ry="11" fill="none" stroke={stroke} strokeWidth="2.5" />
        <path d="M24 15l-7 13h14z" fill="none" stroke={accent} strokeWidth="2.2" strokeLinejoin="round" />
        <circle cx="21" cy="25" r="1.6" fill={stroke} /><circle cx="27" cy="25" r="1.6" fill={stroke} />
      </>)
      break
  }
  return <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden>{body}</svg>
}
