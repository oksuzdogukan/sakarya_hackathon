import { useId } from 'react'

/** Uygulama işareti: yeşil zemin üstünde burun profili çizgisi + mesh düğümleri. */
export default function Logo({ size = 40 }: { size?: number }) {
  const id = useId()
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 48 48" aria-hidden>
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#1fc79a" />
          <stop offset="1" stopColor="#0b6f56" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="44" height="44" rx="13" fill={`url(#${id})`} />
      <path d="M14 26l7-14 9 18" fill="none" stroke="#fff" strokeOpacity=".35" strokeWidth="1.4" />
      <path d="M14 26l16 4" fill="none" stroke="#fff" strokeOpacity=".35" strokeWidth="1.4" />
      <path
        d="M20 10c0 6 2 11 10 19.5 1.6 1.7.6 4-1.8 4H22"
        fill="none" stroke="#fff" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round"
      />
      <circle cx="14" cy="26" r="2" fill="#fff" fillOpacity=".8" />
      <circle cx="22" cy="33.5" r="2" fill="#fff" />
    </svg>
  )
}
