/**
 * 6 standart görünüm (Rapor 6.1). Açılar hedef noktaya göre küresel koordinat:
 * az = yatay açı (0 = tam önden, + = kişinin soluna doğru, yani +x),
 * el = dikey açı (− = aşağıdan).
 * "Sağ" görünümler kişinin sağ yüzünü gösterir → kamera −x tarafında.
 */
export type ViewId = 'front' | 'r45' | 'r90' | 'l45' | 'l90' | 'bottom'

export interface ViewDef {
  id: ViewId
  label: string
  angle: string
  az: number
  el: number
  /** face: tüm yüz kadrajda; nose: burna yakın çekim (alt görünüm). */
  focus: 'face' | 'nose'
  dist: number
}

const D = Math.PI / 180

/** Kamera mesafesi (m) ve dikey görüş açısı — öncesi/sonrası için sabit. */
export const CAMERA_DISTANCE = 0.45
export const CAMERA_FOV = 28

/**
 * Serbest döndürmede yatay açı sınırı (±). Kafanın arkası hiçbir fotoğrafta görünmüyor (doku tahmini);
 * kulak ve biraz arkası görünsün, ense gösterilmesin. Hazır görünümler ±90° içinde.
 */
export const MAX_AZIMUTH = 115 * D

export const VIEWS: ViewDef[] = [
  { id: 'front', label: 'Ön', angle: '0°', az: 0, el: 0, focus: 'face', dist: CAMERA_DISTANCE },
  { id: 'r45', label: 'Sağ çapraz', angle: '+45°', az: -45 * D, el: 0, focus: 'face', dist: CAMERA_DISTANCE },
  { id: 'r90', label: 'Sağ profil', angle: '+90°', az: -90 * D, el: 0, focus: 'face', dist: CAMERA_DISTANCE },
  { id: 'l45', label: 'Sol çapraz', angle: '−45°', az: 45 * D, el: 0, focus: 'face', dist: CAMERA_DISTANCE },
  { id: 'l90', label: 'Sol profil', angle: '−90°', az: 90 * D, el: 0, focus: 'face', dist: CAMERA_DISTANCE },
  { id: 'bottom', label: 'Alt', angle: 'alttan', az: 0, el: -60 * D, focus: 'nose', dist: 0.28 },
]

export const VIEW_BY_ID = Object.fromEntries(VIEWS.map((v) => [v.id, v])) as Record<ViewId, ViewDef>
