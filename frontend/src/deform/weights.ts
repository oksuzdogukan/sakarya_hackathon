import type { AnchorName, HeadModel } from '../model/loadModel'

export type Vec3 = [number, number, number]

/**
 * Bir kişinin modeli için bir kez hesaplanan burun alanları.
 * Tüm ağırlıklar FLAME vertex indeksiyle (n uzunlukta) tutulur, burun bölgesi
 * dışında 0'dır ve kenara doğru yumuşakça azalır (falloff).
 * Model hizalı kabul edilir: +y yukarı, +z ileri, x orta çizgi ~ 0.
 */
export interface NosePrep {
  ids: Uint32Array          // etkilenebilecek vertex'ler (burun maskesi + geçiş halkaları + kök bölgesi)
  A: Record<AnchorName, Vec3>
  x0: number                // orta çizgi x
  L: number                 // burun yüksekliği (nasion–subnasale), m
  halfW: number             // kanatlar arası yarı genişlik, m
  dorsumNormal: Vec3        // sırta dik, öne-yukarı bakan birim vektör (sagital düzlem)
  pivot: Vec3               // uç kalkıklığı dönme merkezi
  lengthDir: Vec3           // kökten uca birim yön (sagital düzlem), burun uzunluğu aracı
  w: {
    hump: Float32Array
    tip: Float32Array
    rot: Float32Array
    tipWidth: Float32Array
    alarBase: Float32Array
    dorsumWidth: Float32Array
    radix: Float32Array
    noseLength: Float32Array
    alarFlare: Float32Array
  }
  /**
   * Genişliklerde max(|x - x0| * w), diğerlerinde ölçüm noktasındaki ağırlık:
   * kaydırıcı değerini modelde tam o kadar mm'ye çevirmek için.
   */
  calib: { tipWidth: number; alarBase: number; dorsumWidth: number; radix: number; noseLength: number; alarFlare: number }
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const len = (a: Vec3) => Math.hypot(a[0], a[1], a[2])
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)))
  return t * t * (3 - 2 * t)
}
/** c merkezli, h yarı genişlikli, merkezde 1, kenarda 0 olan yumuşak çan. */
const bell = (t: number, c: number, h: number) => {
  const u = (t - c) / h
  return Math.abs(u) >= 1 ? 0 : (1 - u * u) ** 2
}
const gauss = (d2: number, sigma: number) => Math.exp(-d2 / (2 * sigma * sigma))

/** FLAME'de 3931'den itibaren göz küreleri gelir; kök aracı onlara dokunmaz. */
const FLAME_EYEBALL_START = 3931

export function prepareNose(model: HeadModel): NosePrep {
  const { base, topo } = model
  const P = (i: number): Vec3 => [base[i * 3], base[i * 3 + 1], base[i * 3 + 2]]
  const A = Object.fromEntries(
    Object.entries(topo.anchors).map(([k, i]) => [k, P(i)]),
  ) as Record<AnchorName, Vec3>

  const x0 = (A.nasion[0] + A.pronasale[0] + A.subnasale[0]) / 3
  const L = len(sub(A.nasion, A.subnasale))
  const halfW = Math.abs(A.alar_l[0] - A.alar_r[0]) / 2

  const d = sub(A.pronasale, A.nasion)
  const dd = dot(d, d)
  const dn = Math.hypot(d[1], d[2])
  const dorsumNormal: Vec3 = [0, d[2] / dn, -d[1] / dn]
  const tR = dot(sub(A.rhinion, A.nasion), d) / dd

  const pivot: Vec3 = [
    x0,
    (A.alar_crease_l[1] + A.alar_crease_r[1]) / 2,
    (A.alar_crease_l[2] + A.alar_crease_r[2]) / 2,
  ]
  const tipCenter: Vec3 = [
    x0,
    A.pronasale[1] + 0.3 * (A.columella[1] - A.pronasale[1]),
    A.pronasale[2] + 0.3 * (A.columella[2] - A.pronasale[2]),
  ]
  const alarCenter: Vec3 = [
    x0,
    (A.alar_l[1] + A.alar_r[1] + A.alar_crease_l[1] + A.alar_crease_r[1]) / 4,
    (A.alar_l[2] + A.alar_r[2] + A.alar_crease_l[2] + A.alar_crease_r[2]) / 4,
  ]

  const n = topo.flame_vertex_count
  const mk = () => new Float32Array(n)
  const w = {
    hump: mk(), tip: mk(), rot: mk(), tipWidth: mk(), alarBase: mk(), dorsumWidth: mk(),
    radix: mk(), noseLength: mk(), alarFlare: mk(),
  }
  const noseIds = Uint32Array.from(topo.nose_falloff.ids)

  // Burun uzunluğu: kökten uca yön, yalnız sagital düzlemde (simetri bozulmasın).
  const lengthDir: Vec3 = [0, d[1] / dn, d[2] / dn]
  // Kanat açıklığı: her tarafın kanat noktası (al) ve kanat dibi (ac).
  const leftIsPlusX = A.alar_l[0] > A.alar_r[0]
  const alarSide = (lx: number) => {
    const plus = lx >= 0
    const l = plus === leftIsPlusX
    return { al: l ? A.alar_l : A.alar_r, ac: l ? A.alar_crease_l : A.alar_crease_r }
  }

  noseIds.forEach((i, k) => {
    const m = topo.nose_falloff.w[k]
    const p = P(i)
    const lx = p[0] - x0
    const t = dot(sub(p, A.nasion), d) / dd
    const dTip2 = dot(sub(p, A.pronasale), sub(p, A.pronasale))

    w.hump[i] = m * bell(t, tR, 0.5) * gauss(lx * lx, 0.5 * halfW)
    w.tip[i] = m * gauss(dTip2, 0.2 * L)
    w.rot[i] = m * gauss(dTip2, 0.25 * L)
    const tc = sub(p, tipCenter)
    w.tipWidth[i] = m * gauss(dot(tc, tc), 0.15 * L)
    const ay = p[1] - alarCenter[1], az = p[2] - alarCenter[2]
    w.alarBase[i] = m * gauss(ay * ay + az * az, 0.18 * L) * smoothstep(0.2 * halfW, 0.7 * halfW, Math.abs(lx))
    w.dorsumWidth[i] = m * bell(t, 0.45, 0.4) * gauss(lx * lx, 0.6 * halfW)

    // Uzunluk: kökte 0, uçta 1; kanatlar yüze bağlı olduğundan yarı oranda izler.
    // Uçtan aşağıdaki taban (subnasale, kanat dipleri) dudağa sıkışmasın diye yüze
    // yakın derinlikte sabit kalır; uç ve kolumella tam hareket eder.
    const below = smoothstep(A.pronasale[1] + 0.1 * L, A.subnasale[1], p[1])
    const fz = smoothstep(A.subnasale[2], A.subnasale[2] + 0.8 * (A.pronasale[2] - A.subnasale[2]), p[2])
    w.noseLength[i] = m * smoothstep(0.1, 0.9, t) * (1 - 0.5 * smoothstep(0.35 * halfW, halfW, Math.abs(lx)))
      * (1 - below * (1 - fz))

    // Kanat açıklığı: kanat dibi (ac) sabit, kanadın en dış noktası (al) ve önü dışa açılır.
    const { al, ac } = alarSide(lx)
    const e = sub(al, ac)
    const s = dot(sub(p, ac), e) / dot(e, e)
    const pa = sub(p, al)
    w.alarFlare[i] = m * gauss(dot(pa, pa), 0.12 * L) * smoothstep(0, 1, s)
      * smoothstep(0.3 * halfW, 0.75 * halfW, Math.abs(lx))
  })

  // Burun kökü: burun maskesinin üst sınırında kaldığı için bölge ayrıca, tüm deri
  // vertex'leri üzerinden kurulur. Kökte 1; sırtın ortasına, kaşlar arasına ve
  // göz iç köşelerine doğru 0'a iner.
  const tG = Math.min(-0.1, dot(sub(A.glabella, A.nasion), d) / dd)
  const radixIds: number[] = []
  for (let i = 0; i < Math.min(n, FLAME_EYEBALL_START); i++) {
    const p = P(i)
    const lx = p[0] - x0
    const t = dot(sub(p, A.nasion), d) / dd
    const along = t >= 0 ? bell(t, 0, 0.5) : bell(t, 0, -tG)
    if (along === 0) continue
    const v = along * bell(lx, 0, 0.65 * halfW) * smoothstep(-0.3 * L, -0.15 * L, p[2] - A.nasion[2])
    if (v > 0) {
      w.radix[i] = v
      radixIds.push(i)
    }
  }
  const idSet = new Set<number>(noseIds)
  for (const i of radixIds) {
    idSet.add(i)
    idSet.add(topo.mirror_map[i])
  }
  const ids = Uint32Array.from([...idSet].sort((a, b) => a - b))

  // Simetri: sağ ve sol aynı ağırlığı alsın. Sonra her alanın tepe değeri 1 olsun.
  const mir = topo.mirror_map
  for (const arr of Object.values(w)) {
    const copy = arr.slice()
    let mx = 0
    for (const i of ids) {
      arr[i] = 0.5 * (copy[i] + copy[mir[i]])
      mx = Math.max(mx, arr[i])
    }
    if (mx > 0) for (const i of ids) arr[i] /= mx
  }

  // Genişlik araçları için kalibrasyon: x yönünde en çok yer değiştiren noktanın
  // hareketi tam olarak değer/2 olsun → o seviyedeki toplam genişlik = değer.
  const lateralMax = (arr: Float32Array) => {
    let mx = 1e-9
    for (const i of ids) mx = Math.max(mx, Math.abs(base[i * 3] - x0) * arr[i])
    return mx
  }
  // Kanat tabanı: doğrudan alar_l–alar_r arası genişlik değeri kadar değişsin
  // (ölçüm çizgileri de bu iki noktayı kullanır).
  const al = topo.anchors.alar_l, ar = topo.anchors.alar_r
  const alarCalib = 0.5 * (Math.abs(base[al * 3] - x0) * w.alarBase[al] + Math.abs(base[ar * 3] - x0) * w.alarBase[ar])
  const flareCalib = 0.5 * (Math.abs(base[al * 3] - x0) * w.alarFlare[al] + Math.abs(base[ar * 3] - x0) * w.alarFlare[ar])
  const atAnchor = (arr: Float32Array, name: AnchorName) => Math.max(0.2, arr[topo.anchors[name]])
  const calib = {
    tipWidth: lateralMax(w.tipWidth),
    alarBase: alarCalib > 1e-4 ? alarCalib : lateralMax(w.alarBase),
    dorsumWidth: lateralMax(w.dorsumWidth),
    // Kök: nasion tam değer kadar öne/geriye; uzunluk: nasion–uç uzaklığı tam değer kadar.
    radix: atAnchor(w.radix, 'nasion'),
    noseLength: atAnchor(w.noseLength, 'pronasale'),
    alarFlare: flareCalib > 1e-4 ? flareCalib : lateralMax(w.alarFlare),
  }

  return { ids, A, x0, L, halfW, dorsumNormal, pivot, lengthDir, w, calib }
}
