"""Fotoğraf okuma, MediaPipe Face Landmarker ve fotoğraf kalite kontrolleri."""
from __future__ import annotations

import io
import math
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

try:   # iPhone HEIC/HEIF fotoğrafları
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:   # pragma: no cover
    pass

from . import config

MAX_SIDE = 2048          # doku örnekleme için tutulan çözünürlük
DETECT_SIDE = 1280       # landmark tespiti için

# Poz kuralı: yaw_deg > 0  → kişinin SAĞ yanağı kameraya dönük (kişi başını kendi soluna çevirmiş).
POSE_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
# Alttan çekim (bottom): yaw ≈ 0, baş geriye yatık. MediaPipe pitch'i baş geriye yatınca eksi verir ve gerçek
# açıyı küçük ölçer (dev setinde ~35° yatık çekim → −20°).
BOTTOM_MIN_TILT = -10.0
YAW_TOL = 20.0

_lock = threading.Lock()
_landmarker = None
# MediaPipe çağrıları tek tek: /check istekleri (FastAPI thread havuzu) /reconstruct sürerken de gelebilir;
# aynı landmarker / segmenter örneği iki thread'den eşzamanlı çağrılmasın. Kısa süreli, iç içe alınmaz.
_mp_lock = threading.Lock()


def get_landmarker():
    global _landmarker
    with _lock:
        if _landmarker is None:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(config.FACE_LANDMARKER_TASK)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=2,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
                output_facial_transformation_matrixes=True,
                output_face_blendshapes=True,   # nötr ifade kontrolü
            )
            _landmarker = vision.FaceLandmarker.create_from_options(opts)
            _landmarker._mp = mp  # noqa: SLF001
        return _landmarker


@dataclass
class View:
    name: str
    image: np.ndarray                  # RGB uint8, en fazla MAX_SIDE
    focal_px: float                    # tahmini odak uzaklığı (bu çözünürlükte)
    lmk: np.ndarray | None = None      # (478,2) piksel
    lmk_z: np.ndarray | None = None    # (478,) MediaPipe göreli derinlik
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    n_faces: int = 0
    seg: np.ndarray | None = None       # (h,w) segmentasyon sınıfları
    blend: dict = field(default_factory=dict)   # MediaPipe ifade katsayıları (0-1)
    warnings: list[str] = field(default_factory=list)
    focal_exif: bool = True             # False: odak EXIF'ten değil varsayımdan (fit.estimate_focal düzeltir)

    @property
    def hw(self):
        return self.image.shape[:2]


def focal_px_from_f35(f35: float, w: int, h: int) -> float:
    """35 mm eşdeğer odak (mm) → piksel odak (köşegen eşlemesi)."""
    return float(f35) * math.hypot(w, h) / math.hypot(36.0, 24.0)


def _focal_from_exif(img: Image.Image, w: int, h: int) -> tuple[float, bool]:
    """(piksel odak, EXIF'ten mi). EXIF yoksa telefon ana kamerası varsayılır; fit.estimate_focal sonra düzeltir."""
    f35 = None
    try:
        exif = img.getexif()
        sub = exif.get_ifd(0x8769)
        f35 = sub.get(0xA405) or exif.get(0xA405)
    except Exception:  # noqa: BLE001
        pass
    if not f35 or f35 < 10 or f35 > 200:
        return focal_px_from_f35(26.0 if max(w, h) >= 1600 else 28.0, w, h), False   # telefon ana kamera varsayımı
    return focal_px_from_f35(f35, w, h), True


def load_image(data: bytes, name: str) -> View:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    w0, h0 = img.size
    focal0, known = _focal_from_exif(img, w0, h0)
    img = img.convert("RGB")
    s = min(1.0, MAX_SIDE / max(w0, h0))
    if s < 1.0:
        img = img.resize((round(w0 * s), round(h0 * s)), Image.LANCZOS)
    return View(name=name, image=np.asarray(img), focal_px=focal0 * s, focal_exif=known)


def _yaw_pitch_from_matrix(M: np.ndarray) -> tuple[float, float]:
    R = M[:3, :3] / np.linalg.norm(M[:3, 0])
    yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
    pitch = math.degrees(math.asin(-np.clip(R[1, 2], -1, 1)))
    return yaw, pitch


def detect(view: View) -> View:
    lm = get_landmarker()
    mp = lm._mp  # noqa: SLF001
    h, w = view.hw
    s = min(1.0, DETECT_SIDE / max(h, w))
    small = cv2.resize(view.image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else view.image
    with _mp_lock:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    view.n_faces = len(res.face_landmarks)
    if not res.face_landmarks:
        return view
    # en büyük yüzü al
    best, best_area = 0, -1.0
    for i, fl in enumerate(res.face_landmarks):
        xs = [p.x for p in fl]; ys = [p.y for p in fl]
        a = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if a > best_area:
            best, best_area = i, a
    fl = res.face_landmarks[best]
    view.lmk = np.array([[p.x * w, p.y * h] for p in fl], dtype=np.float32)
    view.lmk_z = np.array([p.z * w for p in fl], dtype=np.float32)
    if res.facial_transformation_matrixes:
        yaw, pitch = _yaw_pitch_from_matrix(np.asarray(res.facial_transformation_matrixes[best]))
        view.yaw_deg, view.pitch_deg = yaw, pitch
    if res.face_blendshapes:
        view.blend = {c.category_name: float(c.score) for c in res.face_blendshapes[best]}
    return view


def iris_diameter_px(view: View) -> tuple[float, float]:
    """(sol, sağ) iris çapı piksel. MediaPipe: 468-472 bir iris, 473-477 diğeri (merkez + 4 kenar)."""
    out = []
    for c in (468, 473):
        p = view.lmk[c + 1 : c + 5]
        out.append(0.5 * (np.linalg.norm(p[0] - p[2]) + np.linalg.norm(p[1] - p[3])))
    return out[0], out[1]


def quality_check(view: View, expected_pose: str | None) -> list[str]:
    """Kullanıcıya gösterilecek Türkçe, teknik olmayan uyarılar."""
    warns: list[str] = []
    if view.lmk is None:
        if expected_pose in ("right90", "left90"):
            # Tam profilde MediaPipe yüzü çoğu zaman bulamaz; bu beklenir. Profil yalnız siluet (burun konturu)
            # için kullanılır, o yüzden yalnız kafanın segmenter'la seçilebildiğini ve görüntü kalitesini denetle.
            return _profile_checks(view)
        warns.append("Fotoğrafta yüz bulunamadı. Yüzün tamamen göründüğü, iyi ışıklı bir fotoğraf gerekiyor.")
        return warns
    if view.n_faces > 1:
        warns.append("Fotoğrafta birden fazla yüz var. Fotoğrafta yalnız tek bir kişi görünmeli.")
    h, w = view.hw
    x0, y0 = view.lmk.min(0); x1, y1 = view.lmk.max(0)
    if x0 < 2 or y0 < 2 or x1 > w - 2 or y1 > h - 2:
        warns.append("Yüzün bir kısmı kadrajın dışında kalmış. Fotoğraf biraz daha uzaktan çekilmeli.")
    fw = (x1 - x0) / w
    if fw < 0.18:
        warns.append("Yüz fotoğrafta çok küçük. Fotoğraf biraz daha yakından çekilmeli.")

    xi0, yi0 = max(int(x0), 0), max(int(y0), 0)
    warns += _image_checks(view.image[yi0 : max(int(y1), yi0 + 2), xi0 : max(int(x1), xi0 + 2)])

    if expected_pose in POSE_YAW and view.yaw_deg is not None:
        exp = POSE_YAW[expected_pose]
        yaw = view.yaw_deg
        if expected_pose == "front" and abs(yaw) > YAW_TOL:
            warns.append("Fotoğraftaki baş biraz yana dönük. Ön fotoğrafta yüz kameraya tam karşıdan bakmalı.")
        elif expected_pose != "front":
            target = "tam profil, 90°" if abs(exp) > 60 else "yaklaşık 45°"
            # Metinler fotoğraftaki kişiye değil fotoğrafa dair: yükleyen kişi fotoğraftaki kişi olmayabilir.
            if np.sign(yaw) != np.sign(exp) and abs(yaw) > 10:
                # ters yöndeyse açı büyüklüğü uyarısı anlamsız; yalnız bunu söyle
                warns.append("Fotoğraftaki baş ters yöne dönük. Sağ ve sol fotoğraflar yer değiştirmiş olabilir.")
            # ±90°: 90 − (20+15) = 55° = silhouette.PROFILE_MIN_YAW; ≥55° ölçülen profil zaten siluette kullanılıyor
            elif abs(abs(yaw) - abs(exp)) > YAW_TOL + (15 if abs(exp) > 60 else 0):
                if abs(yaw) < abs(exp):
                    warns.append(f"Fotoğraftaki başın biraz daha yana dönük olması gerekiyor ({target}).")
                else:
                    warns.append(f"Fotoğraftaki baş gereğinden fazla dönük ({target} olmalı).")
    if expected_pose == "bottom":
        if view.yaw_deg is not None and abs(view.yaw_deg) > YAW_TOL:
            warns.append("Alttan fotoğrafta baş sağa ya da sola dönük olmamalı; yalnız geriye yatık olmalı.")
        if view.pitch_deg is not None and view.pitch_deg > BOTTOM_MIN_TILT:
            warns.append("Burun delikleri görünmüyor. Fotoğraftaki başın biraz daha geriye yatık olması gerekiyor.")
        warns += _condition_checks(view, front=False)
        return warns
    if view.pitch_deg is not None and abs(view.pitch_deg) > 25:
        warns.append("Fotoğraftaki baş öne ya da arkaya fazla eğik; baş düz olmalı.")
    if view.yaw_deg is not None and abs(view.yaw_deg) < 60:
        warns += _condition_checks(view, front=abs(view.yaw_deg) < 15)
    return warns


PROFILE_MIN_HEAD_FRAC = 0.01   # yüz+saç pikseli / görüntü; bunun altında kafa seçilemedi sayılır


def _image_checks(crop: np.ndarray) -> list[str]:
    """Kırpılmış yüz/kafa bölgesinde bulanıklık ve parlaklık."""
    warns: list[str] = []
    if crop.size == 0:
        return warns
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(gray, (256, max(1, round(256 * gray.shape[0] / max(gray.shape[1], 1)))))
    if cv2.Laplacian(g, cv2.CV_64F).var() < 25:
        warns.append("Fotoğraf bulanık. Telefon sabit tutularak yeniden çekilmeli.")
    m = float(g.mean())
    if m < 60:
        warns.append("Fotoğraf çok karanlık. Daha aydınlık bir yerde çekilmeli.")
    elif m > 215:
        warns.append("Fotoğraf çok parlak. Doğrudan ışık ya da flaş olmadan çekilmeli.")
    return warns


def _profile_checks(view: View) -> list[str]:
    """Yüz noktaları bulunamayan profil (±90°) fotoğrafı: segmenter kafayı seçebiliyor mu, kalite yeterli mi."""
    if view.seg is None:
        segment(view)
    head = (view.seg == SEG_FACE) | (view.seg == SEG_HAIR)
    if head.mean() < PROFILE_MIN_HEAD_FRAC or not (view.seg == SEG_FACE).any():
        return ["Profil fotoğrafında baş seçilemedi. Başın tam yandan ve tamamen göründüğü, sade arka planlı "
                "bir fotoğraf gerekiyor."]
    ys, xs = np.nonzero(view.seg == SEG_FACE)
    return _image_checks(view.image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])


# Şartname çekim koşulları: gözlüksüz, nötr ifade, alın açık, eşit ışık.
# Eşikler dev setinde ölçüldü (gözlüksüz köprü ≤ 0.24, gözlüklü ≥ 0.80).
GLASSES_BRIDGE = 0.45
SMILE_MAX, JAW_OPEN_MAX, BLINK_MAX = 0.5, 0.25, 0.55
FOREHEAD_HAIR_MAX = 0.08   # saçsız alınlarda ≤ 0.02; yarı kapalı alın ≈ 0.11
LIGHT_DIFF_MAX = 0.35


def _poly_mask(h, w, pts) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(cv2.convexHull(np.asarray(pts, np.float32))[:, 0]).astype(np.int32)], 1)
    return m.astype(bool)


def glasses_score(view: View) -> float:
    """Burun köprüsünde (iki iç göz köşesi arası, nasion yüksekliği) yatay kenar gücü / parlaklık.
    Gözlük köprüsü burada güçlü yatay kenar bırakır; çıplak burun sırtında kenar zayıftır."""
    l = view.lmk
    iod = float(np.linalg.norm(l[33] - l[263]))
    if iod < 10:
        return 0.0
    x0, x1 = sorted([float(l[133, 0]), float(l[362, 0])])
    yc, dy = float(l[168, 1]), 0.12 * iod
    sc = 200.0 / iod
    pad = int(0.3 * iod)
    X0, Y0 = max(int(x0) - pad, 0), max(int(yc - dy) - pad, 0)
    crop = view.image[Y0:int(yc + dy) + pad, X0:int(x1) + pad]
    if crop.size == 0:
        return 0.0
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32), None, fx=sc, fy=sc,
                   interpolation=cv2.INTER_AREA)
    sy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    a0 = int((x0 - X0 + 0.15 * (x1 - x0)) * sc); a1 = int((x1 - X0 - 0.15 * (x1 - x0)) * sc)
    b0 = int((yc - dy - Y0) * sc); b1 = int((yc + dy - Y0) * sc)
    reg = sy[b0:b1, a0:a1]
    if reg.size == 0:
        return 0.0
    return float(np.percentile(reg.mean(1), 90) / (g[b0:b1, a0:a1].mean() + 1.0))


def _condition_checks(view: View, front: bool) -> list[str]:
    warns: list[str] = []
    l = view.lmk
    h, w = view.hw
    if glasses_score(view) > GLASSES_BRIDGE:
        warns.append("Fotoğraftaki kişi gözlüklü görünüyor. Gözlük olmadan çekilmiş bir fotoğraf gerekiyor.")
    b = view.blend
    if b:
        smile = max(b.get("mouthSmileLeft", 0), b.get("mouthSmileRight", 0))
        if smile > SMILE_MAX or b.get("jawOpen", 0) > JAW_OPEN_MAX:
            warns.append("Yüz ifadesi nötr olmalı: fotoğraftaki kişi gülümsememeli, ağzı kapalı olmalı.")
        if min(b.get("eyeBlinkLeft", 0), b.get("eyeBlinkRight", 0)) > BLINK_MAX:
            warns.append("Fotoğraftaki gözler kapalı görünüyor. Gözlerin açık olduğu bir fotoğraf gerekiyor.")
    if not front:
        return warns
    brows = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
    if view.seg is not None:
        m = _poly_mask(h, w, l[brows + [54, 103, 67, 109, 10, 338, 297, 332, 284]])
        if m.any() and float((view.seg[m] == SEG_HAIR).mean()) > FOREHEAD_HAIR_MAX:
            warns.append("Saç alnı kapatıyor. Alnın açık olduğu bir fotoğraf gerekiyor.")
    lab = cv2.cvtColor(view.image, cv2.COLOR_RGB2Lab)[..., 0]
    ml = _poly_mask(h, w, l[[116, 117, 118, 101, 205, 187, 123]])
    mr = _poly_mask(h, w, l[[345, 346, 347, 330, 425, 411, 352]])
    if ml.any() and mr.any():
        a, c = float(lab[ml].mean()), float(lab[mr].mean())
        if abs(a - c) / max(a, c, 1.0) > LIGHT_DIFF_MAX:
            warns.append("Yüzün bir tarafı diğerinden çok daha karanlık. Işığın yüze karşıdan ve eşit geldiği bir "
                         "yerde çekilmeli.")
    return warns


_seg_lock = threading.Lock()
_segmenter = None
# selfie_multiclass sınıfları: 0 arka plan, 1 saç, 2 vücut cildi, 3 yüz cildi, 4 kıyafet, 5 diğer
SEG_BACKGROUND, SEG_HAIR, SEG_BODY, SEG_FACE, SEG_CLOTHES, SEG_OTHER = range(6)


def get_segmenter():
    global _segmenter
    with _seg_lock:
        if _segmenter is None:
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(config.SEGMENTER_TFLITE)),
                running_mode=vision.RunningMode.IMAGE,
                output_category_mask=True, output_confidence_masks=False,
            )
            _segmenter = vision.ImageSegmenter.create_from_options(opts)
        return _segmenter


def segment(view: View) -> np.ndarray:
    """(h,w) uint8 sınıf maskesi; view.seg'e de yazılır."""
    import mediapipe as mp

    h, w = view.hw
    s = min(1.0, 1024 / max(h, w))
    small = cv2.resize(view.image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else view.image
    segmenter = get_segmenter()
    with _mp_lock:
        res = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
        cat = res.category_mask.numpy_view().astype(np.uint8)   # kopya: sonuç belleği kilit içinde okunur
    if cat.ndim == 3:
        cat = cat[..., 0]
    cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)
    view.seg = cat
    return cat
