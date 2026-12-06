# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026).

Üç telefon fotoğrafından (ön, sağ 45°, sol 45°) kişiye özgü, dokulu bir FLAME 3D kafa üretir. İsteğe bağlı
olarak sağ/sol profil (±90°), alttan çekim ve kısa video da kullanılır.
Burun araçlarıyla mm/derece cinsinden düzenleme ve öncesi/sonrası karşılaştırma sunar.
**Tüm işlem yerelde çalışır; hiçbir fotoğraf dış servise gönderilmez.**

## Donanım
- **Test ve demo makinesi (backend + arayüz tek makinede):** HP Victus, RTX 4060 Laptop (8 GB VRAM), 16 GB RAM,
  Windows 11 + WSL2 Ubuntu 24.04
- Arayüz geliştirme: MacBook M4 (arayüz tarayıcıda çalışır, GPU gerektirmez)
- Backend `cuda`, `mps` veya `cpu` üzerinde çalışır (CPU/MPS yavaştır).

## Kurulum

### Backend (WSL2 Ubuntu 24.04)
```bash
sudo apt install -y build-essential git ffmpeg libgl1 libglib2.0-0 libegl1 libgles2 python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
cd backend
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu126
python scripts/verify_env.py
scripts/download_assets.sh      # MediaPipe modelleri (+ yalnız karşılaştırma için MICA eşlemesi)
```
FLAME dosyaları repoda `assets/flame/` altında (repo private; bkz. `assets/flame/LICENSE_NOTE.md`).

### Arayüz (Node.js ^20.19 veya ≥ 22.12)
```bash
cd frontend
npm ci
npm run build                   # → frontend/dist (backend bunu aynı adresten sunar)
```

## Çalıştırma
```bash
cd backend && source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Tarayıcıda `http://localhost:8000` açılır: `frontend/dist` varsa arayüz ve API aynı adresten sunulur.
Sunucu açılışta FLAME, MediaPipe ve CUDA'yı yükleyip bir ısınma çalıştırması yapar.

Arayüz geliştirme modu (ayrı makinede): `frontend/.env.example` → `frontend/.env.local` kopyalanır,
`VITE_API_URL` backend adresine ayarlanır, `npm run dev` ile `:5173` açılır.

Sunucusuz deneme: `python scripts/run_local.py data/<klasör>` (klasörde `front.jpg`, `right45.jpg`, `left45.jpg`;
opsiyonel `right90.jpg`, `left90.jpg`). Çıktı `backend/outputs/<klasör>/`, ara görseller `backend/debug/<klasör>/`.
Fotoğrafsız test için `python scripts/synth_test.py` sentetik (yüzsüz, FLAME render) görüntüler üretir.

**Duman testi (canlı test öncesi, her değişiklikten sonra):** `python scripts/smoke_all.py --quick` tüm
`data/dev*/<kişi>` klasörlerini uçtan uca üretir ve süre / odak / fit hatası / siluet / video / uyarı tablosu basar;
hata varsa çıkış kodu 1. `--force-safe` güvenli modu sınar, `--hair both --library` saçlı/saçsız çiftleri uygulamanın
kayıtlı modellerine yazar. Çıktılar varsayılan olarak `backend/debug/smoke/` altına gider.

**Güvenli mod:** `/reconstruct` beklenmeyen bir hatada isteği bir kez odak tahmini, profil siluet, saç, video ve debug
görselleri kapalı olarak tekrar üretir (`meta.safe_mode = true`, Türkçe uyarı). Acil kapama bayrakları: `VIDEO=0`,
`HAIR=0`, `FOCAL_ESTIMATE=0`, `CONTOUR=0`.

## Mimari
```
Tarayıcı (React + Three.js)                    Backend (FastAPI + PyTorch, yerel GPU)
 yükleme + anlık foto kontrolü ── /check ──▶  MediaPipe kalite/poz kontrolü
 "Model oluştur"             ── /reconstruct ─▶ landmark → odak tahmini → çoklu görüntü FLAME fit
                                                 (+ profil siluet) → burun deliği → metrik ölçek (iris)
                                                 → saç hacmi → doku (UV, + video kareleri) → GLB
 dokulu GLB ◀───────────────────────────────── outputs/<id>/model.glb
 burun araçları, karşılaştırma, ölçüm, fark haritası, pafta, dışa aktarma → tamamen tarayıcıda
```
Backend modeli FLAME topolojisinde (5023 vertex, metre, +y yukarı, +z ileri) üretir. Burun bölgeleri bu sabit
topoloji üzerinde bir kez tanımlandığı için (`frontend/public/flame/topology.json`, `tools/export_template.py`
üretir) araçlar her kişide aynı vertex'lere bağlanır. API sözleşmesi: `docs/BACKEND_CONTRACT.md`.

### Backend — `backend/app/`

| Modül | Görev |
|---|---|
| `config.py`, `flame.py` | Yollar, cihaz seçimi (`cuda` > `mps` > `cpu`); FLAME 2023 Open, saf PyTorch LBS |
| `landmarks.py` | EXIF yönü, odak uzaklığı tahmini, MediaPipe 478 nokta + yaw/pitch, segmentasyon, Türkçe kalite uyarıları |
| `embedding.py`, `embedding_own.py` | MediaPipe→FLAME eşlemesi (457 nokta). **Varsayılan: kendi eşlememiz** — göz/dudak konturları, burun kanadı oluğu, burun ucu/kökü/subnasale/çene FLAME şablon geometrisinden çıkarılır, MediaPipe canonical mesh TPS ile oturtulur. MICA'ya bağımlı değil. `EMBEDDING=mica` yalnız karşılaştırma için |
| `fit.py` | Çoklu görüntü fit: ortak shape β/ifade ψ/çene + görüntü başına kamera (PnP başlangıç), yanak/çene ovali landmark'ları yandan bakılan yerde mesh siluetine kayar (kayan kontur, `CONTOUR=0` ile kapanır), ardından burun maskesine sınırda sönen vertex offset'leri (Laplacian düzgünlük); iris tabanlı metrik ölçek |
| `silhouette.py` | Profil siluetiyle burun inceltme, rasterizer'sız: fotoğraftaki baş sınırı (segmenter + GrabCut) ile mesh'in orta çizgi profili arasında iki yönlü 2D chamfer |
| `render.py` | Rasterizer'sız render: Open3D raycast ile derinlik / üçgen id / barycentric |
| `nostril.py` | Burun altı ve delik oyukları: FLAME şablonunun delik şekli kişinin burun tabanına afin oturtulur; delik içi doku ağırlıkları |
| `hair.py` | Saç hacmi (visual hull): kafa derisi vertex'leri baş maskesinin içinde kalacak kadar dışa itilir; topoloji değişmez |
| `video.py` | Videodan ara açı kareleri seçilir, sabit mesh'e kamera olarak hizalanır, dokuya düşük ağırlıkla eklenir (şekle girmez) |
| `texture.py` | UV texel→3D (cache), Open3D derinlik haritasıyla görünürlük, cos³ ağırlık, Lab renk eşitleme, çok bantlı karışım, pull-push dolgu |
| `export.py` | GLB: ilk 5023 vertex FLAME sırası, UV dikiş kopyaları sonda (`meta.seam_duplicates`) |
| `topology.py` | Burun anchor'ları, ayna eşlemesi (şablondan bir kez hesaplanır) |
| `library.py` | Kayıtlı modeller (`outputs/<id>/`), yalnız bu bilgisayarda |
| `pipeline.py`, `main.py` | Orkestrasyon, adım süreleri, güvenli mod, ısınma, FastAPI |

Poz kuralı: `right45` = kişinin **sağ yanağı** kameraya dönük (kişi başını kendi soluna çevirir), `yaw_deg > 0`.

### Arayüz — `frontend/src/` (Vite + React + TypeScript, Three.js / react-three-fiber, zustand)

| Modül | Görev |
|---|---|
| `components/UploadScreen.tsx`, `photoCheck.ts` | Etiketli yükleme alanları ve örnek poz çizimleri, anlık foto kontrolü + `/check` uyarıları, ilerleme ve geçen süre |
| `components/Viewer.tsx`, `views.ts` | Dokulu 3D model; döndürme / yakınlaştırma, 6 sabit kameralı standart görünüm, yan yana ve perde karşılaştırma |
| `deform/weights.ts`, `deform/tools.ts` | Burun bölgesi ağırlıkları (kenara doğru yumuşak azalma), 6 temel araç ve 3 ek araç (burun kökü, burun uzunluğu, kanat açıklığı); değerler mm / derece, genişlik araçları orta çizgiye göre simetrik |
| `components/ToolPanel.tsx`, `store.ts` | Araç kaydırıcıları, araç seçilince referans görünüme geçiş, geri al / ileri al / sıfırla |
| `deform/measure.ts`, `deform/diffmap.ts` | Ölçüm çizgileri (alın–burun, burun–dudak açısı, uç çıkıklığı, burun uzunluğu, kanat genişliği) ve mm fark haritası |
| `pafta.ts`, `components/ExportMenu.tsx` | 6 görünüm öncesi/sonrası pafta (PNG / PDF); orijinal dokulu GLB, düzenlenmiş GLB ve değişiklik JSON'u |
| `components/SavedModels.tsx`, `components/Clock.tsx` | Kayıtlı modeller; canlı testte ekran kaydı için ekranda saat |

## Kullanılan modeller, veriler ve lisanslar

Hiçbir model sıfırdan eğitilmedi; hepsi hazır, açık modeller ve veriler. Ücretli ya da kapalı API kullanılmadı.

### Modeller ve veriler

| Bileşen | Kullanım | Lisans | Ticari kullanım |
|---|---|---|---|
| FLAME 2023 Open (`flame2023_Open.pkl`) | Kafa şablonu, şekil/ifade uzayı | CC-BY-4.0 | ✅ (atıf gerekli) |
| FLAME Vertex Masks (`FLAME_masks.pkl`) | Burun bölgesi; göz küresi, kulak, yüz bölgeleri (eşleme ve saç hacminde korunan alanlar) | FLAME lisansı (ticari olmayan bilimsel kullanım) | ⚠️ **NC — ticari değil** |
| FLAME texture space UV (`flame_uv.npz`, `head_template_uv.obj`) | UV haritası (yalnız vt/ft; doku kişinin fotoğrafından) | CC BY-NC-SA | ⚠️ **NC — ticari değil** |
| MediaPipe Face Landmarker | 478 yüz noktası, poz kontrolü | Apache-2.0 | ✅ |
| MediaPipe Selfie Multiclass Segmenter | Arka plan / saç / ten maskesi | Apache-2.0 | ✅ |
| MediaPipe `canonical_face_model.obj` | Kendi MediaPipe→FLAME eşlememiz | Apache-2.0 | ✅ |
| MICA / metrical-tracker `mediapipe_landmark_embedding.npz` | Yalnız karşılaştırma (`EMBEDDING=mica`); **teslim sürümünde kullanılmıyor**, repoda yok | MPI non-commercial research | ⚠️ **NC — ticari değil** |

### Kütüphaneler

| Bileşen | Kullanım | Lisans | Ticari kullanım |
|---|---|---|---|
| PyTorch / torchvision | Fit optimizasyonu, FLAME LBS | BSD-3-Clause (paketteki 3. taraf bileşenler Apache-2.0 / MIT / BSD) | ✅ |
| NumPy / SciPy | Sayısal işlemler, KD-ağaç, RBF/TPS interpolasyon, seyrek matrisler | BSD-3-Clause | ✅ |
| OpenCV (contrib + headless) | Görüntü işleme, GrabCut, video okuma | Apache-2.0 | ✅ |
| Pillow | Görüntü okuma, EXIF | MIT-CMU | ✅ |
| pillow-heif | iPhone HEIC/HEIF fotoğrafları | Kaynak BSD-3-Clause; **kurulan binary wheel GPLv2** (içindeki x265 GPLv2, libheif / libde265 LGPLv3) | ✅ (copyleft: dağıtımda kaynak açma yükümlülüğü) |
| Open3D | Görünürlük için raycasting | MIT | ✅ |
| trimesh | Mesh / GLB çıktısı | MIT | ✅ |
| FastAPI / Uvicorn / python-multipart | API | MIT / BSD-3-Clause / Apache-2.0 | ✅ |
| React / React DOM | Arayüz | MIT | ✅ |
| Three.js, three-stdlib, @react-three/fiber, @react-three/drei | 3D görüntüleme, GLB okuma/yazma | MIT | ✅ |
| zustand | Arayüz durumu (geri al / ileri al) | MIT | ✅ |
| Vite / TypeScript | Derleme | MIT / Apache-2.0 | ✅ |
| nvdiffrast (**kurulu değil, kodda kullanılmıyor**; render Open3D raycast ile) | CUDA rasterizer | NVIDIA Source Code License | ⚠️ **NC — ticari değil** |

Denenip bırakılan: VGGT (az görüntüden geometri). Teslim sürümünde kodu ve ağırlıkları yok.

### Ticari kullanım notu
Teslim sürümünde ticari kullanıma kapalı iki bileşen var: FLAME UV haritası ve FLAME vertex maskeleri. Ticari bir
ürün için ikisi de değiştirilmeli: UV, FLAME topolojisi üzerinde kendi UV açılımıyla; burun ve yüz bölgeleri,
şablon üzerinde kendi vertex seçimimizle. HEIC desteği isteğe bağlıdır; GPL'den kaçınmak için pillow-heif
kaldırılıp HEIC fotoğraflar önceden JPG'ye çevrilebilir.

## Kişisel veri
- Uygulama yüz fotoğraflarını, videoları ve üretilen modelleri hiçbir dış servise, buluta ya da API'ye göndermez;
  bütün hesaplama test makinesinde yapılır ve dosyalar yalnız yerel diskte tutulur. Yarışma gereği test modelleri
  yalnız organizasyonun teslim paneline yüklenir.
- `data/`, `outputs/`, `debug/`, `uploads/`, `backend/cache/` ve fotoğraf / video / GLB uzantıları `.gitignore`
  ile repodan hariç tutulur.
- Gönüllülerin fotoğrafları, videoları ve bunlardan üretilen modeller etkinlik sonunda silinir.
