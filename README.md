# Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht, 5–6 Aralık 2026).

Üç telefon fotoğrafından (ön, sağ 45°, sol 45°) kişiye özgü, dokulu bir FLAME 3D kafa üretir.
Burun araçlarıyla mm/derece cinsinden düzenleme ve öncesi/sonrası karşılaştırma sunar.
**Tüm işlem yerelde çalışır; hiçbir fotoğraf dış servise gönderilmez.**

## Donanım
- HP Victus, RTX 4060 Laptop (8 GB VRAM), 16 GB RAM, Windows 11 + WSL2 Ubuntu 24.04
- Backend `cuda`, `mps` veya `cpu` üzerinde çalışır (CPU/MPS yavaştır).

## Kurulum (WSL2 Ubuntu 24.04)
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

Çalıştırma: `uvicorn app.main:app --host 0.0.0.0 --port 8000`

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
`backend/app/`:

| Modül | Görev |
|---|---|
| `landmarks.py` | EXIF yönü, odak uzaklığı tahmini, MediaPipe 478 nokta + yaw/pitch, segmentasyon, Türkçe kalite uyarıları |
| `embedding.py`, `embedding_own.py` | MediaPipe→FLAME eşlemesi (457 nokta). **Varsayılan: kendi eşlememiz** — göz/dudak konturları, burun kanadı oluğu, burun ucu/kökü/subnasale/çene FLAME şablon geometrisinden çıkarılır, MediaPipe canonical mesh TPS ile oturtulur. MICA'ya bağımlı değil. `EMBEDDING=mica` yalnız karşılaştırma için |
| `fit.py` | Çoklu görüntü fit: ortak shape β/ifade ψ/çene + görüntü başına kamera (PnP başlangıç), yanak/çene ovali landmark'ları yandan bakılan yerde mesh siluetine kayar (kayan kontur, `CONTOUR=0` ile kapanır), ardından burun maskesine sınırda sönen vertex offset'leri (Laplacian düzgünlük); iris tabanlı metrik ölçek |
| `texture.py` | UV texel→3D (cache), Open3D derinlik haritasıyla görünürlük, cos³ ağırlık, Lab renk eşitleme, çok bantlı karışım, pull-push dolgu |
| `export.py` | GLB: ilk 5023 vertex FLAME sırası, UV dikiş kopyaları sonda (`meta.seam_duplicates`) |
| `topology.py` | Burun anchor'ları, ayna eşlemesi (şablondan bir kez hesaplanır) |
| `pipeline.py`, `main.py` | Orkestrasyon, adım süreleri, ısınma, FastAPI |

Poz kuralı: `right45` = kişinin **sağ yanağı** kameraya dönük (kişi başını kendi soluna çevirir), `yaw_deg > 0`.

## Kullanılan modeller, veriler ve lisanslar

| Bileşen | Kullanım | Lisans | Ticari kullanım |
|---|---|---|---|
| PyTorch / torchvision | Optimizasyon | BSD-3-Clause | ✅ |
| MediaPipe Face Landmarker | 478 yüz noktası, poz kontrolü | Apache-2.0 | ✅ |
| Open3D | Görünürlük için raycasting | MIT | ✅ |
| trimesh | Mesh / GLB çıktısı | MIT | ✅ |
| OpenCV | Görüntü işleme | Apache-2.0 | ✅ |
| FastAPI / Uvicorn | API | MIT / BSD-3-Clause | ✅ |
| FLAME 2023 Open (`flame2023_Open.pkl`) | Kafa şablonu | CC-BY-4.0 | ✅ (atıf gerekli) |
| FLAME Vertex Masks (`FLAME_masks.pkl`) | Burun bölgesi vertex'leri | FLAME lisansı | ? |
| FLAME texture space UV (`flame_uv.npz`, `head_template_uv.obj`) | UV haritası (yalnız vt/ft; doku kişinin fotoğrafından) | CC BY-NC-SA | ⚠️ **NC — ticari değil** |
| MICA / metrical-tracker `mediapipe_landmark_embedding.npz` | Yalnız karşılaştırma (`EMBEDDING=mica`); **teslim sürümünde kullanılmıyor** | MPI non-commercial research | ⚠️ **NC — ticari değil** |
| MediaPipe `canonical_face_model.obj` | Kendi MediaPipe→FLAME eşlememiz | Apache-2.0 | ✅ |
| MediaPipe Selfie Multiclass Segmenter | Arka plan / saç / ten maskesi | Apache-2.0 | ✅ |
| nvdiffrast (opsiyonel) | CUDA rasterizer | NVIDIA Source Code License | ⚠️ **NC — ticari değil** |

## Kişisel veri
Yüz fotoğrafları, videolar ve üretilen modeller yalnız yerel diskte tutulur, `.gitignore` ile repodan
hariç tutulur ve etkinlik sonunda silinir.
