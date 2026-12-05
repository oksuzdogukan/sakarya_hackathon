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
sudo apt install -y build-essential git ffmpeg libgl1 libglib2.0-0 libegl1 python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
cd backend
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu126
python scripts/verify_env.py
```
FLAME dosyaları repoda `assets/flame/` altında (repo private; bkz. `assets/flame/LICENSE_NOTE.md`).

Çalıştırma: `uvicorn app.main:app --host 0.0.0.0 --port 8000`

## Mimari
_(2. Adımda doldurulacak)_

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
| MICA `mediapipe_landmark_embedding` | MediaPipe→FLAME eşleme | _2. Adımda kontrol edilecek_ | ? |
| nvdiffrast (opsiyonel) | CUDA rasterizer | NVIDIA Source Code License | ⚠️ **NC — ticari değil** |

## Kişisel veri
Yüz fotoğrafları, videolar ve üretilen modeller yalnız yerel diskte tutulur, `.gitignore` ile repodan
hariç tutulur ve etkinlik sonunda silinir.
