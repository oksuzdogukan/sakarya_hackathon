# CLAUDE.md — Fotoğraftan 3D Burun Simülasyonu (Hackathon)

Marmara Bölgesi Yapay Zekâ Hackathonu, Pro Sicht, 5–6 Aralık 2026. 2 kişilik ekip:
- **alidumn** → ML/backend (bu repo `backend/`), HP Victus RTX 4060 Laptop 8 GB, Windows 11 + WSL2.
- **Doğukan (oksuzdogukan)** → frontend (`frontend/`), MacBook M4. Repo sahibi.

Tam yarışma şartnamesi: `Hackathon_3D_Burun_Yarisma_Raporu.pdf` (repoda değil). Özeti aşağıda.

## Takvim — kritik
- **Kod dondurma: 6 Aralık 12:30.** Sürüm etiketlenir, test üretimi o sürümle yapılır.
- **12:30–13:00 canlı test:** gizli setteki 3 kişinin fotoğraf+videosu verilir. Ekran kaydı (saat görünür) ile süre ölçülür.
- **Kişi 1'in modeli 10 dakikada çıkmazsa takım SIFIR puan alır. Sağlamlık 1. öncelik.** Kişi 2 ve 3: +5'er.

## Puanlama (100 + 35 bonus)
- A. Benzerlik 40: jüri modeli kişinin fotoğraflarıyla profil (±90°), ön ve alt açılardan gözle karşılaştırır. Ten, kaş, göz, dudak fotoğraftan gelmeli. **Dokusuz mesh ya da 2D çıktı → A = 0.** Burun ortalama olamaz, kişinin kendi burnu olmalı.
- B. Burun araçları 30 · C. Öncesi/sonrası 20 · D. Sunum 10.
- Hız bonusu (yüklemeden düzenlenebilir modele): <1 dk +20, <3 dk +10, <5 dk +5. **Backend hedefi: < 30 sn.**
- Video da kullanılırsa +5.

## Mutlak kurallar
- **Yüz fotoğrafları/videoları/üretilen modeller internete çıkmaz.** Colab yok, dış API yok, GitHub'a commit yok. `.gitignore` bunları dışlar; yeni çıktı klasörü eklersen onu da dışla. Debug PNG'leri yüz içerir → `debug/` asla commit'lenmez.
- Ücretli ya da kapalı 3D API yasak. Açık modeller serbest; **her model/verinin lisansı README'deki tabloya eklenir, NC olanlar ⚠️ ile işaretlenir.**
- Kod saf PyTorch; cihaz `cuda` > `mps` > `cpu` otomatik seçilir. Pipeline Mac'te de (yavaş) çalışmalı.
- nvdiffrast yalnız CUDA varsa açılan **opsiyonel** iyileştirme; zorunlu bağımlılık olamaz (NC lisanslı, şu an kurulu da değil).

## Ortam (kuruldu ve doğrulandı, 5 Aralık)
- Repo **`~/hackathon`** (Linux diski). `/mnt/c` altında ÇALIŞMA (yavaş, CRLF sorunları).
- `backend/.venv`: Python 3.11.18 (uv), **torch 2.14.1+cu126**, torchvision 0.29.1+cu126, mediapipe 1.3.0, open3d 0.20.0, opencv 5.1.0 (contrib + headless ikisi de kurulu, aynı sürüm, dokunma), trimesh 5.2.2, fastapi 0.165.2, numpy 2.4.6, scipy 1.17.1. Sürümler `backend/requirements.txt`'te sabit.
- Doğrulama: `cd backend && .venv/bin/python scripts/verify_env.py` → "HEPSİ OK".
- Ağ çok yavaş (torch kurulumu 48 dk sürdü). **`~/.cache/uv` (8 GB) silinmez**; yeni paket eklerken bunu hesaba kat, büyük indirmelerden kaçın.
- uv: `~/.local/bin/uv`. Paket eklemek: `uv pip install <pkt>` sonra `requirements.txt`'i güncelle.
- `.wslconfig`: 12 GB RAM, 8 GB swap, `networkingMode=mirrored` → WSL'deki `:8000` Windows'tan `localhost:8000` ile erişilir. Firewall 8000/5173 açık.
- CUDA toolkit / nvcc kurulu DEĞİL (gerekirse yalnız wsl-ubuntu reposundan `cuda-toolkit-12-6`, asla `cuda` meta paketi ya da Linux NVIDIA sürücüsü).

## Varlıklar (repoda, private)
FLAME dosyaları **repo kökünde `assets/flame/`** (backend/assets değil!) — backend bu yolu config'ten okumalı:
- `flame2023_Open.pkl` — FLAME 2023 Open, CC-BY-4.0. chumpy gerekirse pickle yüklerken stub/yamayla çöz, chumpy kurma.
- `FLAME_masks.pkl` — vertex maskeleri ("nose" dahil), FLAME lisansı.
- `flame_uv.npz`, `head_template_uv.obj` — UV (vt/ft), texture space'ten; **CC BY-NC-SA ⚠️ NC**.
- Lisans notu: `assets/flame/LICENSE_NOTE.md`.
- Henüz yok, indirilecek: MediaPipe `face_landmarker.task` (Apache-2.0), MICA `mediapipe_landmark_embedding.npz` (lisansı kontrol et, README'ye ekle). `*.task` gitignore'da.

## Frontend sözleşmesi — DEĞİŞTİRMEDEN ÖNCE KULLANICIYA SOR
**Tek doğru kaynak: `docs/BACKEND_CONTRACT.md`** (Doğukan yazdı). Önce onu oku; özet:
- `GET /health` → 200
- `POST /check` (multipart): `photo` + `pose` ∈ {`front`, `right45`, `left45`, `right90`, `left90`} → `{ok, warnings: [str], yaw_deg}`
- `POST /reconstruct` (multipart): zorunlu `front`, `right45`, `left45`; opsiyonel `right90`, `left90`, `video` → `{id, glb_url, meta}`
  - `glb_url` göreli olabilir (`/outputs/<id>/head.glb`).
  - `meta = {units: "m", timings: {adım: saniye}, warnings: [str]}` — anchor / mirror_map / nose_vertex_ids GÖNDERİLMEZ; frontend bunları `frontend/public/flame/topology.json`'dan alır.
- Hata: HTTP 4xx/5xx + `{"detail": "Türkçe, teknik olmayan açıklama"}`. CORS `allow_origins=["*"]`.
- **GLB yalnız `tools/flame_glb.py` → `write_glb(path, v, f, vt, ft, texture_png)` ile yazılır** (`load_flame_template("assets/flame")`). `v`: (5023, 3), **metre**, +y yukarı, +z ileri (yüz +z'ye bakar), orta çizgi x≈0. Topoloji farklıysa frontend hata verir.
- Doku PNG'si FLAME UV düzeninde, sıradan resim gibi (satır 0 = v=1); v çevirmeyi `write_glb` yapar.
- Çalıştırma: `uvicorn app.main:app --host 0.0.0.0 --port 8000` (`backend/` içinden). Son aşamada `frontend/dist` FastAPI'den statik sunulur; test günü her şey tek makinede.
- Uyarı metinleri **Türkçe ve teknik olmayan dilde**, **fotoğrafı anlatır, fotoğraftaki kişiye "siz" diye hitap etmez** (yükleyen kişi fotoğraftaki kişi olmayabilir): "Fotoğraftaki başın biraz daha yana dönük olması gerekiyor (yaklaşık 45°).", "Yüzün bir kısmı kadrajın dışında kalmış. Fotoğraf biraz daha uzaktan çekilmeli." gibi. "Başınızı çevirin" / "Gözlüğünüzü çıkarın" değil.
- Repo yapısı: `frontend/` (Vite + React + TS, Three.js), `tools/` (`flame_glb.py`, `export_template.py`), `docs/`, `assets/flame/`, `backend/`.

## 2. Adım — backend pipeline (sıradaki iş)
Önce **uçtan uca çirkin ama çalışan MVP** (landmark fit + basit doku + GLB), sonra kalite. Pipeline baştan N görüntüyü destekler.
1. **Fotoğraf kontrolü:** MediaPipe Face Landmarker (478 nokta, iris). Yüz var mı, bulanıklık (Laplacian varyansı), parlaklık, yaw beklenen pozla (0°, +45°, −45°) uyumlu mu.
2. **Çoklu görüntü FLAME fit:** MediaPipe→FLAME eşleme (MICA embedding). Ortak shape β, görüntü başına poz + kamera. Kayıp: landmark reprojection + shape regularizasyonu.
3. **Burun inceltme (en kritik):** ±45° (varsa ±90°) görüntülerde yüz/kafa siluetini çıkar (MediaPipe segmenter ya da BiSeNet). Mesh siluet kenarı vertex'lerini projekte edip 2D chamfer (rasterizer'sız). FLAME "nose" maskesine vertex offset + Laplacian smoothing. Amaç: profilde kemer, uç ve açının fotoğrafla örtüşmesi.
4. **Metrik ölçek:** iris çapı ≈ 11.7 mm → mesh gerçek ölçeğe (metre). 1 mm kaydırıcı = modelde 1 mm.
5. **Doku:** FLAME UV; texel→3D eşlemesi bir kez hesaplanıp cache'lenir. Görüntü başına texel projeksiyonu, görünürlük Open3D raycast, ağırlık cos(normal, bakış). Görüntüler arası renk eşitleme, multiband/Poisson blending, görünmeyen yerler ortalama ten rengi. Çıktı 2048×2048 PNG.
6. **Video (sonra):** yaw'a göre 4–6 frame seç, ek görüntü olarak ver.
7. **Isınma:** sunucu açılışında FLAME, MediaPipe, CUDA yüklenir + sahte bir çalıştırma.

## Çalışma şekli
- Her adımın süresini logla ve `meta.timings`'e koy.
- Ara çıktıları `backend/debug/` altına PNG olarak kaydet (landmark overlay, siluet karşılaştırması, doku). Kullanıcı kendi yüzüyle test edip görsel kontrol ediyor; Windows'tan `\\wsl.localhost\Ubuntu-24.04\home\alidumn\hackathon\backend\debug` ile bakar.
- Commit/push yalnız kullanıcı isteyince. Kullanıcıyla Türkçe konuş.
