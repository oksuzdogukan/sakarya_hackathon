# Backend ↔ Frontend sözleşmesi

## Endpoint'ler
| Yöntem | Yol | Girdi | Çıktı |
|---|---|---|---|
| GET | `/health` | — | 200 |
| POST | `/check` | multipart: `photo`, `pose` (`front` \| `right45` \| `left45` \| `right90` \| `left90` \| `bottom`) | `{ok, warnings: [str], yaw_deg}` |
| POST | `/reconstruct` | multipart: `front`, `right45`, `left45` (zorunlu); `right90`, `left90`, `bottom`, `video` (opsiyonel); `hair` = `1`/`0` (opsiyonel, saç hacmi; yoksa sunucu varsayılanı = açık) | `{id, glb_url, meta}` (`meta.hair`: saç eklendi mi) |
| GET | `/models` | — | `[SavedModel]` (yeniden eskiye) |
| GET | `/models/{id}` | — | `SavedModel` + `meta` |
| PATCH | `/models/{id}` | JSON `{name?, edits?: {araç: değer}}` | `SavedModel` |
| DELETE | `/models/{id}` | — | `{ok: true}` |

- **Kayıtlı modeller:** her `/reconstruct` çıktısı `backend/outputs/<id>/` altında kalır (`model.glb`, `meta.json`,
  `thumb.jpg` = ön fotoğraftan yüz kırpması, `saved.json` = ad + burun ayarları). Hepsi yalnız bu bilgisayarda; gitignore'da.
  `SavedModel = {id, name, created_at, glb_url, thumb_url | null, edits, warnings}`.
  Frontend editörde ayarları (commit edilen değerler) ve adı otomatik PATCH'ler.

- `bottom` (alttan çekim): baş geriye eğik (yaklaşık 30–45° yukarı), sağa-sola dönük değil (yaw ≈ 0°);
  burun delikleri ve burun ucu alttan görünür. Burun tabanı / delik şekli ve alt görünüm dokusu için.
  Backend henüz kullanmıyorsa `/reconstruct`'ta yok sayabilir; `/check` hata dönerse frontend sessizce geçer.

- `glb_url` backend'e göre göreli olabilir (`/outputs/<id>/head.glb`); frontend `VITE_API_URL` ile birleştirir.
- `meta`: `{units: "m", timings: {adım: saniye}, warnings: [str]}` — anchor vb. GÖNDERMEYE GEREK YOK.
- `video` (opsiyonel): şekle girmez; videodan farklı açılardan 2–4 kare seçilip dokuya ek kaynak olarak eklenir.
  `meta.video_frames = [{name, yaw_deg, fit_error_px}]` (video yoksa ya da kullanılamadıysa `[]`), süre
  `meta.timings.video` / `video_pose`. Video okunamazsa model yine fotoğraflarla çıkar, `warnings`'e Türkçe not düşülür.
- `meta` ek opsiyonel alanlar (frontend "Model bilgisi" kutusunda gösterir, yoksa atlar): `safe_mode` (bool — model
  beklenmeyen bir hatadan sonra güvenli modda üretildi), `focal_mm` (EXIF'siz fotoğraflarda tahmin edilen 35 mm eşdeğer
  odak ya da `null`), `fit_error_px`, `silhouette_error_pct`, `photo_warnings`.
- Hata durumunda HTTP 4xx/5xx + `{"detail": "Türkçe, teknik olmayan açıklama"}` (frontend bunu kullanıcıya gösterir).
  422 yalnız kullanıcının düzeltebileceği durumlar içindir (ör. ön fotoğrafta yüz yok); iç hatalar 500.
- CORS açık (`allow_origins=["*"]`).
- Uyarı metinleri Türkçe ve teknik olmayan dilde (ör. "Yüz bulunamadı. Yüzünüz kadrajın ortasında olacak şekilde tekrar çekin.").

## GLB kuralları (ÖNEMLİ)
GLB **mutlaka** `tools/flame_glb.py` içindeki `write_glb(path, v, f, vt, ft, texture_png)` ile yazılmalı:

```python
from flame_glb import load_flame_template, write_glb
model, masks, vt, ft = load_flame_template("assets/flame")
# v: (5023, 3) kişiye özgü, METRE, hizalı: +y yukarı, +z ileri (yüz +z'ye bakar), orta çizgi x≈0
write_glb(out_path, v, model["f"], vt, ft, texture_png=png_bytes)
```

- **Alternatif (backend'in şu anki yöntemi, frontend destekliyor):** ilk 5023 vertex FLAME sırasında,
  dikiş kopyaları sonda ve `meta.seam_duplicates = [[glb_idx, flame_idx], ...]` gönderiliyor.
  Ya da doğrudan `meta.glb_to_flame` (GLB vertex başına FLAME indeksi). Frontend adayları sırayla dener,
  dikiş kopyalarının aynı konumda olmasıyla doğrular. `meta.anchors` gerekmez, frontend kendi anchor'larını kullanır.
- Vertex sırası yalnız `(f, ft)` topolojisine bağlı; frontend `frontend/public/flame/topology.json` içindeki
  `glb_to_flame`, anchor'lar, burun maskesi ve ayna eşlemesini kişiden bağımsız kullanır.
  Topoloji farklıysa frontend "Model topolojisi beklenenden farklı" hatası verir.
- Doku PNG'si FLAME UV düzeninde (`flame_uv.npz`, v yukarı); sıradan bir resim gibi kaydedilir
  (satır 0 = UV'nin üstü, v=1). `write_glb` glTF için v'yi kendisi çevirir.
- Gerçek ölçek: 1 birim = 1 m (iris ≈ 11.7 mm ile ölçeklendirin). Burun araçları mm'yi buna göre uygular.
- Hizalama: kafa dik, karşıya bakıyor. Standart görünümler (ön, ±45°, ±90°, alt) bu eksenlere göre sabit.

## Template yeniden üretme
`python3 tools/export_template.py` → `frontend/public/template/head.glb` + `frontend/public/flame/topology.json`
