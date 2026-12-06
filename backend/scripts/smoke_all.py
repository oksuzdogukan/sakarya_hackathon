"""Canlı test öncesi duman testi: dev setindeki her kişiyi pipeline'dan geçirir, özet tablo basar.

Kullanım (backend/ içinden):
  .venv/bin/python scripts/smoke_all.py                  # data/dev*/* hepsi; varyantlar: full + 3foto
  .venv/bin/python scripts/smoke_all.py --quick          # yalnız full (tüm fotoğraflar + video)
  .venv/bin/python scripts/smoke_all.py --force-safe     # ilk deneme yapay hata verir → güvenli mod sınanır
  .venv/bin/python scripts/smoke_all.py --quick --hair both --library   # saçlı/saçsız çiftleri uygulamada aç
  .venv/bin/python scripts/smoke_all.py ../data/dev/kisi2 ../data/dev_dusuk/kisi1

Klasörde poz adlı dosyalar: front.*, right45.*, left45.* (zorunlu), ops. right90.*, left90.*, bottom.*, video.*
(run_local.py ile aynı seçim). Çıktılar varsayılan olarak backend/debug/smoke/ altına yazılır (gitignore'da,
uygulamanın kayıtlı modeller listesine girmez); --library ile normal outputs/'a yazılır ve adlandırılır.
Herhangi bir vaka HATA verirse çıkış kodu 1.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, library, pipeline  # noqa: E402

POSES = ("front", "right45", "left45", "right90", "left90", "bottom")
REQUIRED = ("front", "right45", "left45")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif")
VID_EXT = (".mp4", ".mov", ".m4v", ".webm")
SLOW_S = 120.0   # 10 dk sınırının çok altında; bunu aşan vaka ayrıca işaretlenir


def load_case(d: Path):
    imgs = {}
    for p in sorted(d.iterdir()):
        if p.stem in POSES and p.suffix.lower() in IMG_EXT:
            imgs[p.stem] = p.read_bytes()
    vid = next(((p.read_bytes(), p.name) for p in sorted(d.iterdir())
                if p.stem == "video" and p.suffix.lower() in VID_EXT), None)
    return imgs, vid


def default_dirs() -> list[Path]:
    root = config.REPO_DIR / "data"
    return [d for g in sorted(root.glob("dev*")) if g.is_dir() for d in sorted(g.iterdir())
            if d.is_dir() and any(p.stem == "front" for p in d.iterdir())]


def variants(imgs: dict, vid, quick: bool):
    out = [("full", imgs, vid)]
    if not quick and (set(imgs) - set(REQUIRED) or vid):
        out.append(("3foto", {k: imgs[k] for k in REQUIRED}, None))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--quick", action="store_true", help="yalnız 'full' varyantı")
    ap.add_argument("--force-safe", action="store_true", help="ilk deneme yapay hata → güvenli mod sınanır")
    ap.add_argument("--hair", choices=("cfg", "0", "1", "both"), default="cfg", help="saç hacmi (cfg: config.HAIR)")
    ap.add_argument("--library", action="store_true", help="çıktıyı uygulamanın kayıtlı modellerine yaz ve adlandır")
    ap.add_argument("-v", "--verbose", action="store_true", help="pipeline INFO loglarını göster")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    dirs = [d.resolve() for d in args.dirs] or default_dirs()
    if not dirs:
        print("Klasör bulunamadı (data/dev*/<kişi>/ altında front.* olmalı).")
        return 1
    if not args.library:
        config.OUTPUTS_DIR = config.DEBUG_DIR / "smoke"
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    hair_modes = {"cfg": [config.HAIR], "0": [False], "1": [True], "both": [True, False]}[args.hair]

    if args.force_safe:
        orig = pipeline._reconstruct

        def _boom(images, out_id, video=None, safe=False, **kw):
            if not safe:
                raise RuntimeError("smoke_all --force-safe: yapay hata")
            return orig(images, out_id, video, safe=safe, **kw)

        pipeline._reconstruct = _boom

    print(f"cihaz: {config.DEVICE} · çıktı: {config.OUTPUTS_DIR} · HAIR: {args.hair} · "
          f"FOCAL_ESTIMATE: {int(config.FOCAL_ESTIMATE)} · VIDEO: {int(config.VIDEO)}"
          + (" · GÜVENLİ MOD TESTİ" if args.force_safe else ""))
    t0 = time.perf_counter()
    pipeline.warmup()
    print(f"ısınma: {time.perf_counter() - t0:.1f} sn\n")

    rows, notes, failed = [], [], 0
    for d in dirs:
        case = f"{d.parent.name}/{d.name}"
        imgs, vid = load_case(d)
        missing = [k for k in REQUIRED if k not in imgs]
        if missing:
            rows.append((case, "-", "ATLANDI", "", "", "", "", "", ""))
            notes.append((case, [f"eksik zorunlu fotoğraf: {', '.join(missing)}"]))
            continue
        for var, im, vd in variants(imgs, vid, args.quick):
            for hair in hair_modes:
                config.HAIR = hair
                label = var + ("" if args.hair == "cfg" else (" saçlı" if hair else " saçsız"))
                # kayıtlı modeller listesi yalnız hex id'leri gösterir (library._ID_RE)
                out_id = uuid.uuid4().hex[:12] if args.library else \
                    f"smoke_{d.parent.name}_{d.name}_{var}" + ("" if args.hair == "cfg" else ("_sacli" if hair else "_sacsiz"))
                print(f"→ {case} [{label}] ({len(im)} foto{' + video' if vd else ''}) …", flush=True)
                s = time.perf_counter()
                try:
                    m = pipeline.reconstruct(im, out_id=out_id, video=vd)["meta"]
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    failed += 1
                    rows.append((case, label, "HATA", f"{time.perf_counter() - s:.1f}", "", "", "", "", ""))
                    notes.append((f"{case} [{label}]", [f"{type(e).__name__}: {e}"]))
                    continue
                total = float(m["timings"].get("total", time.perf_counter() - s))
                status = "GÜVENLİ" if m.get("safe_mode") else "OK"
                problems = []
                if args.force_safe and (not m.get("safe_mode") or pipeline.SAFE_MODE_WARNING not in m["warnings"]):
                    problems.append("güvenli mod bekleniyordu")
                if not (config.OUTPUTS_DIR / out_id / "model.glb").exists():
                    problems.append("model.glb yazılmamış")
                if problems:
                    status = "HATA"
                    failed += 1
                    m["warnings"] = list(m["warnings"]) + problems
                if total > SLOW_S:
                    status += " (YAVAŞ)"
                fit_px = max(m.get("fit_error_px", {}).values(), default=float("nan"))
                sil = ", ".join(f"{k}:{'-' if e[1] is None else f'{e[1]:.2f}'}"
                                for k, e in (m.get("silhouette_error_pct") or {}).items())
                warns = list(m.get("warnings") or [])
                warns += [f"{k}: {w}" for k, ws in (m.get("photo_warnings") or {}).items() for w in ws]
                rows.append((case, label, status, f"{total:.1f}",
                             "-" if m.get("focal_mm") is None else f"{m['focal_mm']:.0f}",
                             f"{fit_px:.1f}", sil or "-", str(len(m.get("video_frames") or [])), str(len(warns))))
                if warns:
                    notes.append((f"{case} [{label}]", warns))
                if args.library and status.startswith(("OK", "GÜVENLİ")):
                    library.update_model(out_id, f"smoke {case} {label}", None)

    head = ("vaka", "varyant", "durum", "süre sn", "odak mm", "maks fit px", "siluet % (sonra)", "video kare", "uyarı")
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))  # noqa: E731
    print("\n" + line(head) + "\n" + "  ".join("-" * w for w in widths))
    for r in rows:
        print(line(r))
    if notes:
        print("\nUyarılar:")
        for case, ws in notes:
            for w in ws:
                print(f"  {case}: {w}")
    print(f"\n{len(rows)} vaka, {failed} hata · toplam {time.perf_counter() - t0:.0f} sn")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
