"""Chay MOT LAN model detection tren tap test da khoa (VNLP split-v1 holdout, 3,722 anh).

Quy trinh (de ghi vao bao cao):
  1. Kiem seal: hash tung file holdout phai khop holdout/seal.json (neu lech -> dung).
  2. Chay ultralytics val tren holdout/images/test (conf 0.001, iou 0.7, imgsz --imgsz).
  3. Ghi bang chung truy cap vao holdout_access.jsonl (neu khong ghi duoc thi ghi vao artifacts/).
  4. Luu JSON ket qua vao artifacts/test-holdout-results/.
Khong sua du lieu holdout. Co --i-understand-test-is-final de tranh chay nham.

  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\evaluate_detection_test_holdout.py ^
      --model D:\\app\\models\\detection\\best.pt --tag m1 --i-understand-test-is-final
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

SPLIT = Path(r"D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1")
HOLD = SPLIT / "holdout"
OUT = Path(r"D:\ChatGPT\TLCN-KLTN\artifacts\test-holdout-results")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_seal() -> int:
    seal = json.loads((HOLD / "seal.json").read_text(encoding="utf-8"))
    files = seal["files"]
    bad = [k for k, v in files.items() if not (HOLD / k).is_file() or sha256(HOLD / k) != v]
    if bad:
        print(f"SEAL BI LECH: {len(bad)} file, vi du {bad[:3]}")
        raise SystemExit(2)
    return len(files)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--i-understand-test-is-final", action="store_true")
    a = ap.parse_args(argv)
    if not a.i_understand_test_is_final:
        print("Thieu --i-understand-test-is-final. Test chi chay de bao cao cuoi, khong de chon model.")
        return 1
    model_path = Path(a.model)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    OUT.mkdir(parents=True, exist_ok=True)

    n = verify_seal()
    print(f"seal OK ({n} file)")

    yaml_path = OUT / f"_test-{a.tag}-{stamp}.yaml"
    yaml_path.write_text(f"path: {HOLD.as_posix()}\ntrain: images/test\nval: images/test\ntest: images/test\n"
                         f"nc: 1\nnames: [plate]\n", encoding="utf-8")

    from ultralytics import YOLO

    m = YOLO(str(model_path))
    r = m.val(data=str(yaml_path), split="val", imgsz=a.imgsz, batch=a.batch, conf=0.001, iou=0.7,
              device=a.device, plots=False, project=str(OUT / "_ultralytics"), name=f"{a.tag}-{stamp}",
              exist_ok=False, verbose=False)
    res = {"precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50),
           "mAP50_95": float(r.box.map)}
    meta = {"tag": a.tag, "model": str(model_path), "model_sha256": sha256(model_path), "imgsz": a.imgsz,
            "conf": 0.001, "nms_iou": 0.7, "test_images": 3722, "seal_files_verified": n,
            "created_at": stamp, "note": "Chay 1 lan tren test da khoa; khong dung de chon model."}
    outp = OUT / f"test-{a.tag}-imgsz{a.imgsz}-{stamp}.json"
    outp.write_text(json.dumps({"meta": meta, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")

    rec = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "action": "model_evaluation",
           "purpose": "final_report_test", "model_evaluation": True, "tag": a.tag,
           "model_sha256": meta["model_sha256"], "result_file": str(outp)}
    for log in (SPLIT / "holdout_access.jsonl", OUT / "holdout_access_extra.jsonl"):
        try:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            break
        except OSError:
            continue
    print(json.dumps(res, indent=1))
    print("saved", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
