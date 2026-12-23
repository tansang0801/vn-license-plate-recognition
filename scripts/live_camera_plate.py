"""Đọc biển số trực tiếp từ camera (webcam / RTSP / HTTP) hoặc file video, dùng worker detection + OCR của app.

Không sửa D:\\app. Mỗi frame: detector -> nối khung vào track -> OCR (bỏ qua track đã đọc ổn định) -> bỏ phiếu.
Biển chỉ được "chốt" khi đọc hợp lệ >= min_hits frame. Kết quả ghi CSV khi xe ra khỏi khung hình.

Camera (mở cửa sổ):
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\live_camera_plate.py --source 0 --show
  D:\\app\\.venv-detection\\Scripts\\python.exe -X utf8 scripts\\live_camera_plate.py --source rtsp://user:pass@ip:554/stream --show
File video, mô phỏng thời gian thực (bỏ frame khi xử lý không kịp), không mở cửa sổ:
  ... live_camera_plate.py --source video.mp4 --start 40 --seconds 20 --realtime --save-video
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plate_track_vote import PlateTracker, plate_format_ok  # noqa: E402

APP = Path(r"D:\app")
sys.path.insert(0, str(APP))
from pipeline.client import WorkerClient  # noqa: E402
from core.image_ops import crop_image  # noqa: E402


class LatestFrameGrabber:
    """Camera: luồng riêng luôn đọc frame mới nhất, để xử lý chậm không bị trễ dồn."""

    def __init__(self, cap):
        self.cap, self.frame, self.ok, self.stopped = cap, None, True, False
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stopped:
            ok, f = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, f if ok else self.frame
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True


def parse_source(s):
    return int(s) if s.isdigit() else s


def probe(src, out: Path) -> int:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"KHÔNG mở được nguồn {src!r} (sau {time.perf_counter() - t0:.1f} s). Kiểm: cùng Wi-Fi, ứng dụng đang phát, đúng URL.")
        return 2
    n, frame, t1 = 0, None, time.perf_counter()
    while time.perf_counter() - t1 < 3.0:
        ok, f = cap.read()
        if ok:
            n += 1; frame = f
    cap.release()
    if frame is None:
        print(f"Mở được {src!r} nhưng không đọc được frame nào."); return 3
    out.mkdir(parents=True, exist_ok=True)
    snap = out / f"probe-{datetime.now():%Y%m%d-%H%M%S}.jpg"
    cv2.imwrite(str(snap), frame)
    print(f"OK: {frame.shape[1]}x{frame.shape[0]}, ~{n / 3.0:.1f} fps nhận được, mở mất {t1 - t0:.1f} s. Ảnh: {snap}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="0 = webcam, rtsp://..., http://..., hoặc đường dẫn video")
    ap.add_argument("--start", type=float, default=0, help="(file) giây bắt đầu")
    ap.add_argument("--seconds", type=float, default=0, help="(file) số giây, 0 = hết video")
    ap.add_argument("--realtime", action="store_true", help="(file) bỏ frame theo thời gian xử lý thật")
    ap.add_argument("--fps", type=float, default=5, help="(file, không realtime) số frame xử lý mỗi giây video")
    ap.add_argument("--profile", default=None, help="mặc định lấy từ app_config.json")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--min-agree", type=float, default=0.5)
    ap.add_argument("--min-width", type=float, default=30, help="crop hẹp hơn (px) không được tính phiếu")
    ap.add_argument("--max-age", type=float, default=1.5, help="giây mất dấu trước khi đóng track")
    ap.add_argument("--show", action="store_true", help="mở cửa sổ OpenCV (q để thoát)")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--probe", action="store_true", help="chỉ kiểm kết nối nguồn: đọc ~3 s, in độ phân giải/fps, lưu 1 ảnh")
    a = ap.parse_args(argv)

    if a.probe:
        return probe(parse_source(a.source), Path(a.out or r"D:\ChatGPT\TLCN-KLTN\artifacts\live-plate-probe"))

    cfg =json.loads((APP / "app_config.json").read_text(encoding="utf-8"))
    profile = a.profile or cfg["detection"].get("inference_profile", "standard640")
    conf = a.conf if a.conf is not None else cfg.get("confidence", 0.25)
    src = parse_source(a.source)
    is_file = isinstance(src, str) and Path(src).exists()
    tag = (Path(src).stem + f"-s{int(a.start)}") if is_file else "camera"
    out = Path(a.out or rf"D:\ChatGPT\TLCN-KLTN\artifacts\live-plate-{datetime.now():%Y%m%d}-v001")
    stem = f"{tag}-{profile}{'-rt' if a.realtime else ''}"
    (out / f"{stem}-crops").mkdir(parents=True, exist_ok=True)

    det = WorkerClient(APP / "workers" / "detection_worker.py", "detection", str(APP / cfg["detection"]["python"]),
                       ["--checkpoint", str(APP / cfg["detection"]["checkpoint"]), "--device", "cpu"])
    ocr = WorkerClient(APP / "workers" / "ocr_worker.py", "ocr", str(APP / cfg["ocr"]["python"]),
                       ["--checkpoint", str(APP / cfg["ocr"]["checkpoint"]), "--device", "cpu"])
    det.start(300); ocr.start(300)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Không mở được nguồn: {a.source}"); det.shutdown(); ocr.shutdown(); return 2
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    grab = None
    if is_file:
        first = int(a.start * vfps)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last = min(total, int((a.start + a.seconds) * vfps)) if a.seconds else total
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        pos = first
    else:
        grab = LatestFrameGrabber(cap)

    tracker = PlateTracker(max_age_s=a.max_age, min_hits=a.min_hits, min_agree=a.min_agree, min_w=a.min_width)
    tmp = Path(tempfile.mkdtemp(prefix="liveplate-"))
    events, writer = [], None
    stats = {"frames": 0, "det_ms": [], "ocr_ms": [], "loop_ms": [], "ocr_calls_skipped": 0, "ocr_crops": 0}
    wall0 = time.perf_counter()

    def finish(tracks, t_now):
        for tr in tracks:
            r = tracker.confirmed(tr)
            if r is None:
                continue
            text, agree, n = r
            crop_file = ""
            if tr.best_crop is not None:
                crop_file = f"{stem}-crops/track{tr.tid:04d}_{text}.png"
                cv2.imwrite(str(out / crop_file), cv2.cvtColor(tr.best_crop, cv2.COLOR_RGB2BGR))
            events.append({"track": tr.tid, "plate": text, "agree": round(agree, 3), "good_reads": n,
                           "all_reads": len(tr.reads), "first_t": round(tr.first_t, 2), "last_t": round(tr.last_t, 2),
                           "format_ok": plate_format_ok(text),
                           "distinct_reads": len({x[0] for x in tr.reads}), "crop": crop_file})
            print(f"[{tr.last_t:7.2f}s] BIỂN {text}  (đồng thuận {agree:.2f}, {n} lần đọc)")

    try:
        while True:
            loop0 = time.perf_counter()
            if is_file:
                if a.realtime:  # nhảy tới frame ứng với thời gian thật đã trôi
                    target = first + int((time.perf_counter() - wall0) * vfps)
                    if target >= last:
                        break
                    if target > pos:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target); pos = target
                ok, bgr = cap.read(); pos += 1
                if not ok or pos > last:
                    break
                t = (pos - 1) / vfps
                if not a.realtime:
                    step = max(1, round(vfps / a.fps))
                    for _ in range(step - 1):
                        cap.grab(); pos += 1
            else:
                ok, bgr = grab.read()
                if bgr is None:
                    time.sleep(0.05); continue
                t = time.perf_counter() - wall0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            fp = tmp / "frame.npy"; np.save(fp, rgb, allow_pickle=False)
            r = det.send_request({"rgb_path": str(fp), "conf": conf, "iou": cfg.get("nms_iou", 0.7),
                                  "max_det": 50, "inference_profile": profile}, 300)
            stats["det_ms"].append(r["latency_ms"])
            dets = r["detections"]
            boxes = [d["box_clipped_xyxy"] for d in dets]
            tids = tracker.assign(boxes, t)
            todo, paths, crops = [], [], []
            for i, (d, tid) in enumerate(zip(dets, tids)):
                if not tracker.needs_ocr(tid):
                    stats["ocr_calls_skipped"] += 1; continue
                c = crop_image(rgb, d["crop_xyxy"])
                p = tmp / f"c{i}.npy"; np.save(p, c, allow_pickle=False)
                todo.append(i); paths.append(str(p)); crops.append(c)
            if paths:
                o = ocr.send_request({"rgb_paths": paths}, 300)
                stats["ocr_ms"].append(o["latency_ms"]); stats["ocr_crops"] += len(paths)
                for i, c, rd in zip(todo, crops, o["items"]):
                    b = boxes[i]
                    tracker.add_read(tids[i], rd["transcript"], rd["score"], b[2] - b[0], c)
            finish(tracker.pop_finished(t), t)
            # vẽ
            for d, tid in zip(dets, tids):
                x1, y1, x2, y2 = [int(v) for v in d["box_clipped_xyxy"]]
                tr = tracker.tracks.get(tid)
                res = tracker.confirmed(tr) if tr else None
                color = (0, 220, 0) if res else (0, 200, 255)
                label = f"#{tid} {res[0]}" if res else f"#{tid} ..."
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                cv2.putText(bgr, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            loop_ms = (time.perf_counter() - loop0) * 1000
            stats["loop_ms"].append(loop_ms); stats["frames"] += 1
            cv2.putText(bgr, f"t={t:.1f}s  {1000 / max(loop_ms, 1):.1f} fps xu ly  bien da chot: {len(events)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if a.save_video:
                if writer is None:
                    fps_out = (1000 / np.mean(stats["loop_ms"])) if a.realtime or not is_file else a.fps
                    writer = cv2.VideoWriter(str(out / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             max(1.0, float(fps_out)), (bgr.shape[1], bgr.shape[0]))
                writer.write(bgr)
            if a.show:
                cv2.imshow("Bien so - truc tiep (q de thoat)", bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        finish(tracker.pop_finished(0, force=True), 0)
        if grab:
            grab.stop()
        cap.release()
        if writer:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()
        det.shutdown(); ocr.shutdown()

    with open(out / f"{stem}-plates.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = ["track", "plate", "agree", "good_reads", "all_reads", "distinct_reads", "first_t", "last_t", "format_ok", "crop"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(events)
    m = lambda x: round(float(np.mean(x)), 1) if x else None  # noqa: E731
    summary = {"source": str(a.source), "start": a.start, "seconds": a.seconds, "realtime": a.realtime,
               "profile": profile, "conf": conf, "min_hits": a.min_hits, "min_agree": a.min_agree,
               "min_width": a.min_width, "max_age_s": a.max_age, "frames_processed": stats["frames"],
               "det_ms_mean": m(stats["det_ms"]), "ocr_ms_mean_per_call": m(stats["ocr_ms"]),
               "loop_ms_mean": m(stats["loop_ms"]), "processing_fps": round(1000 / m(stats["loop_ms"]), 2) if stats["loop_ms"] else None,
               "ocr_crops": stats["ocr_crops"], "ocr_skipped_stable_tracks": stats["ocr_calls_skipped"],
               "tracks_created": tracker._next - 1, "plates_confirmed": len(events),
               "plates": [e["plate"] for e in events],
               "note": "Không có nhãn; chuỗi là đầu ra model, chưa kiểm thủ công."}
    (out / f"{stem}-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
