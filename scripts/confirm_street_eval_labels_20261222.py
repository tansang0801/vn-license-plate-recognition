"""Đặt human_confirmed=true cho nhãn 162 ảnh đường phố phát triển (người dùng xác nhận 22/12/2026).

Chỉ sửa bản ghi annotation_status == "complete" còn khung human_confirmed=false.
Giữ nguyên bbox, annotation_origin, reviewer, class_checks; thêm 1 sự kiện history.
Mặc định chạy thử; thêm --apply để ghi (có sao lưu trước).
"""
import collections, datetime, hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path("D:/TLCN/street-eval-20261106-v001")
REC = ROOT / "records"
BAK = ROOT / "backup-truoc-xac-nhan-20261222"
APPLY = "--apply" in sys.argv
AT = datetime.datetime.now(datetime.timezone.utc).isoformat()


def core(d):
    """Mọi thứ trừ cờ, revision và history: phải giữ nguyên."""
    d = json.loads(json.dumps(d))
    for k in ("revision", "history"):
        d.pop(k)
    for o in d["objects"]:
        o.pop("human_confirmed")
    return d


def dump(d, raw):
    indent = len(raw.split(b"\n")[1]) - len(raw.split(b"\n")[1].lstrip()) if b"\n" in raw.strip() else None
    s = json.dumps(d, ensure_ascii=False, indent=indent) + ("\n" if raw.endswith(b"\n") else "")
    return s.replace("\n", "\r\n").encode() if b"\r\n" in raw else s.encode()


files = sorted(REC.glob("*.json"))
before = {f: f.read_bytes() for f in files}
data = {f: json.loads(b) for f, b in before.items()}
status = collections.Counter(d["annotation_status"] for d in data.values())
assert len(files) == 179 and status["complete"] == 162, status
todo = [f for f in files if data[f]["annotation_status"] == "complete"
        and any(o["human_confirmed"] is not True for o in data[f]["objects"])]
nbox = sum(o["human_confirmed"] is not True for f in todo for o in data[f]["objects"])
other = {f.name: data[f]["annotation_status"] for f in files if f not in todo
         and any(o["human_confirmed"] is not True for o in data[f]["objects"])}
empty_ai = sum(d["annotation_status"] == "complete" and not d["objects"]
               and d["class_checks"].get("0", {}).get("kind") == "ai" for d in data.values())
print("can sua", len(todo), "file /", nbox, "khung; giu nguyen (khong complete):", collections.Counter(other.values()),
      "; complete khong khung, class_checks ai:", empty_ai)
if not APPLY:
    sys.exit()

assert not BAK.exists(), "da co ban sao luu, dung lai"
shutil.copytree(REC, BAK / "records")
shutil.copy2(ROOT / "history.jsonl", BAK / "history.jsonl")
for f in files:
    assert (BAK / "records" / f.name).read_bytes() == before[f]

for f in todo:
    old = data[f]
    new = json.loads(before[f])
    n = 0
    for o in new["objects"]:
        if o["human_confirmed"] is not True:
            o["human_confirmed"] = True
            n += 1
    new["revision"] = old["revision"] + 1
    new["history"].append({"revision": new["revision"], "at": AT, "event": "human_confirmation",
                           "reviewer": "sang", "reviewer_kind": "human", "status": "complete",
                           "n_objects_confirmed": n,
                           "note": "Người dùng xác nhận 22/12/2026 đã tự xem hết 162 ảnh; đặt cờ theo lô bằng script, không sửa khung."})
    with (ROOT / "history.jsonl").open("a", encoding="utf-8") as h:
        h.write(json.dumps({"at": AT, "previous": old}, ensure_ascii=False) + "\n")
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(dump(new, before[f]))
    os.replace(tmp, f)

changed = 0
left = 0
for f in files:
    b = f.read_bytes()
    d = json.loads(b)
    assert core(d) == core(data[f]), f
    if f not in todo:
        assert b == before[f], f
    changed += b != before[f]
    if d["annotation_status"] == "complete":
        left += sum(o["human_confirmed"] is not True for o in d["objects"])
print("DA GHI", changed, "file; complete con false:", left, "; tong bien complete:",
      sum(len(json.loads(f.read_bytes())["objects"]) for f in files if data[f]["annotation_status"] == "complete"))
