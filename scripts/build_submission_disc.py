"""Assemble the disc layout required by the faculty from the submission package.

    python scripts/build_submission_disc.py [package_dir] [disc_dir]

Copies only, never deletes. After removing files from the package, delete the
disc folder by hand before rebuilding. THESIS/DOC and THESIS/PDF are filled by hand.
"""
import pathlib
import shutil
import subprocess
import sys

PACKAGE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "D:/TLCN-Sang")
DISC = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "D:/TLCN-Sang-CD")
SOFTWARE = DISC / "NhanDangBienSoXe"
SAMPLES = 10


def copy_tree(source, target, *excluded_dirs):
    cmd = ["robocopy", str(source), str(target), "/E", "/MT:16", "/R:1", "/W:1",
           "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/XD", "__pycache__", ".pytest_cache", *excluded_dirs]
    code = subprocess.run(cmd).returncode
    if code >= 8:  # robocopy: 0-7 are success codes
        raise SystemExit(f"robocopy failed ({code}): {source}")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# SETUP: what is needed to install and try the program.
for name in ("01_app_demo", "02_models"):
    copy_tree(PACKAGE / name, SOFTWARE / "SETUP" / name, ".venv-ui", ".venv-detection", ".venv-ocr", "outputs", "logs")

validation = PACKAGE / "05_datasets/detection_splits_and_eval/eval_images/validation/images"
images = sorted(validation.glob("*.jpg"))[:SAMPLES]
if len(images) != SAMPLES:
    raise SystemExit(f"expected {SAMPLES} validation images in {validation}")
sample_dir = SOFTWARE / "SETUP/du_lieu_thu"
sample_dir.mkdir(parents=True, exist_ok=True)
for image in images:
    shutil.copy2(image, sample_dir / image.name)

write(SOFTWARE / "SETUP/HUONG_DAN_CAI_DAT.md", """# Cài đặt và chạy thử (Windows 10/11, cần Internet ở lần cài đầu)

1. Cài **Python 3.11** (xem `../../SOFT/README.md`).
2. Chép cả thư mục `SETUP` ra ổ cứng; giữ `01_app_demo` và `02_models` nằm cạnh nhau.
3. Trong `01_app_demo`, chạy `setup_cpu.cmd` (một lần), rồi `start_app.cmd`.
4. Mở <http://127.0.0.1:8501>, tải ảnh trong `du_lieu_thu` để thử. Dừng bằng `stop_app.cmd`.

`du_lieu_thu` chỉ là 10 ảnh thử lấy từ tập validation. Dữ liệu ứng với các kết quả báo cáo nằm ở `../SOURCE/05_datasets/` (xem `DATA_MANIFEST.md`).

## Sơ đồ triển khai

```text
Trình duyệt  <-->  Máy Windows (127.0.0.1:8501)
                     └─ Streamlit (.venv-ui)
                          ├─ tiến trình phát hiện biển số (.venv-detection)  <- 02_models/detection/best.pt
                          └─ tiến trình đọc ký tự      (.venv-ocr)        <- 02_models/ocr/best.pt
```

Toàn bộ chạy cục bộ bằng CPU, không cần máy chủ hay GPU.
""")

# SOURCE: the package as it is, so that relative paths keep working.
copy_tree(PACKAGE, SOFTWARE / "SOURCE", ".venv-ui", ".venv-detection", ".venv-ocr")

copy_tree(PACKAGE / "07_tai_lieu_tham_khao", DISC / "REF")
copy_tree(PACKAGE / "08_phan_mem", DISC / "SOFT")
for kind, what in (("DOC", "bản Word (.docx)"), ("PDF", "bản PDF")):
    folder = DISC / "THESIS" / kind
    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.iterdir()):
        write(folder / "CHUA_CO.txt", f"Chép {what} của cuốn báo cáo vào đây, rồi xóa tệp này.\n")

guide = (PACKAGE / "HUONG_DAN_SU_DUNG.md").read_text(encoding="utf-8").split("## Chạy ứng dụng")[0].rstrip()
write(DISC / "HUONG_DAN_SU_DUNG.md", guide + """

## Cấu trúc đĩa

| Thư mục | Nội dung |
|---|---|
| `NhanDangBienSoXe/SETUP/` | Ứng dụng, trọng số mô hình, ảnh thử. Cách cài: `HUONG_DAN_CAI_DAT.md`. |
| `NhanDangBienSoXe/SOURCE/` | Mã nguồn, notebook, dữ liệu, kết quả thực nghiệm. Bắt đầu từ `README.md`. |
| `THESIS/DOC`, `THESIS/PDF` | Cuốn báo cáo. |
| `REF/` | Danh mục tài liệu tham khảo. |
| `SOFT/` | Phần mềm cần cài và nơi tải. |
""")

files = [f for f in DISC.rglob("*") if f.is_file()]
size_gb = sum(f.stat().st_size for f in files) / 1024 ** 3
longest = max(len(str(f.relative_to(DISC))) for f in files)
print(f"disc: {len(files)} files, {size_gb:.3f} GiB, longest path {longest} characters")
pending = [p for p in ("THESIS/DOC/CHUA_CO.txt", "THESIS/PDF/CHUA_CO.txt") if (DISC / p).exists()]
if "[điền" in guide:
    pending.append("email/phone in HUONG_DAN_SU_DUNG.md of the package")
print("still to fill:", ", ".join(pending) or "nothing")
