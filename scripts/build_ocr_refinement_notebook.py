"""Package the measured M2 refinement experiment for confirmation on Colab."""
from copy import deepcopy
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/colab_ocr_m2_cer_improvement.ipynb"
OUTPUT = ROOT / "notebooks/colab_ocr_m2_refinement_eval.ipynb"


def build():
    original = nbformat.read(SOURCE, as_version=4)
    nb = nbformat.v4.new_notebook()
    nb.metadata = deepcopy(original.metadata)
    nb.metadata["ocr_cer_improvement"]["status"] = "refinement_confirmation_unexecuted"
    nb.cells = deepcopy(original.cells[:17])
    nb.cells[0].source = """
# Xác nhận M2 với hai lượt refinement trên Colab

Chạy tuần tự mục 1–10. Dùng lại ZIP và checkpoint M2 đã khóa SHA256.
Notebook đánh giá 646 ảnh validation và giữ test khóa.

Kết quả local cùng trọng số M2: refinement 1 đạt 526 biển đúng, 345 edit
(CER 6,5664%). Refinement 2 đạt 526 biển đúng, 340 edit (CER 6,4713%).
Mục 9 chạy lại cấu hình này trên GPU Colab và kiểm gate
edit <=343 và exact >=526. Mục 10 xuất CSV và inference_config.json lên Drive.

Lần đầu cần cài gói thì bật RUN_SETUP, chạy mục 1–2, restart runtime,
đặt RUN_SETUP=False rồi chạy tuần tự. Kiểm đường dẫn Drive ở mục 1.
Tham số refinement nằm ở model.model khi dùng wrapper Lightning trong Colab.
Inference config ghi lại checkpoint gốc cùng cách giải mã để triển khai.

Nguồn thuật toán [PARSeq tại commit đã ghim](https://github.com/baudm/parseq/blob/1902db043c029a7e03a3818c616c06600af574be/strhub/models/parseq/model.py).
Kết quả dùng validation để chọn cấu hình. Đánh giá test độc lập cần thực hiện sau khi chốt.
""".strip()
    config = nb.cells[2].source
    config = config.replace("OCR-CER-IMPROVE-20261102-003", "OCR-M2-REFINE-20261103-001")
    lines = config.splitlines()
    unused = ("EPOCHS =", "LEARNING_RATE =", "WEIGHT_DECAY =", "BATCH_SIZE =", "SEED =",
              "RUN_AUDIT =", "RUN_TRAIN =")
    lines = [line for line in lines if not line.startswith(unused)]
    config = "\n".join(lines)
    config = config.replace(
        'print("RUN_ID", RUN_ID, "TRAIN", RUN_TRAIN, "TEST_LOCKED", not RUN_UNLOCK_FINAL_TEST)',
        'print("RUN_ID", RUN_ID, "TEST_LOCKED", not RUN_UNLOCK_FINAL_TEST)')
    nb.cells[2].source = config
    nb.cells.append(nbformat.v4.new_markdown_cell("## 9. So sánh refinement 1 và 2 trên cùng ảnh"))
    nb.cells.append(nbformat.v4.new_code_cell(r'''
baseline_model.model.refine_iters = 2
baseline_model.model.decode_ar = True
refined = evaluate_validation_records(baseline_model, VAL_RECORDS, use_repacked_path=True)
refined_metrics = rt.compute_ocr_metrics(refined)
base_by_id = {r["image_id"]: r for r in BASE_PREDS}
paired = []
for row in refined:
    before = base_by_id[row["image_id"]]
    assert row["text"] == before["text"]
    paired.append({
        "image_id": row["image_id"], "gt_text": row["text"],
        "pred_refine1": before["pred_text"], "pred_refine2": row["pred_text"],
        "exact_refine1": int(before["pred_text"] == row["text"]),
        "exact_refine2": int(row["pred_text"] == row["text"]),
        "edit_refine1": rt.levenshtein_distance(row["text"], before["pred_text"]),
        "edit_refine2": rt.levenshtein_distance(row["text"], row["pred_text"]),
        "confidence_refine2": row["confidence"], "repack_reason": row["repack_reason"],
    })
eligible = (refined_metrics["total_edit_distance"] <= M0_EDIT_DISTANCE and
            refined_metrics["exact_matches"] >= BASE_METRICS["exact_matches"])
report = {"checkpoint_sha256": M2_SHA256,
          "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"],
          "baseline": BASE_METRICS, "refinement2": refined_metrics,
          "eligible": eligible, "test_split_used": False}
out = Path(LOCAL_ARTIFACTS_DIR)
(out / "refinement_comparison.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
with (out / "paired_refinement_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
    writer.writeheader()
    writer.writerows(paired)
inference = {
    "checkpoint_sha256": M2_SHA256, "checkpoint_source": DRIVE_M2_CHECKPOINT,
    "decode_ar": True, "refine_iters": 2,
    "repack_config": rt.asdict(cfg), "jpeg_cache_quality": 95,
    "img_size": [64, 192], "selected_on_validation": eligible,
    "validation_metrics": refined_metrics, "test_split_used": False,
}
(out / "inference_config.json").write_text(
    json.dumps(inference, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
'''.strip()))
    nb.cells.append(nbformat.v4.new_markdown_cell("## 10. Lưu kết quả và cấu hình inference lên Drive"))
    nb.cells.append(deepcopy(original.cells[-1]))
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    nbformat.validate(nb)
    nbformat.write(nb, OUTPUT)
    print(OUTPUT, len(nb.cells), "cells")


if __name__ == "__main__":
    build()
