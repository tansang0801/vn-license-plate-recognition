"""Build the focused A augmentation, weight interpolation and refinement trial."""
from copy import deepcopy
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/colab_ocr_m2_cer_improvement.ipynb"
OUTPUT = ROOT / "notebooks/colab_ocr_m2_focused_improvement.ipynb"


def build():
    src = nbformat.read(SOURCE, as_version=4)
    nb = nbformat.v4.new_notebook()
    nb.metadata = deepcopy(src.metadata)
    nb.metadata["ocr_cer_improvement"]["status"] = "focused_trial_unexecuted"
    nb.cells = deepcopy(src.cells[:23])
    nb.cells[0].source = """
# Thử nghiệm tập trung giảm CER cho OCR biển số

Chạy theo thứ tự mục 1–13, kiểm ảnh preview trước khi bật RUN_TRAIN.
Mục 11 train duy nhất nhánh A trong 8 epoch từ checkpoint M2.
Mục 12 so sánh M2, A tốt nhất theo CER với refinement 1 và 2,
và một model trộn 50% trọng số M2 + 50% A. Đây là 6 cấu hình định trước.
Không dùng test trong chọn cấu hình.

Kết quả đã đo ở lượt trước: A epoch 8 có 332 edit, 523/646 biển đúng.
M2 refinement 2 có 340 edit, 526/646 biển đúng. Lượt mới có thể khác do
môi trường và ngẫu nhiên khi train. Kết quả kết hợp chưa được đo.

Ý tưởng trung bình trọng số tham khảo
[Model soups](https://arxiv.org/abs/2203.05482).
Áp dụng cho PARSeq ở đây là thí nghiệm trên mô hình cùng kiến trúc và cùng
điểm khởi tạo. Chỉ có một model sau khi trộn trọng số.

Mọi lượt train đều lưu checkpoint A tốt nhất theo CER.
Khi CER thấp hơn M2 gốc (345 edit /5254 ký tự), lưu thêm best.pt
kể cả khi số biển đúng toàn chuỗi giảm. Sau mục 12, best.pt được cập nhật
bằng cấu hình có CER thấp nhất trong các cấu hình vừa đánh giá.
Mục 12 xuất best_cer.pt cho CER thấp nhất và best_balanced.pt cho cấu hình
edit <=343 và exact >=526 nếu tìm được. Cả hai checkpoint ghi inference_config,
đặc biệt refine_iters. Khi nạp model phải áp dụng cấu hình đó.
Mục 13 lưu checkpoint, CSV, biểu đồ và báo cáo lên Drive.
""".strip()
    nb.cells[2].source = nb.cells[2].source.replace(
        "OCR-CER-IMPROVE-20261102-003", "OCR-FOCUSED-20261103-001")
    nb.cells[21].source = """
## 11. Train lại nhánh A và giữ checkpoint

Đặt RUN_TRAIN=True ở mục 1, chạy lại cell cấu hình rồi chạy cell này.
Nhánh A dùng lấy mẫu đều và augmentation nhẹ, label_smoothing=0.
Checkpoint tốt nhất theo CER luôn được lưu vào A_uniform_aug/best_cer_candidate.pt.
Nếu ít hơn 345 lỗi ký tự thì lưu thêm best.pt ngay trong lúc train.
Chạy mục 12 sau khi train để đánh giá refinement và trộn trọng số.
""".strip()
    train_source = nb.cells[22].source.split("\nif RUN_TRAIN:")[0]
    save_anchor = "            torch.save(state, best_cer_path)"
    if train_source.count(save_anchor) != 1:
        raise ValueError("Training save source drift")
    train_source = train_source.replace(save_anchor, save_anchor + r'''
            if met["total_edit_distance"] < BASE_METRICS["total_edit_distance"]:
                export_state = dict(state)
                export_state["selection_rule"] = "strict_cer_improvement_over_parent_m2"
                export_state["inference_config"] = {
                    "decode_ar": True, "refine_iters": 1,
                    "jpeg_cache_quality": 95, "img_size": [64, 192]}
                torch.save(export_state, Path(LOCAL_ARTIFACTS_DIR) / "best.pt")
                print("Đã lưu best.pt với", met["total_edit_distance"], "lỗi ký tự", flush=True)
''')
    nb.cells[22].source = train_source + r'''

if RUN_TRAIN:
    assert DEVICE.type == "cuda", "Chọn GPU trong Runtime trước khi train"
    assert not RUN_UNLOCK_FINAL_TEST
    ARM_RESULTS = [train_arm("A_uniform_aug", weighted=False, label_smoothing=0.0)]
    (Path(LOCAL_ARTIFACTS_DIR) / "arm_results.json").write_text(
        json.dumps(ARM_RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    print("Xem preview, bật RUN_TRAIN ở mục 1 rồi chạy cell này")
'''
    nb.cells.append(nbformat.v4.new_markdown_cell("## 12. So sánh 6 cấu hình và lưu checkpoint"))
    nb.cells.append(nbformat.v4.new_code_cell(r'''
def interpolate_states(parent, tuned, alpha):
    if parent.keys() != tuned.keys():
        raise ValueError("STATE_KEYS_DIFFER")
    mixed = {}
    for key, first in parent.items():
        second = tuned[key]
        if first.shape != second.shape or first.dtype != second.dtype:
            raise ValueError(f"STATE_TENSOR_DIFFER: {key}")
        if first.is_floating_point():
            mixed[key] = torch.lerp(first, second, alpha)
        else:
            if not torch.equal(first, second):
                raise ValueError(f"NONFLOAT_STATE_DIFFER: {key}")
            mixed[key] = first.clone()
    return mixed

if "ARM_RESULTS" in globals():
    a_path = Path(ARM_RESULTS[0]["best_cer_candidate"])
    assert a_path.is_file()
    parent = torch.load(DRIVE_M2_CHECKPOINT, map_location="cpu", weights_only=True)
    tuned = torch.load(a_path, map_location="cpu", weights_only=True)
    variants = [(0.0, parent["state_dict"]), (0.5, interpolate_states(parent["state_dict"], tuned["state_dict"], 0.5)),
                (1.0, tuned["state_dict"])]
    results, best_cer, best_balanced = [], None, None
    out = Path(LOCAL_ARTIFACTS_DIR)
    eval_model = load_parseq_tiny_model(DRIVE_M2_CHECKPOINT)
    for alpha, weights in variants:
        eval_model.load_state_dict(weights, strict=True)
        for refine in (1, 2):
            eval_model.model.refine_iters = refine
            eval_model.model.decode_ar = True
            if alpha == 0 and refine == 1:
                predictions, metrics = BASE_PREDS, BASE_METRICS
            else:
                predictions = evaluate_validation_records(eval_model, VAL_RECORDS, use_repacked_path=True)
                metrics = rt.compute_ocr_metrics(predictions)
            name = f"alpha{alpha:.1f}_refine{refine}"
            prediction_path = out / f"{name}_predictions.csv"
            save_predictions(predictions, prediction_path)
            eligible = meets_cer_gate(metrics)
            row = {"name": name, "alpha_A": alpha, "refine_iters": refine,
                   "metrics": metrics, "eligible": eligible}
            results.append(row)
            key = (metrics["total_edit_distance"], -metrics["exact_matches"], refine)
            state = {"schema": "parseq-repack-checkpoint/1", "state_dict": weights,
                     "epoch": tuned["epoch"] if alpha else parent["epoch"],
                     "val_metrics": metrics, "repack_config": rt.asdict(cfg),
                     "parent_m2_sha256": M2_SHA256, "run_id": RUN_ID,
                     "inference_config": {"decode_ar": True, "refine_iters": refine,
                                          "jpeg_cache_quality": 95, "img_size": [64, 192]},
                     "weight_interpolation_alpha_A": alpha, "meets_selection_gate": eligible}
            if best_cer is None or key < best_cer[0]:
                torch.save(state, out / "best_cer.pt")
                best_cer = (key, row)
            if eligible and (best_balanced is None or key < best_balanced[0]):
                torch.save(state, out / "best_balanced.pt")
                best_balanced = (key, row)
            print(name, metrics["exact_matches"], "/646",
                  metrics["total_edit_distance"], "edits", "CER", metrics["cer"], flush=True)

    # Reload chosen checkpoints and apply their stored decoder settings before export.
    improved_cer = best_cer[1]["metrics"]["total_edit_distance"] < BASE_METRICS["total_edit_distance"]
    if improved_cer:
        chosen = torch.load(out / "best_cer.pt", map_location="cpu", weights_only=True)
        chosen["selection_rule"] = "strict_cer_improvement_over_parent_m2"
        torch.save(chosen, out / "best.pt")
        print("Đã lưu best.pt", out / "best.pt", flush=True)
    for filename in ("best_cer.pt", "best_balanced.pt", "best.pt"):
        path = out / filename
        if path.exists():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            eval_model.load_state_dict(checkpoint["state_dict"], strict=True)
            eval_model.model.refine_iters = checkpoint["inference_config"]["refine_iters"]
            checked = rt.compute_ocr_metrics(evaluate_validation_records(eval_model, VAL_RECORDS, use_repacked_path=True))
            assert checked["total_edit_distance"] == checkpoint["val_metrics"]["total_edit_distance"]
            assert checked["exact_matches"] == checkpoint["val_metrics"]["exact_matches"]
    report = {"run_id": RUN_ID, "candidates": results, "best_cer": best_cer[1],
              "best_pt": best_cer[1] if improved_cer else None,
              "best_pt_rule": "CER lower than M2 parent, exact accuracy reported independently",
              "best_balanced": best_balanced[1] if best_balanced else None,
              "parent_m2_sha256": M2_SHA256,
              "dataset_manifest_sha256": LOADED_DATA["manifest_sha256"],
              "test_split_used": False, "selection_on_validation": True,
              "checkpoint_sha256": {p.name: rt.compute_file_sha256(p) for p in
                                   (out / "best_cer.pt", out / "best_balanced.pt", out / "best.pt") if p.is_file()}}
    (out / "focused_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = [r["name"] for r in results]
    axes[0].bar(names, [r["metrics"]["cer"] * 100 for r in results])
    axes[1].bar(names, [r["metrics"]["exact_matches"] for r in results])
    axes[0].set_ylabel("CER (%)")
    axes[1].set_ylabel("Exact /646")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out / "focused_comparison.png", dpi=160)
    plt.show()
    print(json.dumps(report, ensure_ascii=False, indent=2))
else:
    print("Chạy train A ở mục 11 trước")
'''.strip()))
    nb.cells.append(nbformat.v4.new_markdown_cell("## 13. Xuất checkpoint và báo cáo lên Drive"))
    nb.cells.append(deepcopy(src.cells[-1]))
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    nbformat.validate(nb)
    nbformat.write(nb, OUTPUT)
    print(OUTPUT, len(nb.cells), "cells")


if __name__ == "__main__":
    build()
