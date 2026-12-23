"""CPU contract tests using only tiny generated images and archives."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import stat
import zipfile

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"


@pytest.fixture
def api():
    module = Path(__file__).resolve().parents[1] / "notebooks/ocr_char/data.py"
    assert module.is_file(), "Dataset contract implementation must exist"
    return importlib.import_module("ocr_char.data")


def package(root, *, review=False, test=False):
    root.mkdir(parents=True)
    records = []
    for i, split in enumerate(["train", "validation"] + (["test"] if test else [])):
        image = root / f"{split}.png"
        Image.new("RGB", (30, 12), (i * 40, 10, 20)).save(image)
        records.append({
            "image_id": f"img-{i}", "image": image.name,
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "width": 30, "height": 12, "group_id": f"group-{i}",
            "split": split, "source_kind": "cropped", "text": "DĐ",
            "layout": "one_row", "annotation_status": "accepted",
            "characters": [
                {"char_id": "a", "class_id": 13, "character": "D", "bbox_xyxy_native": [1, 1, 9, 11], "row_index": 0, "reading_index": 0},
                {"char_id": "b", "class_id": 33, "character": "Đ", "bbox_xyxy_native": [11, 1, 21, 11], "row_index": 0, "reading_index": 1},
            ],
        })
    if review:
        records[1]["annotation_status"] = "needs_review"
        records[1]["characters"] = records[1]["characters"][:1]
    manifest = {"schema_version": "ocr-char-dataset/1", "dataset_version": "fixture-v1", "parent_manifest_sha256": "a" * 64, "alphabet": ALPHABET, "records": records}
    save_manifest(root, manifest)
    return manifest


def save_manifest(root, manifest):
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def archive_package(root, archive):
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            z.write(path, path.name)
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def test_valid_mapping_context_and_atomic_json(api, tmp_path):
    root = tmp_path / "source"
    package(root)
    ctx = api.validate_dataset(root)
    assert ctx["root"] == root.resolve()
    assert len(ctx["train"]) == len(ctx["validation"]) == len(ctx["ocr_validation"]) == 1
    assert ctx["counts"]["class_counts"]["train"]["Đ"] == 1
    assert "J" in ctx["counts"]["missing_classes"]["train"]
    assert len(ctx["identity"]) == 64
    common = importlib.import_module("ocr_char.common")
    target = tmp_path / "receipt.json"
    common.write_json(target, {"Đ": [1, 2]})
    assert common.read_json(target) == {"Đ": [1, 2]}
    assert common.ALPHABET == ALPHABET and common.VERSION == "ocr-char/1"
    with pytest.raises(ValueError, match="reason"):
        common.require(False, "reason")


@pytest.mark.parametrize("change,match", [
    (lambda r: r["characters"].pop(), "complete|transcript"),
    (lambda r: r["characters"][1].update(class_id=13), "mapping"),
    (lambda r: r.update(text="DJ"), "transcript"),
    (lambda r: r["characters"][1].update(reading_index=0), "reading_index"),
    (lambda r: r["characters"][1].update(char_id="a"), "char_id"),
    (lambda r: r["characters"][1].update(row_index=1), "layout"),
    (lambda r: r["characters"][1].update(bbox_xyxy_native=[1, 1, 40, 12]), "bbox"),
    (lambda r: r.update(width=31), "dimensions"),
    (lambda r: r.update(image_sha256="0" * 64), "hash"),
    (lambda r: r.update(text="DO"), "alphabet"),
])
def test_invalid_accepted_annotation_blocks(api, tmp_path, change, match):
    root = tmp_path / "source"
    manifest = package(root)
    change(manifest["records"][0])
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match=match):
        api.validate_dataset(root)


def test_review_remains_in_ocr_but_cannot_be_exported_as_partial(api, tmp_path):
    root = tmp_path / "source"
    package(root, review=True)
    ctx = api.validate_dataset(root)
    assert len(ctx["ocr_validation"]) == 1 and ctx["validation"] == []
    with pytest.raises(ValueError, match="annotation|accepted"):
        api.export_yolo(ctx, tmp_path / "derived")
    assert not (tmp_path / "derived").exists()


@pytest.mark.parametrize("leak", ["group", "hash"])
def test_split_leakage_blocks(api, tmp_path, leak):
    root = tmp_path / "source"
    manifest = package(root)
    if leak == "group":
        manifest["records"][1]["group_id"] = manifest["records"][0]["group_id"]
    else:
        manifest["records"][1]["image_sha256"] = manifest["records"][0]["image_sha256"]
        (root / "validation.png").write_bytes((root / "train.png").read_bytes())
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="split|leak"):
        api.validate_dataset(root)


def test_test_gate_precedes_any_image_access(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    package(root, test=True)
    def forbidden(*args, **kwargs):
        pytest.fail("No image may be opened before test gate")
    monkeypatch.setattr(Image, "open", forbidden)
    monkeypatch.setattr(api, "sha256", forbidden)
    with pytest.raises(ValueError, match="test.*allow_test"):
        api.validate_dataset(root)


def test_explicit_test_permission(api, tmp_path):
    root = tmp_path / "source"
    package(root, test=True)
    ctx = api.validate_dataset(root, allow_test=True)
    assert len(ctx["test"]) == 1 and len(ctx["records"]) == 3


def test_export_is_repeatable_and_detects_tampering(api, tmp_path):
    root = tmp_path / "source"
    package(root)
    ctx = api.validate_dataset(root)
    work = tmp_path / "derived"
    yaml = api.export_yolo(ctx, work)
    assert yaml == work.resolve() / "data.yaml"
    assert "33: 'Đ'" in yaml.read_text(encoding="utf-8")
    label = next((work / "labels/train").glob("*.txt"))
    lines = label.read_text().splitlines()
    assert [int(line.split()[0]) for line in lines] == [13, 33]
    assert all(0 <= float(value) <= 1 for line in lines for value in line.split()[1:])
    assert api.export_yolo(ctx, work) == yaml
    label.write_text("corrupt")
    with pytest.raises(ValueError, match="hash|modified|receipt"):
        api.export_yolo(ctx, work)


def test_export_refuses_existing_unreceipted_directory(api, tmp_path):
    root = tmp_path / "source"
    package(root)
    work = tmp_path / "derived"
    work.mkdir()
    with pytest.raises(ValueError, match="existing|receipt"):
        api.export_yolo(api.validate_dataset(root), work)


@pytest.mark.parametrize("relative", ["../escape", "/absolute", "C:/escape", "..\\escape"])
def test_safe_path_rejects_traversal(api, tmp_path, relative):
    common = importlib.import_module("ocr_char.common")
    with pytest.raises(ValueError, match="path"):
        common.safe_path(tmp_path, relative)


def test_missing_annotations_is_actionable(api, tmp_path):
    with pytest.raises(ValueError, match="manifest.json|annotation"):
        api.validate_dataset(tmp_path / "missing")


def test_archive_roundtrip_and_checksum(api, tmp_path):
    root = tmp_path / "source"
    package(root)
    archive = tmp_path / "fixture.zip"
    digest = archive_package(root, archive)
    staged = api.stage_archive(archive, tmp_path / "staged", digest)
    assert len(api.validate_dataset(staged)["train"]) == 1
    with pytest.raises(ValueError, match="existing|exists"):
        api.stage_archive(archive, tmp_path / "staged", digest)
    with pytest.raises(ValueError, match="hash|checksum"):
        api.stage_archive(archive, tmp_path / "wrong", "0" * 64)
    assert not (tmp_path / "wrong").exists()


@pytest.mark.parametrize("bad_name", ["../escape.png", "C:/escape.png", "test/payload.png"])
def test_archive_preflight_never_extracts_forbidden_payload(api, tmp_path, bad_name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(bad_name, b"forbidden")
        z.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="path|test"):
        api.stage_archive(archive, tmp_path / "staged", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert not (tmp_path / "staged").exists()


def test_archive_test_manifest_gate_precedes_extraction(api, tmp_path):
    root = tmp_path / "source"
    package(root, test=True)
    archive = tmp_path / "test.zip"
    digest = archive_package(root, archive)
    with pytest.raises(ValueError, match="test.*allow_test"):
        api.stage_archive(archive, tmp_path / "staged", digest)
    assert not (tmp_path / "staged").exists()


def test_same_pixels_in_different_file_bytes_are_split_leakage(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    with Image.open(root / "train.png") as image:
        image.save(root / "validation.bmp")
    manifest["records"][1]["image"] = "validation.bmp"
    manifest["records"][1]["image_sha256"] = hashlib.sha256((root / "validation.bmp").read_bytes()).hexdigest()
    assert manifest["records"][1]["image_sha256"] != manifest["records"][0]["image_sha256"]
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="pixel.*hash|split"):
        api.validate_dataset(root)


@pytest.mark.parametrize("status", ["accepted", "needs_review", "draft"])
def test_exif_orientation_requires_versioned_normalization(api, tmp_path, status):
    root = tmp_path / "source"
    manifest = package(root)
    record = manifest["records"][0]
    oriented = root / "oriented.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (30, 12), (20, 30, 40)).save(oriented, exif=exif)
    record.update(image=oriented.name,
                  image_sha256=hashlib.sha256(oriented.read_bytes()).hexdigest(),
                  annotation_status=status)
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="EXIF orientation.*versioned.*normaliz"):
        api.validate_dataset(root)
    work = tmp_path / "derived"
    with pytest.raises(ValueError, match="EXIF orientation"):
        api.export_yolo({"root": root}, work)
    assert not work.exists()


def test_explicit_normal_exif_orientation_is_allowed(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    image = root / "normal.jpg"
    exif = Image.Exif()
    exif[274] = 1
    Image.new("RGB", (30, 12), (20, 30, 40)).save(image, exif=exif)
    manifest["records"][0].update(image=image.name,
                                  image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    save_manifest(root, manifest)
    assert len(api.validate_dataset(root)["train"]) == 1


def test_safe_path_rejects_escaping_symlink(api, tmp_path):
    common = importlib.import_module("ocr_char.common")
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("OS account cannot create symlinks")
    with pytest.raises(ValueError, match="path"):
        common.safe_path(root, "linked/image.png")


def test_zip_symlink_blocks_before_destination_creation(api, tmp_path):
    archive = tmp_path / "link.zip"
    entry = zipfile.ZipInfo("image.png")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(entry, "../outside")
        z.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="links"):
        api.stage_archive(archive, tmp_path / "staged", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert not (tmp_path / "staged").exists()


def test_zip_case_colliding_paths_block_before_destination_creation(api, tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("images/A.png", "one")
        z.writestr("images/a.png", "two")
        z.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="Duplicate"):
        api.stage_archive(archive, tmp_path / "staged", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert not (tmp_path / "staged").exists()


def test_zip_file_directory_conflict_blocks_before_extraction(api, tmp_path):
    archive = tmp_path / "conflict.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("images", "file")
        z.writestr("images/a.png", "nested")
        z.writestr("manifest.json", json.dumps({"records": []}))
    with pytest.raises(ValueError, match="path conflict"):
        api.stage_archive(archive, tmp_path / "staged", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert not (tmp_path / "staged").exists()


def test_review_image_is_accounted_but_never_written_as_partial_label(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    review = dict(manifest["records"][0], image_id="review-train", image="review.png", group_id="review-group", annotation_status="needs_review", characters=[])
    Image.new("RGB", (30, 12), (90, 90, 90)).save(root / "review.png")
    review["image_sha256"] = hashlib.sha256((root / "review.png").read_bytes()).hexdigest()
    manifest["records"].append(review)
    save_manifest(root, manifest)
    ctx = api.validate_dataset(root)
    work = tmp_path / "derived"
    api.export_yolo(ctx, work)
    assert len(list((work / "labels/train").glob("*.txt"))) == 1
    assert ctx["counts"]["annotation_status"]["needs_review"] == 1


@pytest.mark.parametrize("field", ["characters", "annotation_status", "image_sha256"])
def test_missing_record_fields_give_annotation_gate(api, tmp_path, field):
    root = tmp_path / "source"
    manifest = package(root)
    del manifest["records"][0][field]
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="missing fields.*annotation"):
        api.validate_dataset(root)


def reference_for(manifest):
    fields = ("image_sha256", "width", "height", "group_id", "split", "source_kind", "text")
    return {
        "schema": "ocr-char-parent-cohort/1",
        "parent_manifest_sha256": manifest["parent_manifest_sha256"],
        "records": {record["image_id"]: {key: record[key] for key in fields if key != "text" or record["split"] != "test"}
                    for record in manifest["records"]},
        "blocked_test": {
            "groups": [r["group_id"] for r in manifest["records"] if r["split"] == "test"],
            "image_sha256": [r["image_sha256"] for r in manifest["records"] if r["split"] == "test"],
        },
    }


@pytest.mark.parametrize("cache_name", ["labels/train.cache", "labels/val.cache"])
def test_export_tolerates_exact_framework_label_cache(api, tmp_path, cache_name):
    root = tmp_path / "source"
    package(root)
    ctx = api.validate_dataset(root)
    work = tmp_path / "derived"
    yaml = api.export_yolo(ctx, work)
    (work / cache_name).write_bytes(b"framework label cache")
    assert api.export_yolo(ctx, work) == yaml
    next((work / "labels/train").glob("*.txt")).write_text("modified label")
    with pytest.raises(ValueError, match="hash|modified"):
        api.export_yolo(ctx, work)


@pytest.mark.parametrize("extra", ["labels/other.cache", "labels/train.cache.npy", "images/train/image.npy", "labels/train/extra.txt"])
def test_export_still_rejects_unexpected_files(api, tmp_path, extra):
    root = tmp_path / "source"
    package(root)
    ctx = api.validate_dataset(root)
    work = tmp_path / "derived"
    api.export_yolo(ctx, work)
    (work / extra).write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="receipt inventory"):
        api.export_yolo(ctx, work)


@pytest.mark.parametrize("width,height", [(9, 12), (30, 9)])
def test_images_below_framework_minimum_are_blocked(api, tmp_path, width, height):
    root = tmp_path / "source"
    manifest = package(root)
    record = manifest["records"][0]
    Image.new("RGB", (width, height), (10, 20, 30)).save(root / record["image"])
    record.update(width=width, height=height, annotation_status="needs_review", characters=[],
                  image_sha256=hashlib.sha256((root / record["image"]).read_bytes()).hexdigest())
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="10.*Ultralytics|Ultralytics.*10"):
        api.validate_dataset(root)


def test_duplicate_class_and_box_is_blocked_before_loader_deduplication(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    record = manifest["records"][0]
    record["text"] = "DD"
    record["characters"][1].update(class_id=13, character="D", bbox_xyxy_native=[1, 1, 9, 11])
    save_manifest(root, manifest)
    with pytest.raises(ValueError, match="Duplicate.*class.*bbox"):
        api.validate_dataset(root)


def test_trusted_reference_context_survives_export_and_archive_staging(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    ctx = api.validate_dataset(root, reference=reference)
    assert ctx["reference"] == reference and ctx["diagnostic"] is False
    archive = tmp_path / "trusted.zip"
    digest = archive_package(root, archive)
    staged = api.stage_archive(archive, tmp_path / "staged", digest, reference=reference)
    assert api.validate_dataset(staged, reference=reference)["identity"] == ctx["identity"]
    # Tampering with trusted context before export must not bypass revalidation.
    ctx["reference"]["records"]["img-0"]["group_id"] = "different-trusted-group"
    with pytest.raises(ValueError, match="reference.*group_id"):
        api.export_yolo(ctx, tmp_path / "derived")
    assert not (tmp_path / "derived").exists()


@pytest.mark.parametrize("field,value", [
    ("image_id", "invented"), ("image_sha256", "b" * 64), ("width", 31),
    ("height", 13), ("group_id", "invented-group"), ("split", "validation"),
    ("source_kind", "full_scene"), ("text", "DD"),
])
def test_trusted_reference_mismatch_precedes_any_image_io(api, tmp_path, monkeypatch, field, value):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    manifest["records"][0][field] = value
    save_manifest(root, manifest)
    def forbidden(*args, **kwargs):
        pytest.fail("Reference mismatch must precede image hashing/decoding")
    monkeypatch.setattr(api, "sha256", forbidden)
    monkeypatch.setattr(Image, "open", forbidden)
    with pytest.raises(ValueError, match="reference|cohort"):
        api.validate_dataset(root, reference=reference)


def test_reference_parent_digest_mismatch_precedes_image_io(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    manifest["parent_manifest_sha256"] = "b" * 64
    save_manifest(root, manifest)
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("premature image IO"))
    with pytest.raises(ValueError, match="parent.*reference|reference.*parent"):
        api.validate_dataset(root, reference=reference)


@pytest.mark.parametrize("blocked", ["group", "hash"])
@pytest.mark.parametrize("allow_test", [False, True])
def test_reference_blocked_test_identity_cannot_be_relabelled_train(api, tmp_path, monkeypatch, blocked, allow_test):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    field, key = ("group_id", "groups") if blocked == "group" else ("image_sha256", "image_sha256")
    reference["blocked_test"][key].append(manifest["records"][0][field])
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("premature image IO"))
    with pytest.raises(ValueError, match="test.*group|test.*hash"):
        api.validate_dataset(root, allow_test=allow_test, reference=reference)


def test_real_validation_cohort_is_complete_unless_explicit_diagnostic(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    reference["records"]["validation-not-annotated-yet"] = dict(reference["records"]["img-1"])
    real_open = Image.open
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("full cohort gate must precede image IO"))
    with pytest.raises(ValueError, match="validation.*cohort|cohort.*validation"):
        api.validate_dataset(root, reference=reference)
    monkeypatch.setattr(Image, "open", real_open)
    ctx = api.validate_dataset(root, reference=reference, diagnostic=True)
    assert ctx["diagnostic"] is True
    assert api.export_yolo(ctx, tmp_path / "diagnostic-derived").is_file()


def test_test_reference_uses_no_gt_and_requires_complete_test_cohort(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    manifest = package(root, test=True)
    reference = reference_for(manifest)
    manifest["records"] = [manifest["records"][2]]
    save_manifest(root, manifest)
    assert "text" not in reference["records"]["img-2"]
    assert len(api.validate_dataset(root, allow_test=True, reference=reference)["test"]) == 1
    reference["records"]["unseen-test"] = dict(reference["records"]["img-2"])
    real_open = Image.open
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("test cohort gate must precede image IO"))
    with pytest.raises(ValueError, match="test.*cohort|cohort.*test"):
        api.validate_dataset(root, allow_test=True, reference=reference)
    monkeypatch.setattr(Image, "open", real_open)
    assert len(api.validate_dataset(root, allow_test=True, reference=reference, diagnostic=True)["test"]) == 1


def test_archive_trusted_reference_gate_precedes_image_extraction(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    reference["records"]["img-0"]["group_id"] = "different-trusted-group"
    archive = tmp_path / "untrusted.zip"
    digest = archive_package(root, archive)
    original_open = zipfile.ZipFile.open
    def guarded_open(instance, name, *args, **kwargs):
        filename = name.filename if isinstance(name, zipfile.ZipInfo) else name
        assert filename == "manifest.json", "Cohort mismatch cannot access image ZIP payload"
        return original_open(instance, name, *args, **kwargs)
    monkeypatch.setattr(zipfile.ZipFile, "open", guarded_open)
    with pytest.raises(ValueError, match="reference.*group_id"):
        api.stage_archive(archive, tmp_path / "staged", digest, reference=reference)
    assert not (tmp_path / "staged").exists()


def test_explicit_test_mode_requires_full_test_cohort_even_if_omitted(api, tmp_path, monkeypatch):
    root = tmp_path / "source"
    manifest = package(root, test=True)
    reference = reference_for(manifest)
    manifest["records"] = manifest["records"][:2]
    save_manifest(root, manifest)
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("test cohort gate must precede image IO"))
    with pytest.raises(ValueError, match="test.*cohort|cohort.*test"):
        api.validate_dataset(root, allow_test=True, reference=reference)


def test_archive_propagates_explicit_diagnostic_reference_subset(api, tmp_path):
    root = tmp_path / "source"
    manifest = package(root)
    reference = reference_for(manifest)
    reference["records"]["omitted-validation"] = dict(reference["records"]["img-1"])
    archive = tmp_path / "diagnostic.zip"
    digest = archive_package(root, archive)
    staged = api.stage_archive(archive, tmp_path / "staged", digest,
                               reference=reference, diagnostic=True)
    assert len(api.validate_dataset(staged, reference=reference, diagnostic=True)["train"]) == 1
