import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.extract_street_test_frames import extract_street_test_dataset
from scripts.propose_street_test_videos import validate_candidate_metadata
from scripts.street_test.leak_guard import (
    collect_historical_youtube_ids_and_urls,
    compute_dhash_256,
    hamming_distance_matrix,
    iter_reference_images,
    verify_zero_leak,
)


def _gradient_img(seed: int, size=(320, 180)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 220, size[0], dtype=np.float32)[None, :]
    noise = rng.integers(0, 35, (size[1], size[0], 3), dtype=np.uint8)
    return np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)


def _textured_scene(seed: int, size=(320, 180)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.integers(10, 245, (12, 16, 3), dtype=np.uint8)
    big = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
    fine = rng.integers(0, 25, (size[1], size[0], 3), dtype=np.uint8)
    return np.clip(big.astype(np.int16) + fine, 0, 255).astype(np.uint8)


def test_dhash_packing_vectorized_hamming_and_candidate_filter():
    im1 = Image.fromarray(_gradient_img(1))
    im2 = Image.fromarray(_gradient_img(1))
    im3 = Image.fromarray(np.flip(_gradient_img(2), axis=1))
    h1, h2, h3 = compute_dhash_256(im1), compute_dhash_256(im2), compute_dhash_256(im3)
    assert h1.shape == (32,) and h1.dtype == np.uint8
    dist = hamming_distance_matrix(np.stack([h1, h3]), np.stack([h2, h3]))
    assert dist.shape == (2, 2)
    assert dist[0, 0] == 0 and dist[1, 1] == 0 and dist[0, 1] > 40

    ok, _ = validate_candidate_metadata(
        {"id": "NewVid12345", "duration": 180, "is_live": False, "formats": [{"height": 1080, "vcodec": "avc1"}]},
        blocked_ids={"fm0cX7P6PSw"},
    )
    assert ok is True
    bad_dup, _ = validate_candidate_metadata(
        {"id": "fm0cX7P6PSw", "duration": 180, "is_live": False, "formats": [{"height": 1080}]},
        blocked_ids={"fm0cX7P6PSw"},
    )
    bad_res, _ = validate_candidate_metadata(
        {"id": "LowRes12345", "duration": 180, "is_live": False, "formats": [{"height": 720}]},
        blocked_ids=set(),
    )
    bad_live, _ = validate_candidate_metadata(
        {"id": "LiveSt12345", "duration": 180, "is_live": True, "formats": [{"height": 1080}]},
        blocked_ids=set(),
    )
    assert bad_dup is False and bad_res is False and bad_live is False


def test_zip_member_leak_detection_and_non_adjacent_internal_dedup(tmp_path: Path):
    new_root = tmp_path / "new_test"
    (new_root / "videos").mkdir(parents=True)
    vid_path = new_root / "videos" / "yt_AbCdEfGhIjK_seg1_000000-000006.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    scene_a, scene_b = _gradient_img(10), np.rot90(_gradient_img(99), 2)
    for scene in (scene_a, scene_b, scene_a):
        for _ in range(10):
            vw.write(scene)
    vw.release()

    manifest = extract_street_test_dataset(
        new_root, step=2.0, per_window=2, max_frames_per_video=10, target_total_frames=None, dup_bits=20
    )
    assert manifest["total_frames"] == 2  # Non-adjacent duplicate Scene A dropped

    ref_dir = tmp_path / "ref_pack"
    ref_dir.mkdir()
    kept_file = new_root / manifest["videos"][0]["frames"][0]["file"]
    zpath = ref_dir / "ocr_extra_train_clean_20261118.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("images/crop001.jpg", kept_file.read_bytes())

    meta_dir = tmp_path / "old_meta"
    meta_dir.mkdir()
    (meta_dir / "sources.csv").write_text("url\nhttps://www.youtube.com/watch?v=AbCdEfGhIjK\n", encoding="utf-8")
    (new_root / "youtube-video-list.json").write_text(
        json.dumps({"videos": [{"video_id": "AbCdEfGhIjK", "url": "https://youtu.be/AbCdEfGhIjK"}]}),
        encoding="utf-8",
    )

    ids_urls = collect_historical_youtube_ids_and_urls([meta_dir])
    assert "AbCdEfGhIjK" in ids_urls["video_ids"]

    report = verify_zero_leak(new_root, {"ocr_t4_zip": [zpath]}, [meta_dir], max_dup_bits=20)
    assert report["passed"] is False
    assert report["reference_counts"]["ocr_t4_zip"] == 1
    assert "AbCdEfGhIjK" in report["video_id_overlaps"]
    assert report["sha256_overlaps_count"] == 1
    assert report["dhash_le20_external_count"] == 1


def test_cross_video_global_dedup_and_exact_target_total_frames(tmp_path: Path):
    root = tmp_path / "ds"
    (root / "videos").mkdir(parents=True)

    shared_scene = _textured_scene(777)
    # Video 1 has 4 distinct scenes including shared_scene
    v1 = root / "videos" / "yt_VidOne00001_seg1_000000-000008.mp4"
    vw1 = cv2.VideoWriter(str(v1), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    for sc in (shared_scene, _textured_scene(101), _textured_scene(102), _textured_scene(103)):
        for _ in range(10):
            vw1.write(sc)
    vw1.release()

    # Video 2 starts with shared_scene (should be dropped by cross-video global dedup) + 3 distinct scenes
    v2 = root / "videos" / "yt_VidTwo00002_seg1_000000-000008.mp4"
    vw2 = cv2.VideoWriter(str(v2), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    for sc in (shared_scene, _textured_scene(201), _textured_scene(202), _textured_scene(203)):
        for _ in range(10):
            vw2.write(sc)
    vw2.release()

    manifest = extract_street_test_dataset(
        root, step=2.0, per_window=2, max_frames_per_video=4, target_total_frames=5, dup_bits=20, max_side=240
    )
    assert manifest["total_frames"] == 5
    groups = {v["group_id"] for v in manifest["videos"]}
    assert groups == {"street_yt_VidOne00001", "street_yt_VidTwo00002"}

    # Verify resized max_side=240 and global pairwise dHash > 20 across all 5 kept frames
    hashes = []
    for v in manifest["videos"]:
        for f in v["frames"]:
            p = root / f["file"]
            assert p.is_file()
            assert max(f["width"], f["height"]) <= 240
            with Image.open(p) as im:
                hashes.append(compute_dhash_256(im))
    mat = hamming_distance_matrix(np.stack(hashes), np.stack(hashes))
    upper = mat[np.triu_indices(len(hashes), k=1)]
    assert int(upper.min()) > 20


def test_verify_zero_leak_fails_closed_on_empty_source_and_skips_locked_holdout(tmp_path: Path):
    new_root = tmp_path / "clean_test"
    (new_root / "frames").mkdir(parents=True)
    f1 = new_root / "frames" / "f1.jpg"
    f2 = new_root / "frames" / "f2.jpg"
    Image.fromarray(_textured_scene(501)).save(f1, quality=95)
    Image.fromarray(_textured_scene(502)).save(f2, quality=95)
    (new_root / "youtube-video-list.json").write_text(
        json.dumps({"schema": "youtube-street-video-list/2", "videos": [
            {"video_id": "BrandNew111", "url": "https://www.youtube.com/watch?v=BrandNew111"}
        ]}),
        encoding="utf-8",
    )

    # Setup simulated archive8 directory with train, validation, and locked images/test
    arch_root = tmp_path / "archive8-ocr" / "20261005-v001-rd"
    (arch_root / "images" / "train").mkdir(parents=True)
    (arch_root / "images" / "validation").mkdir(parents=True)
    (arch_root / "images" / "test").mkdir(parents=True)
    Image.fromarray(_textured_scene(601)).save(arch_root / "images" / "train" / "tr1.jpg")
    Image.fromarray(_textured_scene(602)).save(arch_root / "images" / "validation" / "va1.jpg")
    # Put an exact copy of f1 inside locked images/test to verify locked test dir is NEVER read
    (arch_root / "images" / "test" / "locked_holdout.jpg").write_bytes(f1.read_bytes())

    yielded = list(iter_reference_images({"arch8": [arch_root]}))
    assert len(yielded) == 2
    assert all("locked_holdout.jpg" not in vpath for _, vpath, _ in yielded)

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "old.json").write_text(
        json.dumps({"videos": [{"video_id": "OldVid99999", "url": "https://www.youtube.com/watch?v=OldVid99999"}]}),
        encoding="utf-8",
    )

    # Empty source must fail closed
    empty_dir = tmp_path / "empty_src"
    empty_dir.mkdir()
    rep_empty = verify_zero_leak(new_root, {"arch8": [arch_root], "empty_src": [empty_dir]}, [meta_dir])
    assert rep_empty["passed"] is False
    assert "empty_src" in rep_empty["empty_reference_sources"]

    # Clean run with non-empty reference sources must pass
    rep_ok = verify_zero_leak(new_root, {"arch8": [arch_root]}, [meta_dir])
    assert rep_ok["passed"] is True
    assert rep_ok["reference_counts"]["arch8"] == 2
    assert rep_ok["video_id_overlaps_count"] == 0
    assert rep_ok["url_overlaps_count"] == 0
    assert rep_ok["sha256_overlaps_count"] == 0
    assert rep_ok["dhash_le20_external_count"] == 0
    assert rep_ok["dhash_le20_internal_count"] == 0
    assert (new_root / "leak-check-report.json").is_file()
