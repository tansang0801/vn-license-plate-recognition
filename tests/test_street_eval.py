import json

import cv2
import numpy as np
import pytest

from scripts.extract_street_eval_frames import run as extract
from scripts.multiclass_detection_review import ReviewStore, export_reviewed_records
from scripts.prepare_street_eval_queue import build


def make_video(path, seconds_moving=6, seconds_still=6, fps=10, size=(320, 240)):
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    rng = np.random.default_rng(0)
    for i in range(seconds_moving * fps):  # a different random scene every frame
        frame = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        vw.write(frame)
    still = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    for i in range(seconds_still * fps):  # stopped at a red light
        vw.write(still)
    vw.release()


@pytest.fixture()
def street_root(tmp_path):
    root = tmp_path / 'street'
    (root / 'videos').mkdir(parents=True)
    make_video(root / 'videos' / 'Nga Tu 1.mp4')
    (root / 'videos' / 'notes.txt').write_text('ignore me')
    return root


def test_extract_keeps_sparse_frames_and_skips_duplicates(street_root):
    m = extract(street_root, step=2.0, per_window=3, max_frames=50)
    v = m['videos'][0]
    assert 'error' not in v and v['group_id'] == 'street_nga-tu-1'
    times = [f['time_s'] for f in v['frames']]
    assert times == sorted(times) and all(b - a >= 1.0 for a, b in zip(times, times[1:]))
    # 6 s moving -> 3 windows kept; 6 s still -> first still frame kept, the rest skipped
    assert len(v['frames']) == 4 and v['skipped_duplicates'] == 2
    for f in v['frames']:
        assert (street_root / f['file']).is_file()
    with pytest.raises(FileExistsError):
        extract(street_root)


def test_unreadable_video_reported_not_crashing(tmp_path):
    root = tmp_path / 's'
    (root / 'videos').mkdir(parents=True)
    (root / 'videos' / 'broken.mp4').write_bytes(b'not a video')
    m = extract(root)
    assert 'error' in m['videos'][0] and m['total_frames'] == 0


def test_plate_only_queue_and_review(street_root):
    extract(street_root, step=2.0, per_window=3, max_frames=50)
    build(street_root, 'vn_street_eval')
    q = json.loads((street_root / 'queue.json').read_text(encoding='utf-8'))
    assert q['required_classes'] == [0] and q['records'] == 4
    s = ReviewStore(street_root)
    assert s.required == [0]
    iid = q['order'][0]
    r = s.get(iid)
    assert r['allowed_splits'] == ['validation', 'test'] and r['objects'] == []
    d = {'reviewer': 'sang', 'reviewer_kind': 'human', 'status': 'complete',
         'labels_complete_for_classes': [0], 'objects': [{'class_id': 0, 'bbox_xyxy': [10, 10, 40, 22]}]}
    with pytest.raises(ValueError, match='only labels'):
        s.submit_review(iid, 0, dict(d, objects=[{'class_id': 1, 'bbox_xyxy': [0, 0, 50, 50]}]))
    with pytest.raises(ValueError, match='plate'):
        s.submit_review(iid, 0, dict(d, labels_complete_for_classes=[]))
    s.submit_review(iid, 0, d)
    out = export_reviewed_records(street_root)
    assert [x['image_id'] for x in out] == [iid]
    # a frame with no plate is still a valid, complete evaluation image
    s.submit_review(q['order'][1], 0, dict(d, objects=[]))
    assert len(export_reviewed_records(street_root)) == 2
    with pytest.raises(FileExistsError):
        build(street_root, 'vn_street_eval')


def test_bad_required_classes_rejected(street_root):
    extract(street_root, step=2.0, per_window=3, max_frames=50)
    build(street_root, 'x')
    q = json.loads((street_root / 'queue.json').read_text(encoding='utf-8'))
    q['required_classes'] = [9]
    (street_root / 'queue.json').write_text(json.dumps(q), encoding='utf-8')
    with pytest.raises(ValueError):
        ReviewStore(street_root)


# ------------------------------------------------------------ YouTube segments

from pathlib import Path  # noqa: E402

from scripts.download_youtube_street_videos import clip_name  # noqa: E402
from scripts.extract_street_eval_frames import group_of  # noqa: E402


def test_clip_name_and_grouping():
    a = clip_name('Fgqq5i1o0j8', 1, '00:00:00', '00:00:12')
    b = clip_name('Fgqq5i1o0j8', 2, '00:00:20', '00:03:25')
    assert a == 'yt_Fgqq5i1o0j8_seg1_000000-000012.mp4'
    assert group_of(Path(a)) == group_of(Path(b)) == 'street_yt_Fgqq5i1o0j8'
    assert group_of(Path(clip_name('_8IZojhXqEw', 1, '00:01:00', '00:10:00'))) == 'street_yt__8IZojhXqEw'
    assert group_of(Path('Nga Tu 1.mp4')) == 'street_nga-tu-1'
    with pytest.raises(ValueError):
        clip_name('not-an-id', 1, '0', '1')


def make_random_video(path, seconds, fps=10, size=(160, 120), seed=0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    rng = np.random.default_rng(seed)
    for _ in range(seconds * fps):
        vw.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    vw.release()


def test_segments_share_group_and_quota_spread_over_whole_clip(tmp_path):
    root = tmp_path / 'yt'
    (root / 'videos').mkdir(parents=True)
    make_random_video(root / 'videos' / clip_name('Fgqq5i1o0j8', 1, '0', '1'), 10, seed=1)
    make_random_video(root / 'videos' / clip_name('Fgqq5i1o0j8', 2, '2', '3'), 30, seed=2)
    make_random_video(root / 'videos' / clip_name('fm0cX7P6PSw', 1, '0', '1'), 60, seed=3)
    m = extract(root, step=2.0, per_window=3, max_frames=8)
    by_file = {v['video']: v for v in m['videos']}
    seg1 = by_file['yt_Fgqq5i1o0j8_seg1_0-1.mp4']
    seg2 = by_file['yt_Fgqq5i1o0j8_seg2_2-3.mp4']
    other = by_file['yt_fm0cX7P6PSw_seg1_0-1.mp4']
    assert seg1['group_id'] == seg2['group_id'] == 'street_yt_Fgqq5i1o0j8'
    # quota 8 per video split 10 s : 30 s -> 2 + 6
    assert (seg1['frame_quota'], seg2['frame_quota']) == (2, 6)
    assert len(seg1['frames']) + len(seg2['frames']) == 8
    # 60 s clip with 8 frames: spread out, not packed into the first 16 s
    t = [f['time_s'] for f in other['frames']]
    assert len(t) == 8 and t[-1] >= 45
