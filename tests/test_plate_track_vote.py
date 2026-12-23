import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plate_track_vote import PlateTracker, iou, plate_format_ok, vote  # noqa: E402


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_vote_fixes_single_char_error():
    reads = [("51C09505", 0.99)] * 5 + [("61C09505", 0.6)] * 2
    text, agree = vote(reads)
    assert text == "51C09505"
    assert 0.5 < agree < 1.0


def test_vote_prefers_dominant_length():
    text, _ = vote([("51C09505", 0.9), ("51C09505", 0.9), ("51C0950", 0.3)])
    assert text == "51C09505"


def test_tracker_links_moving_box_and_confirms():
    tr = PlateTracker(min_hits=3, min_w=30)
    ids = [tr.assign([[100 + 5 * k, 100, 180 + 5 * k, 130]], 0.2 * k)[0] for k in range(4)]
    assert len(set(ids)) == 1
    for _ in range(4):
        tr.add_read(ids[0], "52H71664", 0.9, 80)
    assert tr.confirmed(tr.tracks[ids[0]])[0] == "52H71664"


def test_small_crops_do_not_vote_and_lost_tracks_close():
    tr = PlateTracker(min_hits=3, min_w=30, max_age_s=1.0)
    tid = tr.assign([[0, 0, 20, 10]], 0.0)[0]
    for _ in range(5):
        tr.add_read(tid, "51C00000", 0.5, 20)
    assert tr.confirmed(tr.tracks[tid]) is None
    assert tr.pop_finished(0.5) == []
    assert [t.tid for t in tr.pop_finished(2.0)] == [tid]


def test_two_plates_stay_separate():
    tr = PlateTracker()
    a, b = tr.assign([[0, 0, 80, 30], [500, 300, 580, 330]], 0.0)
    a2, b2 = tr.assign([[4, 0, 84, 30], [505, 300, 585, 330]], 0.2)
    assert (a, b) == (a2, b2) and a != b


def test_plate_format():
    assert plate_format_ok("51C09505") and plate_format_ok("59X312345")
    assert not plate_format_ok("HC0000")


def test_fast_moving_plate_links_but_different_size_does_not():
    tr = PlateTracker()
    a = tr.assign([[666, 706, 770, 801]], 0.0)[0]
    assert tr.assign([[843, 634, 933, 712]], 0.2)[0] == a
    assert tr.assign([[1000, 600, 1300, 700]], 0.4)[0] != a


def test_all_different_reads_not_confirmed():
    tr = PlateTracker(min_hits=3)
    tid = tr.assign([[0, 0, 80, 30]], 0.0)[0]
    for s in ["29T8085", "29T8035", "28T8085", "29T6085"]:
        tr.add_read(tid, s, 0.5, 80)
    assert tr.confirmed(tr.tracks[tid]) is None
