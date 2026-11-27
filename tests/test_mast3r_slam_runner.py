"""MASt3R-SLAM runner (scripts/baselines/run_mast3r_slam.py): which frames have a pose in the map, which runs failed,
and which factor-graph edges link a query to the map."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_mast3r_slam as rm  # noqa: E402
from reloc_metrics import first_map_link  # noqa: E402
from run_mast3r_slam import compare_map, read_frames, read_links  # noqa: E402


def _row(i, state, x=0.0, q=(0.0, 0.0, 0.0, 1.0)):
    return f"{i} {x} 0.0 0.0 {q[0]} {q[1]} {q[2]} {q[3]} {state}\n"


def test_only_tracked_and_relocalized_frames_have_a_pose(tmp_path):
    f = tmp_path / "stream_all.txt"
    f.write_text(_row(0, 2) + _row(1, 1, 5.0) + _row(2, 0, 5.0) + _row(3, 3, 1.0) + _row(4, 2, 1.1))
    frames, bad = read_frames(f)
    assert bad == 0
    assert {i: s for i, (s, _) in frames.items()} == {0: 2, 1: 1, 2: 1, 3: 2, 4: 2}   # 3 (relocalized) is a pose
    assert frames[3][1][0, 3] == 1.0


def test_a_non_finite_pose_is_counted_not_dropped(tmp_path):
    f = tmp_path / "stream_all.txt"
    f.write_text(_row(0, 2) + _row(1, 2, float("nan")) + _row(2, 1, float("nan")) + _row(3, 3, q=(0.0, 0.0, 0.0, 0.0)))
    frames, bad = read_frames(f)
    assert bad == 2                     # frames 1 and 3 are reported poses that are not poses; frame 2 has no pose anyway
    assert set(frames) == {0}


def test_session_links_include_the_maps_last_keyframe(tmp_path):
    # keyframes 0-4 of the map (frames 0..40), the query's first keyframe (frame 100) relocalized against the map's last
    # keyframe (consecutive keyframe index: "adjacent") and keyframe 2
    f = tmp_path / "edges.txt"
    f.write_text("0 10 1\n10 20 1\n20 30 1\n30 40 1\n100 40 1\n100 20 0\n110 100 1\n")
    n_map = 50
    assert first_map_link(read_links(f, adjacent_is_link=True), n_map) == 100
    assert first_map_link(read_links(tmp_path / "missing.txt", adjacent_is_link=True), n_map) is None
    f.write_text("0 10 1\n100 40 1\n110 100 1\n")       # stream protocol: only a sequential edge across the jump
    assert first_map_link(read_links(f, adjacent_is_link=False), n_map) is None


def test_map_comparison(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text(_row(0, 2) + _row(1, 2, 0.5))
    b.write_text(_row(0, 2) + _row(1, 2, 0.5))
    assert compare_map(a, b)["identical"]
    b.write_text(_row(0, 2) + _row(1, 2, 0.75))
    r = compare_map(a, b)
    assert not r["identical"] and r["same_frames_and_states"] and np.isclose(r["max_position_diff"], 0.25)
    assert compare_map(a, tmp_path / "none.txt") == {"compared": False}


def test_frame_step_maps_stream_indices_to_frames():
    # every second frame of each sequence: map frames 0, 2, ..., query frames 0, 2, ... from the sequence start
    n_map = 7                                   # an odd map: the query still starts at its own frame 0
    n_map_s = len(range(0, n_map, 2))           # 4 map frames in the stream (0, 2, 4, 6)
    assert [rm.frame_of(i, n_map_s, 2) for i in range(n_map_s)] == [(True, 0), (True, 2), (True, 4), (True, 6)]
    assert rm.frame_of(n_map_s, n_map_s, 2) == (False, 0)
    assert rm.frame_of(n_map_s + 3, n_map_s, 2) == (False, 6)
    assert rm.frame_of(n_map_s + 3, n_map_s, 2, q0=100) == (False, 106)        # stream protocol: q0 = trial start
    # trials [a, b) of query frames -> stream ranges of the frames j with j % 2 == 0
    assert rm.stream_trials([(0, 100), (50, 150)], n_map_s, 2) == [[4, 54], [29, 79]]
    assert rm.stream_trials([(0, 100)], n_map_s, 1) == [[4, 104]]
    assert rm.stream_trials([(3, 10)], 0, 2) == [[2, 5]]                        # frames 4, 6, 8
