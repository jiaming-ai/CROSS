#!/usr/bin/env python3
"""Run MASt3R-SLAM (monocular, calibrated) on a map session and query trials and evaluate the query frames.

MASt3R-SLAM cannot save or load a map.  Two protocols give the query access to the map session:

--protocol session (default since 2026-11-27; the benchmark's protocol for MASt3R-SLAM since 2026-11-25): every query
    (T2) or trial (T3) is a new session in the finished map.  One MASt3R-SLAM process runs the map frames once, keeps
    the map's state at the map / query boundary (keyframes, factor graph, retrieval database, shared states; the back
    end has finished every keyframe), and runs each trial from that state: the state is restored before every trial,
    and the trial starts like a session that has lost tracking (relocalization mode at its first frame, which is what
    MASt3R-SLAM does when tracking is lost; no pose; the tracker's matching reset), so the query never continues the
    map's track.  The map is run once per process instead of once per trial because the restored state is the state that
    ends the map run, exactly (an in-memory copy: no file holds MASt3R-SLAM's several-GB map), while a replay per trial
    costs the whole map session again for every trial (corridor1-1: about 14 min per replay on an H200).  The map that
    every trial of a process starts from is therefore the same map, and with the synchronous back end (below) it is
    also the map of the map-only run (T1): with --map-dir the runner compares the two and stores the result
    (map_vs_t1).  It was byte-identical in every session checked, all run on the GPU model of the map run (an L20); run
    the map task and the queries on one GPU model, since other kernels may round differently.
--protocol stream (the single stream of the 2026-10 results, now with the changes below; the default until 2026-11-27):
    the map session and the trial in one image stream, one process per trial; the query continues the map's
    track across the jump between the two traversals and has to recognise the place by itself (relocalization or loop
    closure).
T3 trials: benchmark/run.py passes --max-trials from its --concat-max-trials, and the benchmark keeps its default 5 for
    MASt3R-SLAM in the session protocol too, although a trial no longer costs a map replay: the 5 evenly spaced trials
    per query are the trials of the published MASt3R-SLAM, AMB3R-SLAM and LingBot-Map rows (office1-6: starts 0, 100,
    150, 200, 300) and the trials that make_tables.count_failed_queries (CONCAT_MAX_TRIALS) counts as failed when a
    query's run fails.  More trials in this system's runs alone would pool its T3 cells over other trials than those
    rows, and a failed query would weigh less than a finished one.  The number does not change any trial's result: the
    map's state is restored before every trial, and a trial's outputs are byte-identical whichever trials the process
    ran before it.

Both protocols run upstream MASt3R-SLAM (rmurai0610/MASt3R-SLAM e6f4e3d) with scripts/baselines/mast3r_slam.patch,
which changes the following, each for the reason given:
  1. Configuration: upstream's evaluation configuration eval_calib.yaml (calibrated, single_thread: the back end
     finishes each new keyframe and each relocalization before the next frame; every second frame).  The patch's
     config/cross_eval.yaml is eval_calib.yaml reading every frame it is given (subsample 1), and this runner gives it
     every --frame-step-th frame of each sequence (default 2, eval_calib.yaml's subsample), counted from the
     sequence's first frame, so that the map, every query session and every trial (whose starts are multiples of the
     trial stride) start at their own first frame; the poses are mapped back to the sequences' frame numbers
     (frame_of), and the scoring holds a pose for up to 10 frames, as for every system.  Upstream's own subsample
     would take every second frame of the concatenated map + query stream, which shifts the query by one frame when
     the map has an odd number of frames.  (From 2026-11-25 to 26 the runner gave it every frame, --frame-step 1;
     the 512-keyframe buffer then overflowed in the SimChange restaurant T2 sessions.)  Until 2026-11 the runner used
     base.yaml, whose back end runs asynchronously and, with
     images read from disk, unpaced: it lagged by up to about 200 map keyframes in the SimChange restaurant scenes,
     relocalization could not retrieve the keyframes it had not processed (and a relocalization during the lag gave
     the retrieval database ids that no longer matched the keyframe indices), and every replay of the same map
     differed.  The same configuration runs the map-only (T1) runs.
  2. Hand-offs between the two processes (single_thread): the back end relocalizes the frame that the main loop
     queued for relocalization, once, and each process waits for its own CUDA work before it tells the other one to
     read what it wrote (a queued frame or keyframe; the poses after an optimisation or a relocalization).  Upstream's
     back end relocalizes whatever frame the shared state holds whenever the mode is relocalization, also before the
     main loop has written the frame and while it overwrites it; a success that lands between two frames leaves the
     main loop waiting for ever; and both processes signal through the multiprocessing manager right after launching
     their asynchronous CUDA writes to the shared tensors, so the back end could relocalize with the features of the
     frame before (the same trial, office1-6 frames 300-358, relocalized at frame 314, 315 or 316 in three runs).  So
     the frame whose own tracking failed gets no relocalization attempt (upstream's main loop queues only the frames
     it processes in relocalization mode, i.e. from the next frame on); every frame processed in relocalization mode
     gets exactly one, with its own data.
  3. Tracking continues from the relocalized keyframe: after a successful relocalization the next frame's initial
     pose is the relocalized keyframe's (optimised) pose, and its matching against that new keyframe starts afresh
     (as upstream does after every new keyframe).  Upstream initialises each frame with the previous frame's pose from
     the shared state, which relocalization does not update, so the first frame after a relocalization started from
     the last pose tracked before the loss: in the kidnapped setting metres and up to 178 deg away, its tracking
     failed and the system went back to relocalization (a relocalize / fail loop).  This is the analogue of
     initialising VGGT-SLAM 2.0's query from its first loop to the map (vggt_slam_session.py, --attach-init loop).
  4. Per-frame poses with the system's own state: a frame has a pose in the map only when its own track() succeeded
     (its pose relative to the keyframe it was tracked against, composed with that keyframe's final pose, as before)
     or when the back end relocalized it into a keyframe (that keyframe's final pose); a keyframe made from a tracked
     frame also gets its keyframe's final pose.  Until 2026-11 a frame counted as tracked whenever its iteration
     started in tracking mode, so a frame whose tracking failed was scored with its initial guess, the stale pose from
     before the loss, which also defeated the age limit (eval_traj.hold_latest); a relocalized frame was never scored.
  5. Non-finite poses: a non-finite keyframe pose after a solve (or a non-finite tracked pose) stops the trial and
     the trial is reported as a failed run (rc -3; the other trials of the process continue from the restored map),
     so benchmark/run.py records the query's T2 / T3 run as failed (make_tables.count_failed_queries then counts all
     its frames / trials as failures) instead of dropping the non-finite rows as frames without a pose; in the
     map-only run it fails the map, and with it every query.  A back end that dies makes the main loop stop with an
     error (it used to wait for ever or carry on without a back end).
  Plus output only: --map-frames / --trials (the session protocol), --no-recon (no point cloud or keyframe images),
  per-frame / edge / status files in the run folder, and the headless import of the viewer.
  Upstream behaviour kept as it is (changing it would change the algorithm): the 512-keyframe buffer (a longer map fails
  with an IndexError, and so does a T2 session, whose query keyframes join the map's in the same buffer: the SimChange
  v3 restaurant map has 296 keyframes, and its sun_45_0 session relocalized at its first frame, tracked and failed
  when it added its 217th keyframe; a T3 trial, 100 frames, added at most 23 to the house map's 175, and the map is
  restored before the next trial); the back end's Gauss-Newton step comes from an undamped sparse Cholesky, and a failed
  factorisation gives a zero step that ends the solve as converged, silently (gn_kernels.cu).  Measured on the
  SimChange v3 hssd_house map: from keyframe 172 of 175 on, every solve leaves all poses exactly unchanged (why it
  fails there is not established), so in the rearr3_100 T2 session and in 18 of its 19 trials the relocalization and
  the query keyframes were never optimised and the query's retrieval edges to the map had no effect.  A linked
  session in which no solve moved anything has the map rows of its keyframe file (stream_t<k>.txt) identical to
  stream_map.txt.  The relocalized keyframe enters with N = 0 (SharedStates carries no N), so the first frame
  tracked against it replaces its pointmap instead of fusing it.
The runner bounds MASt3R-SLAM's CPU thread pools (OpenMP, MKL, OpenBLAS) to --cpu-threads (8): unbounded, every pool
starts one thread per core, and on a loaded 192-core server (l20-2) the map run of office1-1 took 153 s instead of 47 s,
with byte-identical outputs (per-frame poses, keyframes, edges).

Scoring: a query frame has a pose in the map only from the first query frame that a relocalization / retrieval edge
of the final factor graph links to a map frame (reloc_metrics.first_map_link).  In the session protocol every edge
between a query keyframe and a map keyframe is such a link (the query never tracks across the boundary), including one
to the map's last keyframe; in the stream protocol edges between consecutive keyframes are sequential tracking and do
not count.  Poses of the map part are aligned to ground truth (Sim(3) with --sim3) and the same transform evaluates the
query part; frames without a pose take the latest pose of at most 10 frames before (eval_traj.hold_latest).

    python scripts/baselines/run_mast3r_slam.py --map <seq> --query <seq> --out <dir> [--protocol session]
        [--map-dir DIR] [--map-only] [--trial-len N] [--trial-stride S] [--max-trials K] [--r-d R] [--timeout SEC]
        [--sim3] [--cpu-threads 8]

--map-only writes map_poses.txt (idx state t00..t33, camera-to-world; state 2 = pose in the map), map_time.json and
mast3r_map_all.txt (MASt3R-SLAM's per-frame file, for map_vs_t1).  Environment: MAST3R_SLAM_DIR (the patched
MASt3R-SLAM checkout, default third_party/MASt3R-SLAM), MAST3R_SLAM_PY (its venv's python, default .venv-mast3r).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
MS = Path(os.environ.get("MAST3R_SLAM_DIR", ROOT / "third_party/MASt3R-SLAM"))
PY = Path(os.environ.get("MAST3R_SLAM_PY", ROOT / ".venv-mast3r/bin/python"))
sys.path.insert(0, str(ROOT / "scripts/baselines"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_traj import evaluate  # noqa: E402
from reloc_metrics import build_trials, first_map_link, summarize_errors, summarize_trials  # noqa: E402

RC_TIMEOUT, RC_TRACEBACK, RC_NONFINITE, RC_NO_OUTPUT = -9, -2, -3, -4
SHUTDOWN_GRACE = 120.0     # seconds a run may take to exit after it has written all its outputs
# path components that make upstream's load_dataset read the folder as another dataset format
DATASET_WORDS = {"tum", "euroc", "eth3d", "7-scenes", "realsense", "webcam"}


def images(seq: Path):
    return sorted((seq / ("left" if (seq / "left").is_dir() else "rgb")).glob("*.png"))


def stream_trials(trials, n_map_s: int, step: int):
    """The trials [a, b) of query frames as ranges of the session stream (map frames 0, step, 2 step, ... then query
    frames 0, step, ...): the query frames j in [a, b) with j % step == 0 are stream indices n_map_s + j / step."""
    return [[n_map_s + (a + step - 1) // step, n_map_s + (b + step - 1) // step] for a, b in trials]


def frame_of(idx: int, n_map_s: int, step: int, q0: int = 0):
    """(is a map frame, frame number) of stream index idx: map frame idx * step, or query frame q0 + (idx - n_map_s) *
    step (q0: the first query frame of the stream, 0 in the session protocol, the trial's start in the stream one)."""
    if idx < n_map_s:
        return True, idx * step
    return False, q0 + (idx - n_map_s) * step


def make_stream(folder: Path, frames):
    """MASt3R-SLAM's input: a folder of the frames as 000000.png, 000001.png, ... (its RGBFiles reader)."""
    if DATASET_WORDS & set(folder.parts):
        sys.exit(f"{folder}: a path component is one of {sorted(DATASET_WORDS)} (upstream would read another format)")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for i, f in enumerate(frames):
        os.symlink(f, folder / f"{i:06d}.png")


def run_main(stream: Path, save_dir: Path, log: Path, args, extra=(), timeout=None, progress=None, outputs=()):
    """Run the patched main.py; returns (rc, seconds).  progress: a glob in save_dir whose new files restart the
    timeout (one per finished trial), so that `timeout` bounds the map + first trial and then each further trial.
    outputs: the files the run writes last; once all exist, a run that does not exit within SHUTDOWN_GRACE (a hang in
    the shutdown of its processes, after its results are written) is stopped and counts as finished."""
    shutil.rmtree(save_dir, ignore_errors=True)
    save_dir.mkdir(parents=True)
    cmd = [str(PY), "main.py", "--dataset", str(stream), "--config", args.config,
           "--calib", str(args.out / "calib.yaml"), "--no-viz", "--no-recon", "--save-as", str(save_dir)] + list(extra)
    timeout = args.timeout if timeout is None else timeout
    t0 = last = time.time()
    seen, finished = 0, None
    with open(log, "w") as f:
        # the back end is a second process: kill the whole process group at the end (it would keep the GPU memory).
        # CPU thread pools bounded to --cpu-threads (see the docstring)
        threads = {k: str(args.cpu_threads) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        proc = subprocess.Popen(cmd, cwd=str(MS), stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, PYTHONUNBUFFERED="1", **threads))
        try:
            while True:
                try:
                    rc = proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if progress:
                    n = len(list(save_dir.glob(progress)))
                    if n > seen:
                        seen, last = n, time.time()
                if outputs and finished is None and all(o.is_file() for o in outputs):
                    finished = time.time()
                if finished is not None and time.time() - finished > SHUTDOWN_GRACE:
                    rc = 0
                    f.write(f"\nSTOPPED {SHUTDOWN_GRACE:.0f} s after its last output (shutdown did not finish)\n")
                    break
                if time.time() - last > timeout:
                    rc = RC_TIMEOUT
                    f.write("\nTIMEOUT\n")
                    break
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if rc == 0 and "Traceback (most recent call last)" in log.read_text(errors="replace"):
        rc = RC_TRACEBACK          # e.g. an exception in a child process; a healthy run logs none
    return rc, time.time() - t0


def read_frames(path: Path):
    """MASt3R-SLAM's per-frame file: {frame id: (state, T camera-to-world)} and the number of non-finite poses."""
    out, bad = {}, 0
    if not path.is_file() or path.stat().st_size == 0:
        return out, bad
    rows = np.loadtxt(path, ndmin=2)
    for r in rows:
        idx, st = int(r[0]), int(r[8])
        if not np.all(np.isfinite(r[1:8])) or np.linalg.norm(r[4:8]) < 1e-6:
            bad += st >= 2         # a pose the system reports as its pose, but not a pose
            continue
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(r[4:8] / np.linalg.norm(r[4:8])).as_matrix()
        T[:3, 3] = r[1:4]
        out[idx] = (2 if st >= 2 else 1, T)     # 2: own track succeeded or relocalized keyframe; 1: no pose
    return out, bad


def read_links(path: Path, adjacent_is_link: bool):
    if not path.is_file() or path.stat().st_size == 0:
        return []
    e = np.loadtxt(path, ndmin=2)
    return [(r[0], r[1]) for r in e if adjacent_is_link or int(r[2]) == 0]


def compare_map(mine: Path, t1: Path):
    """The session run's map at the boundary against the map-only run's map (the same frames, states and poses?)."""
    if not t1.is_file() or not mine.is_file():
        return {"compared": False}
    a, b = np.loadtxt(mine, ndmin=2), np.loadtxt(t1, ndmin=2)
    if a.shape != b.shape or not np.array_equal(a[:, [0, 8]], b[:, [0, 8]]):
        return {"compared": True, "identical": False, "same_frames_and_states": False}
    d = np.abs(a[:, 1:4] - b[:, 1:4])
    return {"compared": True, "identical": bool(mine.read_bytes() == t1.read_bytes()), "same_frames_and_states": True,
            "max_position_diff": float(np.nanmax(d)) if d.size else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim3", action="store_true", help="align with Sim(3) instead of SE(3)")
    ap.add_argument("--trial-len", type=int, default=0)
    ap.add_argument("--trial-stride", type=int, default=None)
    ap.add_argument("--r-d", type=float, default=2.0)
    ap.add_argument("--config", default="config/cross_eval.yaml", help="MASt3R-SLAM config (relative to its repo)")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="seconds per run (stream: per trial; session: the map + first trial, then each further trial)")
    ap.add_argument("--map-only", action="store_true", help="run on the map sequence alone (single-session accuracy)")
    ap.add_argument("--max-trials", type=int, default=0,
                    help="evaluate at most this many evenly spaced trials (0: all; benchmark/run.py passes its "
                         "--concat-max-trials, 5 in the tables: see the docstring)")
    ap.add_argument("--protocol", choices=["stream", "session"], default="session",
                    help="session (default): every query / trial a new session in the map, run once per process; stream: "
                         "the map session and the trial in one image stream, one process per trial")
    ap.add_argument("--map-dir", default=None,
                    help="session: folder of the map-only run, to check that the map is the same")
    ap.add_argument("--frame-step", type=int, default=2,
                    help="MASt3R-SLAM sees every frame-step-th frame of each sequence (default 2: upstream's evaluation "
                         "configuration eval_calib.yaml takes every second frame); poses are mapped back to frame numbers")
    ap.add_argument("--cpu-threads", type=int, default=8,
                    help="threads of MASt3R-SLAM's CPU thread pools (OpenMP / MKL / OpenBLAS); it computes on the GPU")
    args = ap.parse_args()
    m, q = Path(args.map).resolve(), Path(args.query).resolve()
    out = args.out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "out": str(out), "mast3r_slam_dir": str(MS),
                                               "python": str(PY)}, indent=1))
    lm, lq = images(m), images(q)
    n_map = len(lm)
    step = args.frame_step
    assert step >= 1, step
    lm_s = lm[::step]                           # the map frames MASt3R-SLAM sees (frame i * step at stream index i)
    n_map_s = len(lm_s)
    calib = json.loads((m / "calib.json").read_text())
    K = np.asarray(calib["K"])
    (out / "calib.yaml").write_text(
        f"width: {calib['width']}\nheight: {calib['height']}\ncalibration: [{K[0,0]}, {K[1,1]}, {K[0,2]}, {K[1,2]}]\n")
    gt_map = np.loadtxt(m / "poses_left.txt").reshape(-1, 4, 4)
    logs = out / "mast3r"

    if args.map_only:
        stream = out / "stream"
        make_stream(stream, lm_s)
        rc, dt = run_main(stream, logs / "map", out / "mast3r_map.log", args,
                          outputs=[logs / "map" / "stream_status.json"])
        poses, bad = read_frames(logs / "map" / "stream_all.txt")
        status_f = logs / "map" / "stream_status.json"
        status = json.loads(status_f.read_text()) if status_f.is_file() else {}
        if rc == 0 and (bad or status.get("nonfinite")):
            rc = RC_NONFINITE
        if rc == 0 and not status_f.is_file():
            rc = RC_NO_OUTPUT
        with open(out / "map_poses.txt", "w") as f:
            for i in sorted(poses):
                st, T = poses[i]
                f.write(f"{frame_of(i, n_map_s, step)[1]} {st} " + " ".join(f"{v:.9f}" for v in T.reshape(-1)) + "\n")
        if (logs / "map" / "stream_all.txt").is_file():
            shutil.copy(logs / "map" / "stream_all.txt", out / "mast3r_map_all.txt")
        (out / "map_time.json").write_text(json.dumps({"rc": rc, "seconds": dt, "n_frames": n_map,
                                                       "keyframes": status.get("keyframes"), "nonfinite_rows": bad,
                                                       "config": args.config, "frame_step": step}))
        shutil.rmtree(stream, ignore_errors=True)
        sys.exit(0 if rc == 0 else 1)     # a crashed / timed-out / non-finite mapping run is a failed T1 session

    gt_query = np.loadtxt(q / "poses_left.txt").reshape(-1, 4, 4)
    trials = build_trials(len(lq), args.trial_len, args.trial_stride)
    if args.max_trials and len(trials) > args.max_trials:
        trials = [trials[i] for i in np.linspace(0, len(trials) - 1, args.max_trials).round().astype(int)]

    # run the system: per trial (rc, seconds, per-frame file, edge file, status file, query frame of stream index n_map)
    runs = []
    extra_summary = {"protocol": args.protocol, "config": args.config, "frame_step": step}
    if args.protocol == "session":
        stream = out / "stream"
        make_stream(stream, lm_s + lq[::step])  # the map frames, then the query frames (frame j: stream n_map_s + j / step)
        (out / "trials.json").write_text(json.dumps(stream_trials(trials, n_map_s, step)))
        save = logs / "session"
        rc, dt = run_main(stream, save, out / "mast3r_session.log", args,
                          ["--map-frames", str(n_map_s), "--trials", str(out / "trials.json")],
                          progress="stream_t*_status.json",
                          outputs=[save / f"stream_t{ti}_status.json" for ti in range(len(trials))])
        map_status_f = save / "stream_map_status.json"
        map_failed = map_status_f.is_file() and json.loads(map_status_f.read_text()).get("nonfinite")
        for ti in range(len(trials)):
            st_f = save / f"stream_t{ti}_status.json"
            st = json.loads(st_f.read_text()) if st_f.is_file() else None
            trc = RC_NONFINITE if map_failed else (0 if st is not None else (rc if rc != 0 else RC_NO_OUTPUT))
            runs.append({"rc": trc, "seconds": st.get("seconds", 0.0) if st else 0.0, "status": st or {},
                         "all": save / f"stream_t{ti}_all.txt", "edges": save / f"stream_t{ti}_edges.txt", "q0": 0})
        extra_summary.update({"process_rc": rc, "process_seconds": dt, "map_failed": bool(map_failed)})
        if map_status_f.is_file():
            extra_summary["map_keyframes"] = json.loads(map_status_f.read_text()).get("keyframes")
        if args.map_dir:
            extra_summary["map_vs_t1"] = compare_map(save / "stream_map_all.txt",
                                                     Path(args.map_dir) / "mast3r_map_all.txt")
        shutil.rmtree(stream, ignore_errors=True)
    else:
        for ti, (a, b) in enumerate(trials):
            stream = out / f"stream_t{ti}"
            make_stream(stream, lm_s + lq[a:b][::step])  # the map traversal followed by the trial (frame a + k step: n_map_s + k)
            save = logs / f"t{ti}"
            rc, dt = run_main(stream, save, out / f"mast3r_t{ti}.log", args,
                              outputs=[save / f"stream_t{ti}_status.json"])
            st_f = save / f"stream_t{ti}_status.json"
            st = json.loads(st_f.read_text()) if st_f.is_file() else None
            if rc == 0 and st is None:
                rc = RC_NO_OUTPUT
            runs.append({"rc": rc, "seconds": dt, "status": st or {}, "all": save / f"stream_t{ti}_all.txt",
                         "edges": save / f"stream_t{ti}_edges.txt", "q0": a})
            shutil.rmtree(stream, ignore_errors=True)

    all_rows, per_trial = [], []
    for ti, ((a, b), run) in enumerate(zip(trials, runs)):
        frames, bad = read_frames(run["all"])
        rc = run["rc"]
        if rc == 0 and (bad or run["status"].get("nonfinite")):
            rc = RC_NONFINITE        # a non-finite pose: a failed run, not frames without a pose
        # query frames count only from the first query keyframe linked to a map keyframe (see the docstring)
        link = first_map_link(read_links(run["edges"], adjacent_is_link=args.protocol == "session"), n_map_s)
        q0 = run["q0"]
        per_trial.append({"trial": ti, "rc": rc, "seconds": run["seconds"], "start": a, "end": b,
                          "map_link": None if link is None else int(frame_of(int(link), n_map_s, step, q0)[1]),
                          "edge_log": run["edges"].is_file(), "nonfinite_rows": bad,
                          **{k: run["status"].get(k) for k in ("keyframes", "map_keyframes", "frame_states")}})
        map_poses, query_poses = {}, {}
        for idx, (st, T) in frames.items():
            is_map, fr = frame_of(idx, n_map_s, step, q0)
            if is_map:
                map_poses[fr] = (st, T)
            else:
                query_poses[fr] = (1 if link is None or idx < link else st, T)
        rws = None
        if rc == 0:
            rws, _ = evaluate(map_poses, query_poses, gt_map, gt_query, sim3=args.sim3, frame_range=(a, b))
        if rws is None:
            rws = [{"frame": i, "trial": ti, "tracked": False, "c0_rel_t_err": np.inf, "c0_rel_r_err": np.inf,
                    "t_err": np.inf, "r_err": np.inf} for i in range(a, b)]
        for r in rws:
            r["trial"] = ti
        all_rows.extend(rws)
    trials_summary = summarize_trials(all_rows, "c0_rel", r_d=args.r_d)
    summary = {"trials": trials_summary, "RS": trials_summary["RS"], "RS_1m_5deg": trials_summary["RS_1m_5deg"],
               "RS_0.5m_5deg": trials_summary["RS_0.5m_5deg"], "map_relative": summarize_errors(all_rows, "c0_rel"),
               "n_frames": len(all_rows), "times": per_trial, **extra_summary,
               "n_query_keyframes": int(sum(1 for r in all_rows if r.get("tracked")))}
    (out / "reloc_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "reloc_rows.json").write_text(json.dumps(all_rows, default=lambda x: None))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("trials", "times")}, indent=1))


if __name__ == "__main__":
    main()
