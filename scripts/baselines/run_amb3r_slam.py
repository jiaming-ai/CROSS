#!/usr/bin/env python3
"""Run AMB3R-SLAM (monocular, stereo or RGB-D) on a map session and a query and evaluate the query traversal.

AMB3R-SLAM (Wang & Agapito 2026, https://github.com/HengyiWang/amb3r-slam) keeps no map between runs.  Two protocols:

  --protocol session (default since 2026-11-27; the saved-map, fresh-session protocol; amb3r_slam_session.py): the
      map-only run (--map-only) runs the map session as upstream runs a sequence and stores the finished map next to
      its result (<out>/state: submaps, their optimised poses, the frames' poses, the retrieval probes); every query
      (T2) or trial (T3) is then a new session in that restored map (--map-dir: the map run's folder), all trials of a
      query in one process, each from the same restored map.  The query is a new chain (own front end, warm-up and
      submaps, no edge to the map's last submap, long-context windows inside the query), retrieval starts from the
      map's probes only (no hit history or suppression carried over; map and query probes are not neighbours in time),
      a loop between the query and the map is verified geometrically but not by the gates that measure along a chain
      between its ends, the first such loop sets the query chain's frame, and the query's pose graph is optimised with
      the map held fixed.  The map of every trial is the map-only run's map.
  --protocol stream (the original protocol, of the 2026-10 results): the map traversal and the query traversal (or one
      trial) are concatenated into one stream, as in the stream protocols of VGGT-SLAM 2.0 (run_vggt_slam.py) and
      MASt3R-SLAM.  This glues the query to the end of the map session: its 96-frame submaps reconstruct the first query
      frames together with the map's last frames, retrieval passes map-tail matches to the first query probes, the drift
      gates measure through the jump and query links bend the map (outputs/2026-11-25_vggt_slam_discrepancy/REPORT.md
      section 11).

It gives every frame a pose: the final poses after its pose graph (frames between its reconstructed views
interpolated).  Query frames count as localized only from the first query frame that an accepted loop closure links to
a map frame (reloc_metrics.first_map_link): amb3r_slam_driver.py logs every accepted loop (probe frame, matched frame,
the probe's submap); a loop from a query probe to a map frame links the probe's submap, whose frames are estimated
together, from its first query frame on (as for VGGT-SLAM 2.0), so the frames of that submap before the probe count
too (home1-5 T2: a probe at query frame 180 links from frame 128); AMB3R-SLAM reports every pose only at the end of a
run, after its pose graph, so these are poses it reports in the map.  Before the link the query poses only continue the
map's trajectory across the jump (stream) or lie in the query's own frame (session).  Both protocols report poses in
the single stream's layout (map frames, then query frame i at n_map + i), so links and scoring are read the same way.
A run that crashes, times out or returns a non-finite pose is a failed run (rc != 0), never a run with missing poses:
none of its poses is scored (a failed trial's rows are failed rows, not tracked with infinite errors; a failed map-only
run writes no map poses), its driver output is kept for diagnosis, and benchmark/run.py records the query as failed
(times[].rc != 0), also when it re-scores stored results (--reeval).
Monocular: the map part is aligned to ground truth with Sim(3) and the same transform evaluates the query part; stereo /
RGB-D (metric scale from the sensor's depth): SE(3).  All poses are expressed in the ground-truth frame before
evaluation so that the map-relative errors are in metres (see sim3_to_gt).

    python scripts/baselines/run_amb3r_slam.py --map <seq> --query <seq> --out <dir> --sensor mono|stereo|rgbd \
        [--map-only] [--protocol stream|session] [--map-dir DIR] [--trial-len N] [--trial-stride S] [--max-trials K] \
        [--r-d R] [--timeout SEC]

One setting for every run: the upstream configuration (configs/base.yaml + the sensor's layer), DA3 models
(DA3NESTED-GIANT-LARGE-1.1 back end, DA3-SMALL front end), bf16 encoder weights, DBoW2 loop retrieval, input 518 px on
the longer side, the sequence's intrinsics (upstream --calib), the sequence's frame rate.  Mono: the colour images
(rgb/) or the left images.  Stereo: the rectified pair, depth by SGBM on the full-resolution pair (upstream
StereoDepth) with the sequence's baseline, depth from 0.3 m (the configuration's RGB-D minimum) without a far limit
(upstream's stereo default), the same on every dataset.  Upstream's default minimum is 3 m, set for KITTI (the only
stereo data it evaluates), where SGBM measures nothing closer anyway (fx * baseline / 128 disparities = 2.96 m): there
the setting is upstream's.  On the T265 pairs (6.4 cm) a 3 m minimum leaves too little depth to measure a scale
(OpenLORIS home1-1: 5 of 47 submaps metric, ATE 0.84 m, against 43 of 47 and 0.24 m with 0.3-5 m).  RGB-D: the depth
images (uint16, calib.json depth_scale or 1000 per metre) within the configuration's 0.3-5 m.
--map-only writes map_poses.txt (idx state t00..t33, camera-to-world, state 2) and map_time.json (and, with --protocol
session, the stored map in <out>/state).  Every run keeps the driver's output (each frame's final and online pose, the
accepted loops, every verified loop candidate) as amb3r_map.npz / amb3r_t<trial>.npz, so the runs can be re-scored
without running the system.
Environment: AMB3R_PY (its python), AMB3R_DIR (its repository), AMB3R_CPU_THREADS (torch's CPU threads in the driver,
default 8); install with scripts/baselines/install_amb3r_slam.sh.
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

ROOT = Path(__file__).resolve().parents[2]
AMB3R_DIR = Path(os.environ.get("AMB3R_DIR", ROOT / "third_party/amb3r_slam/amb3r-slam"))
PY = Path(os.environ.get("AMB3R_PY", ROOT / "third_party/amb3r_slam/env/bin/python"))
DRIVER = Path(__file__).resolve().parent / "amb3r_slam_driver.py"
sys.path.insert(0, str(ROOT / "scripts/baselines"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_traj import evaluate, umeyama  # noqa: E402
from reloc_metrics import build_trials, first_map_link, summarize_errors, summarize_trials  # noqa: E402

STEREO_DEPTH = (0.3, 0.0)          # (min, max) m of the stereo depth source; 0 = no limit (see the docstring)


def image_dir(seq: Path) -> Path:
    return seq / ("rgb" if (seq / "rgb").is_dir() else "left")


def right_dir(seq: Path) -> Path:
    if (seq / "right").is_dir():
        return seq / "right"
    calib = json.loads((seq / "calib.json").read_text())
    dirs = calib.get("right_dirs") or {}
    if not dirs:
        raise FileNotFoundError(f"{seq}: no right/ folder and no right_dirs in calib.json for the stereo setup")
    b = calib.get("baseline")
    key = f"{float(b):.2f}" if b is not None and f"{float(b):.2f}" in dirs else next(iter(dirs))
    return seq / dirs[key]


def stream_part(seq: Path, sensor: str, a=0, b=None):
    """The frames [a, b) of a sequence folder for the sensor: image paths, right / depth paths, camera."""
    calib = json.loads((seq / "calib.json").read_text())
    imgs = sorted(image_dir(seq).glob("*.png"))[a:b]
    part = {"images": [str(p) for p in imgs], "K": calib["K"], "width": calib["width"], "height": calib["height"],
            "fps": calib.get("fps", 10.0)}
    if sensor == "stereo":
        rd = right_dir(seq)
        part["right"] = [str(rd / p.name) for p in imgs]
        part["baseline"] = float(calib.get("baseline", np.asarray(calib["T_right_in_left"])[0, 3]))
    elif sensor == "rgbd":
        part["depth"] = [str(seq / "depth" / p.name) for p in imgs]
        part["depth_scale"] = float(calib.get("depth_scale", 1000.0))
    # A missing image, right image or depth map would otherwise reach the driver as an unreadable frame and run the
    # stereo or RGB-D setup without its metric input: fail before any run starts.
    if not imgs:
        raise FileNotFoundError(f"{seq}: no images in {image_dir(seq)} for frames [{a}, {b})")
    for k in ("right", "depth"):
        missing = [f for f in part.get(k, []) if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(f"{seq}: {len(missing)} of {len(part[k])} {k} files missing for the {sensor} setup, "
                                    f"e.g. {missing[0]}")
    return part


def concat(parts):
    """One stream of several parts of the same camera (map, then query)."""
    out = dict(parts[0])
    for p in parts[1:]:
        if not np.allclose(np.asarray(p["K"]), np.asarray(out["K"]), atol=1e-3) or \
                (p["width"], p["height"]) != (out["width"], out["height"]):
            print(f"warning: the query camera differs from the map's ({p['K']} vs {out['K']}); the map's is used",
                  flush=True)
        for k in ("images", "right", "depth"):
            if k in out:
                out[k] = list(out[k]) + list(p[k])
    return out


def stereo_range(stream, args):
    """(min, max) depth (m) of the stereo depth source: STEREO_DEPTH, or --stereo-depth MIN MAX (experiments)."""
    return [float(v) for v in (args.stereo_depth or STEREO_DEPTH)]


NONFINITE_RC = 3                   # a run that returned a non-finite or improper pose: a failed run


def run_driver(manifest: dict, man: Path, out: Path, log: Path, timeout: float):
    """Run amb3r_slam_driver.py on a manifest (written to `man`, output `out`); returns (rc, seconds).  The whole
    process group is killed on timeout (no GPU memory left behind)."""
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(manifest))
    cmd = [str(PY), str(DRIVER), str(AMB3R_DIR), str(man), str(out)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"))
    t0 = time.time()
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, cwd=str(AMB3R_DIR), stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                env=env)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = -9
            f.write("\nTIMEOUT\n")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return rc, time.time() - t0


def read_run(npz: Path, rc: int, keep: Path):
    """The driver's output of one run: (rc, info, poses {stream index: 4x4}, loops (k, 8)).  Every frame has a pose; a
    non-finite pose or a non-rotation (the pose graph or the model diverged) makes the run a failure (rc 3).  A failed
    run (rc != 0) returns no poses and no loops, so that no part of it can be scored as a run with missing poses; its
    info says why (nonfinite_frames).  The output is kept as `keep` (also of a run with a non-finite pose, for
    diagnosis), so the run can be re-scored."""
    none = np.zeros((0, 8), dtype=np.int64)
    if rc != 0 or not npz.is_file():
        return (rc if rc != 0 else 1), None, {}, none
    z = np.load(npz)
    info = json.loads(str(z["info"]))
    P = z["poses"]
    ok = np.all(np.isfinite(P.reshape(len(P), -1)), axis=1)
    ok[ok] &= np.abs(np.linalg.det(P[ok, :3, :3]) - 1) < 1e-2
    loops = z["loops"]
    shutil.move(str(npz), str(keep))
    if not ok.all():
        bad = np.flatnonzero(~ok)
        info["nonfinite_frames"] = [int(bad[0]), int(bad[-1]), int(len(bad))]
        print(f"run {keep.name}: {len(bad)} non-finite or improper poses (frames {bad[0]}..{bad[-1]}): failed run",
              flush=True)
        return NONFINITE_RC, info, {}, none
    return 0, info, {i: P[i] for i in range(len(P))}, loops


def run_stream(stream, sensor, workdir: Path, log: Path, args, keep: Path, save_state: Path = None):
    """Run AMB3R-SLAM on one stream; returns (rc, seconds, info, poses {stream index: 4x4}, loops (k, 8)).  The driver's
    output (every frame's final and online pose, the loops) is kept as `keep`, so the run can be re-scored.  With
    save_state the finished map is stored there (--protocol session)."""
    npz = workdir / "amb3r_out.npz"
    npz.unlink(missing_ok=True)
    m = dict(stream, sensor=sensor, stereo_depth=stereo_range(stream, args))
    if save_state is not None:
        m["save_state"] = str(save_state)
    rc, dt = run_driver(m, workdir / "manifest.json", npz, log, args.timeout)
    rc, info, poses, loops = read_run(npz, rc, keep)
    return rc, dt, info, poses, loops


def run_session(lm, qpart, trials, sensor, state: Path, workdir: Path, log: Path, args, out: Path):
    """Every trial [a, b) of the query as a new session in the stored map (one driver process for all trials); yields
    (trial index, rc, seconds, info, poses {stream index: 4x4}, loops) per trial, poses in the single stream's layout."""
    if not np.allclose(np.asarray(qpart["K"]), np.asarray(lm["K"]), atol=1e-3) or \
            (qpart["width"], qpart["height"]) != (lm["width"], lm["height"]):
        print(f"warning: the query camera differs from the map's ({qpart['K']} vs {lm['K']}); the map's is used", flush=True)
    keys = [k for k in ("images", "right", "depth") if k in lm]
    m = {k: v for k, v in lm.items() if k not in keys}
    m.update(mode="session", sensor=sensor, stereo_depth=stereo_range(lm, args), state=str(state),
             map={k: lm[k] for k in keys}, query={k: qpart[k] for k in keys}, trials=[[int(a), int(b)] for a, b in trials])
    shutil.rmtree(workdir, ignore_errors=True)
    rc, dt = run_driver(m, workdir / "manifest.json", workdir, log, args.timeout * max(1, len(trials)))
    for ti in range(len(trials)):
        st_file = workdir / f"trial_{ti}.json"
        status = json.loads(st_file.read_text()) if st_file.is_file() else {"rc": rc if rc != 0 else 1}
        trc, info, poses, loops = read_run(workdir / f"amb3r_t{ti}.npz", int(status.get("rc", 1)), out / f"amb3r_t{ti}.npz")
        if info is not None:
            info["trial_wall_s"] = status.get("wall_s")
        yield ti, trc, float(status.get("wall_s", dt)), info, poses, loops


def align_to_gt(poses, gt_map, n_map, sim3: bool):
    """Express all poses in the ground-truth frame through the alignment of the map part, Sim(3) (monocular) or SE(3)
    (evaluate() then finds an identity alignment).  Needed because eval_traj.evaluate() applies its alignment only to
    the absolute errors: the map-relative errors (c0_rel_*) compose the raw estimates with metric ground-truth offsets,
    which for an arbitrary-scale monocular trajectory mixes units.  After this step they are in metres."""
    ids = [i for i in sorted(poses) if i < min(n_map, len(gt_map))]
    if len(ids) < 3:
        return poses, None
    s, R, t = umeyama(np.array([poses[i][:3, 3] for i in ids]), np.array([gt_map[i][:3, 3] for i in ids]),
                      with_scale=sim3)
    out = {}
    for i, T in poses.items():
        A = np.eye(4)
        A[:3, :3] = R @ T[:3, :3]
        A[:3, 3] = s * R @ T[:3, 3] + t
        out[i] = A
    return out, float(s)


def map_link(loops, n_map):
    """First query stream index linked to the map by an accepted loop closure from a query probe frame to a map frame:
    the probe's submap (its frames estimated together), from its first query frame on.  None without such a loop."""
    return first_map_link([(max(int(r[4]), n_map), int(r[1])) for r in loops if r[0] >= n_map and r[1] < n_map], n_map)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sensor", choices=["mono", "stereo", "rgbd"], default="mono")
    ap.add_argument("--stereo-depth", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                    help="stereo depth range in m (0 = no limit) instead of STEREO_DEPTH (experiments only)")
    ap.add_argument("--map-only", action="store_true", help="run on the map sequence alone (single-session accuracy)")
    ap.add_argument("--protocol", choices=["stream", "session"], default="session",
                    help="session (default): the map-only run stores the map, every query or trial is a new session in it "
                         "(amb3r_slam_session.py); stream: map session and query in one image stream")
    ap.add_argument("--map-dir", default=None, help="--protocol session: folder of the map-only run (its state/ is restored)")
    ap.add_argument("--trial-len", type=int, default=0)
    ap.add_argument("--trial-stride", type=int, default=None)
    ap.add_argument("--max-trials", type=int, default=0, help="evaluate at most this many evenly spaced trials (0: all)")
    ap.add_argument("--r-d", type=float, default=2.0)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per run (per trial) before it is killed")
    ap.add_argument("--sim3", action="store_true", help="ignored: monocular is evaluated with Sim(3), metric with SE(3)")
    args = ap.parse_args()
    m, q = Path(args.map).resolve(), Path(args.query).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    session = args.protocol == "session"
    if session and not args.map_only and not args.map_dir:
        sys.exit("--protocol session needs --map-dir (the folder of the map-only run)")
    sim3 = args.sensor == "mono"
    (out / "args.json").write_text(json.dumps({**vars(args), "amb3r_dir": str(AMB3R_DIR), "python": str(PY),
                                               "stereo_depth": stereo_range(stream_part(m, args.sensor), args)
                                               if args.sensor == "stereo" else None,
                                               "calib": True, "model": "da3", "retrieval": "dbow"}, indent=1))
    lm = stream_part(m, args.sensor)
    n_map = len(lm["images"])
    gt_map = np.loadtxt(m / "poses_left.txt").reshape(-1, 4, 4)

    if args.map_only:
        state = out / "state" if session else None
        if state is not None:
            shutil.rmtree(state, ignore_errors=True)
        rc, dt, info, poses, loops = run_stream(lm, args.sensor, out / "work_map", out / "amb3r_map.log", args,
                                                out / "amb3r_map.npz", save_state=state)
        if rc == 0 and state is not None and not (state / "state.json").is_file():
            rc = 1                                     # a map without its stored state cannot serve the session queries
        if rc != 0:                                    # a failed run: no map poses (T1 scores no part of it)
            poses = {}
        with open(out / "map_poses.txt", "w") as f:
            for i in sorted(poses):
                if i < n_map:
                    f.write(f"{i} 2 " + " ".join(f"{v:.9f}" for v in poses[i].reshape(-1)) + "\n")
        rec = {"rc": rc, "seconds": dt, "n_frames": n_map, "n_poses": len(poses), "loops": int(len(loops)),
               "amb3r": info, "peak_gpu_gb": (info or {}).get("peak_gpu_gb"), "protocol": args.protocol}
        ids = [i for i in sorted(poses) if i < len(gt_map)]
        if len(ids) >= 3:
            src = np.array([poses[i][:3, 3] for i in ids])
            dst = np.array([gt_map[i][:3, 3] for i in ids])
            s, R, t = umeyama(src, dst, with_scale=sim3)
            rec["map_ate_rmse_" + ("sim3" if sim3 else "se3")] = float(np.sqrt(np.mean(np.sum((s * (R @ src.T).T + t - dst) ** 2, 1))))
            rec["sim3_scale"] = s
        (out / "map_time.json").write_text(json.dumps(rec))
        shutil.rmtree(out / "work_map", ignore_errors=True)
        print(json.dumps(rec, indent=1))
        if rc != 0 and session:                        # run.py then records the map as failed (MAP_DONE rc != 0): the
            sys.exit(f"map run failed (rc {rc})")      # session queries need its state; stream queries re-run the map
        return

    lq_all = sorted(image_dir(q).glob("*.png"))
    gt_query = np.loadtxt(q / "poses_left.txt").reshape(-1, 4, 4)
    trials = build_trials(len(lq_all), args.trial_len, args.trial_stride)
    if args.max_trials and len(trials) > args.max_trials:
        trials = [trials[i] for i in np.linspace(0, len(trials) - 1, args.max_trials).round().astype(int)]

    def stream_runs():
        """(trial, rc, seconds, info, poses, loops) per trial: one stream per trial (map traversal, then the trial)."""
        for ti, (a, b) in enumerate(trials):
            stream = concat([lm, stream_part(q, args.sensor, a, b)])
            res = run_stream(stream, args.sensor, out / f"work_t{ti}", out / f"amb3r_t{ti}.log", args,
                             out / f"amb3r_t{ti}.npz")
            shutil.rmtree(out / f"work_t{ti}", ignore_errors=True)
            yield (ti,) + res

    if session:
        state = Path(args.map_dir).resolve() / "state"
        if not (state / "state.json").is_file():
            sys.exit(f"--protocol session: no stored map in {state} (run --map-only --protocol session first)")
        if json.loads((state / "state.json").read_text()).get("n_map") != n_map:
            sys.exit(f"--protocol session: the stored map in {state} is not of {m}")
        runs = run_session(lm, stream_part(q, args.sensor), trials, args.sensor, state, out / "work_session",
                           out / "amb3r_session.log", args, out)
    else:
        runs = stream_runs()
    all_rows, per_trial_time = [], []
    for ti, rc, dt, info, poses, loops in runs:
        a, b = trials[ti]
        per_trial_time.append({"trial": ti, "rc": rc, "seconds": dt, "start": a, "end": b, "n_poses": len(poses),
                               "peak_gpu_gb": (info or {}).get("peak_gpu_gb"), "fps": (info or {}).get("fps"),
                               "loops": int(len(loops)), "protocol": args.protocol})
        if session and info is not None:
            per_trial_time[-1]["session"] = {k: info.get("session", {}).get(k) for k in
                                             ("attach", "map_loops", "query_submaps", "retrieval_rebuild_s")}
        if info is not None and info.get("nonfinite_frames"):
            per_trial_time[-1]["nonfinite_frames"] = info["nonfinite_frames"]
        per_trial_time[-1].update(map_link=None, map_loops=0)
        rws = None
        if rc == 0:              # a failed run (crash, timeout, non-finite pose): none of its poses is scored
            poses, scale = align_to_gt(poses, gt_map, n_map, sim3)
            # query frames count as localized only from the first query submap linked to a map frame by an accepted
            # loop closure; before that their poses only continue the map's trajectory across the jump between the
            # traversals (stream) or lie in the query's own frame (session)
            link = map_link(loops, n_map)
            per_trial_time[-1]["map_link"] = None if link is None else int(link) - n_map + a
            per_trial_time[-1]["map_loops"] = int(sum(1 for r in loops if r[0] >= n_map and r[1] < n_map))
            map_poses = {i: (2, T) for i, T in poses.items() if i < n_map}
            query_poses = {i - n_map + a: (2 if link is not None and i >= link else 1, T) for i, T in poses.items()
                           if i >= n_map}
            rws, summ = evaluate(map_poses, query_poses, gt_map, gt_query, sim3=sim3, frame_range=(a, b))
        if rws is None:
            rws = [{"frame": i, "trial": ti, "tracked": False, "c0_rel_t_err": np.inf, "c0_rel_r_err": np.inf,
                    "t_err": np.inf, "r_err": np.inf} for i in range(a, b)]
            if rc != 0:
                print(f"trial {ti} [{a},{b}): rc={rc} {dt:.0f}s: failed run, no pose scored", flush=True)
        else:
            per_trial_time[-1].update({"map_ate_rmse": summ["map_ate_rmse"], "scale": scale,
                                       "n_map_tracked": summ["n_map_tracked"]})
            print(f"trial {ti} [{a},{b}): rc={rc} {dt:.0f}s map_ate_rmse={summ['map_ate_rmse']:.3f} "
                  f"query poses={len(query_poses)} link={per_trial_time[-1]['map_link']}", flush=True)
        for r in rws:
            r["trial"] = ti
        all_rows.extend(rws)
    if session:
        shutil.rmtree(out / "work_session", ignore_errors=True)
    trials_summary = summarize_trials(all_rows, "c0_rel", r_d=args.r_d)
    summary = {"trials": trials_summary, "RS": trials_summary["RS"], "RS_1m_5deg": trials_summary["RS_1m_5deg"],
               "RS_0.5m_5deg": trials_summary["RS_0.5m_5deg"], "map_relative": summarize_errors(all_rows, "c0_rel"),
               "n_frames": len(all_rows), "times": per_trial_time, "protocol": args.protocol,
               "n_query_keyframes": int(sum(1 for r in all_rows if r.get("tracked")))}
    (out / "reloc_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "reloc_rows.json").write_text(json.dumps(all_rows, default=lambda x: None))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("trials", "times")}, indent=1))


if __name__ == "__main__":
    main()
