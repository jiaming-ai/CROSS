#!/usr/bin/env python3
"""Run AMB3R-SLAM for scripts/baselines/run_amb3r_slam.py (runs in AMB3R-SLAM's own environment).

    <AMB3R_PY> amb3r_slam_driver.py <AMB3R_DIR> <manifest.json> <out>

The manifest gives the camera (K at the files' resolution, stereo baseline, depth scale, frame rate), the sensor (mono,
stereo, rgbd) and the frames (colour or left image, and the right image or the depth image of each frame).  Frames are
loaded at the model's input size by the upstream `demo` rule (518 px on the longer side, the shorter by aspect on the
patch grid); the sensor's depth source is attached (stereo: upstream StereoDepth, SGBM on the full-resolution rectified
pair; rgbd: the depth images, loaded on demand); the intrinsics are given (upstream --calib); the upstream configuration
(configs/base.yaml and the sensor's layer) and models (DA3, bf16 encoder weights) are used; torch runs on CPU_THREADS
CPU threads (8, AMB3R_CPU_THREADS; see there).  Upstream code is not modified.  Two modes:

  stream (default; out = a .npz file): AMB3R_SLAM.run on the manifest's frames (`images`, ...), one session.  With
      `save_state` (a directory) the finished map is stored there for session queries (amb3r_slam_session.save_state).
  session (out = a directory): `state` names a stored map (of the `map` frames), `query` the query's frames and
      `trials` the query frame ranges [a, b); every trial runs as a new session in that map (amb3r_slam_session.py,
      boundary changes listed there), all trials in this one process, each from the same restored map.  Writes
      out/amb3r_t<i>.npz per trial and out/trial_<i>.json (rc 0, or 1 with the error: a failed trial is a failed run).

Every accepted loop closure is logged by wrapping _verify_loop, one line per loop
`AMB3R_LOOP <probe frame> <matched frame> <ka> <kb> <kb first frame> <kb end>` (ka: the matched frame's submap, kb:
the probe's), and every verified retrieval candidate with its outcome and the probes its retrieval hit came from.
Writes per run (.npz): poses (per frame, camera-to-world, final after the pose graph), online (the front end's online
trajectory), keyframes, loops (rows: probe frame, matched frame, ka, kb, kb start, kb end, ka start, ka end),
candidates (rows: probe frame, matched frame, ka, kb, accepted, reason index, retrieval rule (0 two consecutive
probes, 1 island, -1 unknown), frame of the earliest probe behind the hit) and info (JSON: frames, resolution, K, depth
range, seconds, fps, loops, loop rejections, reasons, peak GPU memory, session summary).  In session mode frame
indices are those of the single stream (map 0..n_map-1, query frame i at n_map + i).  Python 3.9 (the upstream
environment).
"""

import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# torch's CPU threads.  Its default (one per core) makes every small CPU tensor operation slow on a busy many-core
# server: on l20-2 (192 cores, load ~3x the cores) DBoW's per-probe image conversion took 150-190 ms instead of 9 ms, so
# the session's retrieval rebuild of the ROVER map (1418 probes) took 228 s instead of 14 s per trial; the pose graph and
# the per-frame poses run on the CPU too.  Only the order of CPU floating-point reductions depends on it.
CPU_THREADS = int(os.environ.get("AMB3R_CPU_THREADS", "8"))


def model_resolution(h0, w0, width=518, patch=14):
    """Upstream datasets/demo.py: the model's width along the longer side, the other side by aspect on the patch grid."""
    long_ = width
    short = max(2 * patch, int(round(width * min(h0, w0) / max(h0, w0) / patch)) * patch)
    return (long_, short) if w0 >= h0 else (short, long_)


def load_frames(files, W, H, out=None):
    """uint8 (n, 3, H, W) RGB at the model's input size (cv2 INTER_AREA), into `out` when given."""
    import cv2
    imgs = np.empty((len(files), 3, H, W), dtype=np.uint8) if out is None else out

    def load(i):
        im = cv2.imread(files[i])
        if im is None:
            raise RuntimeError(f"cannot read {files[i]}")
        imgs[i] = cv2.resize(im[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(load, range(len(files))))
    return imgs


def lazy_depth_class(DepthSource, W, H):
    import cv2
    import torch

    class LazyDepth(DepthSource):
        """The sensor's depth images (uint16, depth_scale units per metre) at the model's input size, loaded on demand
        (as upstream ArrayDepth, which holds the whole stack).  An empty path is a frame without depth."""

        def __init__(self, paths, scale, min_depth, max_depth, cache=512):
            self.paths, self.scale = paths, float(scale)
            self.min_depth, self.max_depth = float(min_depth), float(max_depth)
            self._cache, self._cap = {}, int(cache)

        def _one(self, f):
            if f in self._cache:
                return self._cache[f]
            d = cv2.imread(self.paths[f], cv2.IMREAD_UNCHANGED) if self.paths[f] else None
            d = np.zeros((H, W), np.float32) if d is None else \
                cv2.resize(d.astype(np.float32) / self.scale, (W, H), interpolation=cv2.INTER_NEAREST)
            if self.min_depth > 0:
                d[d < self.min_depth] = 0.0
            if self.max_depth > 0:
                d[d > self.max_depth] = 0.0
            if len(self._cache) >= self._cap:
                self._cache.pop(next(iter(self._cache)))
            self._cache[f] = d
            return d

        def frame_depth(self, frames):
            out = np.zeros((len(frames), H, W), dtype=np.float32)
            for i, f in enumerate(frames):
                if 0 <= int(f) < len(self.paths):
                    out[i] = self._one(int(f))
            return torch.from_numpy(out)
    return LazyDepth


def attach_depth(pipe, m, sensor, left, right, depth, K, W, H):
    """The sensor's depth source over per-index file lists (stereo: left/right, rgbd: depth); returns the depth range."""
    from amb3r_slam.metric.depth import DepthSource, StereoDepth
    if sensor == "stereo":
        lo, hi = m["stereo_depth"]
        pipe.backend.depth_source = StereoDepth(left, right, float(K[0, 0]), float(m["baseline"]), (W, H),
                                                max_depth=float(hi), min_depth=float(lo))
        return [float(lo), float(hi)]
    if sensor == "rgbd":
        mdc = pipe.cfg.backend.metric_depth
        pipe.backend.depth_source = lazy_depth_class(DepthSource, W, H)(depth, m["depth_scale"], float(mdc.min_depth),
                                                                        float(mdc.max_depth))
        return [float(mdc.min_depth), float(mdc.max_depth)]
    return None


class LoopLog:
    """Accepted loops and every verified candidate (outcome, the probes behind its retrieval hit), by wrapping methods
    of the backend class in use and of its retrieval index; observation only."""

    REASONS = ["accepted", "submaps too close", "duplicate submap pair", "no usable windows", "windows do not overlap",
               "residual too large", "drift", "rotation drift", "other"]

    def __init__(self, cls):
        self.loops, self.cands, self.prov, self._reason = [], [], {}, None
        log = self
        verify, reject, loop_begin, loop_query = cls._verify_loop, cls._reject, cls._loop_begin, cls._loop_query

        def logged_reject(self, reason):
            log._reason = reason
            return reject(self, reason)

        def logged_verify(self, imgs_, fj, fi):
            log._reason = None
            sm = self._st.submaps
            ka0, kb0 = self._submap_of(fi, sm), self._submap_of(fj, sm)
            edge = verify(self, imgs_, fj, fi)
            rule, src = log.prov.get(int(fj), (-1, -1))
            if edge is not None:
                ka, kb = int(edge[0]), int(edge[1])
                row = [int(fj), int(fi), ka, kb, int(sm[kb].start), int(sm[kb].end), int(sm[ka].start), int(sm[ka].end)]
                log.loops.append(row)
                print("AMB3R_LOOP " + " ".join(str(v) for v in log.out_frames(row[:6], (0, 1, 4, 5))), flush=True)
                log.cands.append([int(fj), int(fi), ka, kb, 1, 0, rule, src])
            else:
                r = log._reason or "other"
                code = log.REASONS.index(r) if r in log.REASONS else len(log.REASONS) - 1
                log.cands.append([int(fj), int(fi), -1 if ka0 is None else int(ka0), -1 if kb0 is None else int(kb0),
                                  0, code, rule, src])
            return edge

        def logged_loop_begin(self):
            det = loop_begin(self)
            if det is not None and hasattr(det, "hits"):
                log.wrap_detector(det)
            return det

        def logged_loop_query(self, det, imgs_, f):
            log._probe_frame = int(f)
            return loop_query(self, det, imgs_, f)

        cls._verify_loop, cls._reject, cls._loop_begin, cls._loop_query = \
            logged_verify, logged_reject, logged_loop_begin, logged_loop_query
        self.stride = 5
        self.q0 = self.n_map = None
        self._probe_frame = None

    def wrap_detector(self, det):
        """Record, for a probe whose DBoW lookup returned a candidate, the rule that returned it and the frame of the
        earliest probe behind it (two consecutive probes: both; island: the group's members)."""
        detect = det.detect
        log = self

        def logged_detect(img, min_gap):
            n, nh = det.n, len(det.hits)
            hit = detect(img, min_gap)
            if hit is not None and log._probe_frame is not None:
                if len(det.hits) > nh and det.hits[-1][0] == n:
                    rule, src = 0, [h[0] for h in det.hits[-det.num_repeat:]]
                else:
                    best = None
                    for _, jc, _s in det.recent:
                        grp = [r for r in det.recent if abs(r[1] - jc) <= det.island_radius]
                        if len(grp) >= det.island_min and (best is None or len(grp) > len(best) or (
                                len(grp) == len(best) and sum(g[2] for g in grp) > sum(b[2] for b in best))):
                            best = grp
                    rule, src = 1, [r[0] for r in (best or [])] or [n]
                # probe index -> frame: frame = probe_every * index (the session keeps this, amb3r_slam_session.py)
                log.prov[log._probe_frame] = (rule, int(min(src)) * log.stride)
            return hit
        det.detect = logged_detect

    def reset(self):
        self.loops, self.cands, self.prov = [], [], {}

    def out_frames(self, row, cols):
        """Session: stream indices q0 + i -> the single stream's n_map + i (map indices unchanged)."""
        row = list(row)
        if self.q0 is not None:
            for c in cols:
                if row[c] >= self.q0:
                    row[c] = row[c] - self.q0 + self.n_map
        return row

    def arrays(self):
        loops = [self.out_frames(r, (0, 1, 4, 5, 6, 7)) for r in self.loops]
        cands = [self.out_frames(r, (0, 1, 7)) for r in self.cands]
        return (np.asarray(loops, dtype=np.int64).reshape(-1, 8), np.asarray(cands, dtype=np.int64).reshape(-1, 8))


def setup(amb3r_dir, m):
    """Model, pipeline (upstream configuration for the sensor) and the model's input size / intrinsics."""
    import cv2
    import torch
    from amb3r_slam.model import load_model
    from amb3r_slam.pipeline import AMB3R_SLAM
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(2)
    torch.set_num_threads(CPU_THREADS)
    first = (m.get("map") or m)["images"][0]
    h0, w0 = cv2.imread(first).shape[:2]
    W, H = model_resolution(h0, w0)
    K = np.asarray(m["K"], dtype=np.float64)
    Km = K.copy()
    Km[0] *= W / float(m["width"])
    Km[1] *= H / float(m["height"])
    model = load_model("da3", None, "cuda", fp32=False).eval()
    pipe = AMB3R_SLAM(model, modality=m["sensor"], fps=float(m.get("fps", 10.0)), device="cuda")
    pipe.reset(calib_K=torch.from_numpy(Km).float())
    return pipe, K, Km, W, H, (w0, h0)


def amb3r_commit(amb3r_dir):
    try:
        import subprocess
        return subprocess.run(["git", "-C", amb3r_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def run_stream(amb3r_dir, m, out_path):
    import torch
    from amb3r_slam.datasets.common import _LazyBatch, _LazyFrames
    pipe, K, Km, W, H, src = setup(amb3r_dir, m)
    files, sensor = m["images"], m["sensor"]
    n = len(files)
    log = LoopLog(type(pipe.backend))
    log.stride = int(pipe.cfg.retrieval.probe_every)
    t_load = time.time()
    imgs = load_frames(files, W, H)
    t_load = time.time() - t_load
    depth_range = attach_depth(pipe, m, sensor, files, m.get("right"), m.get("depth"), K, W, H)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res = pipe.run(_LazyBatch(_LazyFrames(imgs)), verbose=bool(m.get("verbose")))
    dt = time.time() - t0
    poses = res.poses[:n].double().numpy()
    online = res.frontend_poses[:n].double().numpy() if res.frontend_poses is not None else np.zeros((0, 4, 4))
    st = pipe.stats
    info = {"frames": n, "resolution": [W, H], "source_size": list(src), "K_model": Km.tolist(), "sensor": sensor,
            "depth_range": depth_range, "seconds": dt, "load_seconds": t_load, "fps": n / max(dt, 1e-9),
            "loops": int(st.get("n_loops", 0)), "loop_reject_reasons": st.get("loop_reject_reasons", {}),
            "keyframes": len(res.keyframes), "submaps": len(res.submaps),
            "metric_submaps": int(sum(1 for sm in res.submaps if getattr(sm, "metric", False))),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_gpu_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "candidate_reasons": LoopLog.REASONS, "protocol": "stream",
            "config": {"size": int(pipe.cfg.backend.size), "step": int(pipe.cfg.backend.step),
                       "frame_stride": int(pipe.cfg.backend.frame_stride), "retrieval": str(pipe.cfg.retrieval.method)}}
    if m.get("save_state"):
        import amb3r_slam_session as ses
        t1 = time.time()
        sinfo = ses.save_state(pipe, res, m["save_state"], n, dict(resolution=[W, H], K_model=Km.tolist(), sensor=sensor,
                                                                   amb3r_commit=amb3r_commit(amb3r_dir)))
        info["state"] = {"dir": m["save_state"], "submaps": sinfo["n_submaps"], "probes": sinfo["n_probes"],
                         "seconds": time.time() - t1}
    loops, cands = log.arrays()
    np.savez_compressed(out_path, poses=poses, online=online, keyframes=np.asarray(res.keyframes, dtype=np.int64),
                        loops=loops, candidates=cands, info=json.dumps(info))
    print("AMB3R_INFO " + json.dumps(info), flush=True)


def run_session(amb3r_dir, m, out_dir):
    """Every trial of the manifest as a new session in the stored map (amb3r_slam_session.py)."""
    import torch
    import amb3r_slam_session as ses
    from amb3r_slam.datasets.common import _LazyFrames
    os.makedirs(out_dir, exist_ok=True)
    pipe, K, Km, W, H, src = setup(amb3r_dir, m)
    sensor = m["sensor"]
    base = type(pipe.backend)
    pipe.backend.__class__ = ses.session_backend(base)
    be = pipe.backend
    log = LoopLog(type(be))
    log.stride = int(pipe.cfg.retrieval.probe_every)
    t0 = time.time()
    ms = ses.MapState(m["state"], "cuda")
    si = ms.info
    problems = []
    if si["config"] != ses.cfg_dict(pipe.cfg):
        problems.append("configuration")
    if si["resolution"] != [W, H] or not np.allclose(si["K_model"], Km, atol=1e-6) or si["sensor"] != sensor:
        problems.append("camera / sensor")
    if si["n_map"] != len(m["map"]["images"]):
        problems.append(f"{si['n_map']} map frames stored, {len(m['map']['images'])} given")
    if problems:
        raise ValueError(f"the stored map {m['state']} does not match this run: " + ", ".join(problems))
    # the stored submaps and their poses must give the stored frame poses (bit-exact on the GPU that built the map; the
    # bound, relative to the map's extent, allows float32 rounding of another GPU type)
    pose_check = ms.check_poses(be)
    extent = max(1.0, float(np.ptp(ms.poses[:, :3, 3], axis=0).max()))
    if pose_check > 1e-5 * extent:
        raise ValueError(f"the stored map does not reproduce its poses (max difference {pose_check:.2e}, extent {extent:.1f})")
    n_map = ms.n_map
    q0 = ses.query_start(pipe.cfg, ms.n_probes)
    trials = [(int(a), int(b)) for a, b in m["trials"]]
    longest = max(b - a for a, b in trials)
    buf = np.zeros((q0 + longest, 3, H, W), dtype=np.uint8)
    load_frames(m["map"]["images"], W, H, out=buf)
    qfiles = m["query"]["images"]
    print(f"AMB3R_SESSION map: {len(ms.submaps)} submaps, {n_map} frames, {ms.n_probes} probes, loops "
          f"{len(ms.loops)}; query from stream index {q0}; {len(trials)} trials; restored in {time.time() - t0:.1f} s",
          flush=True)
    log.q0, log.n_map = q0, n_map
    gap_files = [""] * (q0 - n_map)
    for ti, (a, b) in enumerate(trials):
        n_t = b - a
        status = {"trial": ti, "start": a, "end": b, "rc": 0}
        t_trial = time.time()
        try:
            log.reset()
            load_frames(qfiles[a:b], W, H, out=buf[q0:q0 + n_t])
            imgs = _LazyFrames(buf[:q0 + n_t])
            lists = {}
            for k in ("right", "depth"):
                if k in m["map"]:
                    lists[k] = list(m["map"][k]) + gap_files + list(m["query"][k][a:b])
            left = list(m["map"]["images"]) + gap_files + list(qfiles[a:b])
            depth_range = attach_depth(pipe, m, sensor, left, lists.get("right"), lists.get("depth"), K, W, H)
            torch.cuda.reset_peak_memory_stats()
            fe = pipe.frontend()
            t1 = time.time()
            with torch.no_grad():                    # as upstream's pipeline.run
                be.begin_session(imgs, fe, ms, verbose=bool(m.get("verbose")))
                t_restore = time.time() - t1
                for f in range(q0, q0 + n_t):
                    pose = fe.track(imgs, f)
                    be.add_frame(f, pose, fe.last_conf)
                Pq, Oq, summ = be.finish_session()
            dt = time.time() - t1
            poses = np.concatenate([ms.poses, Pq[:n_t]], 0)
            online = np.concatenate([ms.online, Oq[:n_t]], 0)
            st = be.stats
            loops, cands = log.arrays()
            info = {"frames": n_map + n_t, "query_frames": n_t, "resolution": [W, H], "source_size": list(src),
                    "K_model": Km.tolist(), "sensor": sensor, "depth_range": depth_range, "seconds": dt,
                    "restore_seconds": t_restore, "fps": n_t / max(dt, 1e-9), "loops": int(st.get("n_loops", 0)),
                    "loop_reject_reasons": st.get("loop_reject_reasons", {}), "candidate_reasons": LoopLog.REASONS,
                    "submaps": len(ms.submaps) + summ["query_submaps"], "protocol": "session",
                    "session": {**be.session_info, **summ, "state": m["state"], "map_pose_check": pose_check},
                    "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_gpu_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                    "config": {"size": int(pipe.cfg.backend.size), "step": int(pipe.cfg.backend.step),
                               "frame_stride": int(pipe.cfg.backend.frame_stride),
                               "retrieval": str(pipe.cfg.retrieval.method)}}
            np.savez_compressed(os.path.join(out_dir, f"amb3r_t{ti}.npz"), poses=poses, online=online,
                                keyframes=np.zeros(0, dtype=np.int64), loops=loops, candidates=cands,
                                info=json.dumps(info))
            status.update(seconds=dt, loops=info["loops"], map_loops=summ["map_loops"], attach=summ["attach"])
            print(f"AMB3R_TRIAL {ti} [{a},{b}): {dt:.1f} s ({t_restore:.1f} s restore), query submaps "
                  f"{summ['query_submaps']}, loops {info['loops']} ({summ['map_loops']} to the map), attach "
                  f"{summ['attach']}, rejects {info['loop_reject_reasons']}", flush=True)
        except Exception as e:             # noqa: BLE001  a failed trial is a failed run (rc 1), not missing poses
            traceback.print_exc()
            status.update(rc=1, error=repr(e))
        status["wall_s"] = time.time() - t_trial
        with open(os.path.join(out_dir, f"trial_{ti}.json"), "w") as f:
            json.dump(status, f)
        be._st = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def main():
    amb3r_dir, manifest, out = sys.argv[1:4]
    sys.path.insert(0, amb3r_dir)
    os.chdir(amb3r_dir)
    m = json.loads(open(manifest).read())
    if m.get("mode", "stream") == "session":
        run_session(amb3r_dir, m, out)
    else:
        run_stream(amb3r_dir, m, out)


if __name__ == "__main__":
    main()
