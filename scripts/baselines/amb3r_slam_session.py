"""AMB3R-SLAM with a stored map: the query is a new session (runs inside AMB3R-SLAM's environment; used by
amb3r_slam_driver.py for run_amb3r_slam.py --protocol session).

AMB3R-SLAM cannot save or load a map, and replaying the map session with the query appended as one image stream glues
the query to the end of the map (outputs/2026-11-25_vggt_slam_discrepancy/REPORT.md section 11): its 96-frame submaps
(step 32) reconstruct the first query frames together with the map's last frames in one DA3 pass, adjacent and span
edges without a residual gate tie the query to the map's end, DBoW's two-consecutive-probe rule and island history hand
map-tail matches to the first query probes (false links), the drift gates measure along the chain through the jump and
reject query-to-map candidates, query links bend the map, and the map is re-processed (differently) for every trial.

Here the map-only run (upstream's pipeline.run, unchanged, ending with finish(): tail submap, last long-context
windows, pending loops, final pose graph) stores the map: every submap (span, reconstructed frames, local poses, the
subsampled points and confidences that alignment and loop verification read, metric flag), the submaps' optimised
Sim(3) poses, the frames' final and online poses, and the number of retrieval probes (save_state).  A query or trial
then runs in a new process as a new session in that map (SessionBackend), with upstream's code for everything except
these boundary changes:

  1. The map is finished before the query starts (it is the map-only run's map, restored).
  2. The query is a new chain.  Its frames keep stream indices above the map's (q0 + i, below), its front end is new
     (first frame at identity), its warm-up, submap windows, keyframe groups (best frame per group of frame_stride) and
     probes are counted from its first frame, so no submap holds map frames; its first submap starts at identity (its own
     gauge, upstream's first submap), with no adjacent or span edge to the map's last submap; long-context windows span
     query submaps only.
  3. Retrieval starts from the map's probes and nothing else: the DBoW index is rebuilt by re-inserting the map's probe
     images (deterministic ORB + bag of words), the suppression lists and the recent-hit / island history are empty, so
     no map probe can hand a match to a query probe.  The map's and the query's probes are not neighbours in time: G
     empty entries (no features, never retrieved) separate them in the index, G = max(retrieval.nms, min_frame_gap /
     probe_every) = the index's own temporal exclusion radius (dpretrieval drops matches within nms probes, the
     detector within min_frame_gap frames), so a query probe may match any map probe, also the map's last ones.  Query
     frame q0 + i is probe-aligned: q0 = probe_every * (map probes + G), so upstream's probe -> frame rule holds.
  4. A loop between the query and the map is verified by upstream's geometric test (joint DA3 pass over a map window and
     a query window, overlap and per-end residual gates, anchor search) but not by the rules that assume a chain path
     between its ends (none exists): the adjacency rule (submaps less than max_pair_span + 1 apart) and the two drift
     gates.  Loops inside the query keep every gate.
  5. The pose graph (upstream optimises it once, at finish) is the query's own graph (its adjacent, span, long-context
     edges and loops) plus its loops to the map, with the map's submaps held fixed at the stored poses.  Before it is
     optimised, the first accepted query-to-map loop sets the query chain's frame: every query submap is moved by the
     Sim(3) that satisfies that loop exactly (as a new submap is placed from the edge that links it), so the optimiser
     does not start from the query's arbitrary gauge.  Without a loop to the map the query keeps its own gauge (its first
     submap fixed, upstream's node 0).  Why fixed: the stored map is the map every trial and session of a scene is
     localized in and scored against (the T1 map); a query cannot bend it (in the single stream a query link moved the
     map's last 100 frames by a median of 0.34 m on SimChange v2, 1.6 m on ROVER, 9.4 m on OpenLORIS), a false loop
     accepted in one trial cannot change the map of the others, and a query with one loop to the map has no cycle
     through the map, so optimising the map with it would only move the map within the optimiser's tolerance; with two
     or more loops to the map (long T2 sessions) a joint solve would bend the map to the query's chain, as the stream
     did.  (vggt_slam_session.py optimises the restored map with the query instead: VGGT-SLAM 2.0 re-optimises its
     whole graph after every batch, so there the map's factors are part of the upstream algorithm's online state; here
     the pose graph is solved once, at the end of a run, and the map run's solve is already done.)
  6. Per-frame poses are upstream's _frame_poses over the query's submaps after the pose graph (so no pose is
     interpolated across the jump); map frames keep the stored map's poses.  Also with a single query submap (trials of
     64 or 96 frames, short sessions): upstream skips the pose graph below two submaps and returns the front end's online
     trajectory, but the session's graph holds the map's submaps too, and that trajectory mixes frames tracked before
     the last re-anchoring (the front end's frame) with re-anchored keyframes (the submap's frame, centred on its middle
     view): the 64-frame last trial of a self-query of the SimChange v3 restaurant map ended 6.3 m off with it, its
     keyframes 0.1-0.2 m.  The single stream never used it (two or more submaps in every trial).  A query without any
     submap (shorter than the first warm-up submap) keeps the online poses; no loop can link it.

Settings: upstream's defaults for retrieval (DBoW2, rebuilt in 3) and for the pose graph (backend.loop.pgo_mode
'offline', solved once at the end as in 5); another retrieval method or the 'online' pose graph (optimised at every
accepted loop with only node 0 fixed, moving the front end) raises NotImplementedError rather than run unsupported.
The output follows the single stream's layout (map frames 0..n_map-1, query frame i at n_map + i; loops translated),
so the runner's link rule and scoring are unchanged: a query frame counts from the first query submap that an accepted
loop links to a map frame.  Python 3.9 (the upstream environment).
"""

import gc
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

STATE_FORMAT = "cross-amb3r-slam-state-v1"


def cfg_dict(cfg):
    from omegaconf import OmegaConf
    d = OmegaConf.to_container(cfg, resolve=True)
    d.pop("device", None)
    return d


# ------------------------------------------------------------------------------------------------------- the stored map
def save_state(pipe, res, state_dir, n_map, meta):
    """Store the map of a finished map-only run (pipe.run returned res) in state_dir (state.json + state.pt)."""
    import shutil
    st = pipe.backend._st
    state_dir = Path(state_dir)
    tmp = state_dir.with_name(state_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subs = [dict(start=int(sm.start), end=int(sm.end), frames=[int(f) for f in sm.frames],
                 poses=sm.poses.detach().float().cpu(), pts=sm.pts.detach().cpu(), conf=sm.conf.detach().cpu(),
                 metric_scale=None if sm.metric_scale is None else float(sm.metric_scale), metric=bool(sm.metric))
            for sm in st.submaps]
    S_t = [s.detach().float().cpu() for s in (res.submap_poses or [])]
    if len(S_t) != len(subs):
        raise RuntimeError(f"{len(S_t)} submap poses for {len(subs)} submaps")
    data = dict(submaps=subs, S_t=torch.stack(S_t) if S_t else torch.zeros(0, 8),
                poses=res.poses[:n_map].detach().double().cpu(),
                online=(res.frontend_poses[:n_map] if res.frontend_poses is not None else res.poses[:n_map]).detach().double().cpu(),
                conf_f=torch.from_numpy(np.asarray(st.conf_f[:n_map], dtype=np.float64)),
                loops=[(int(e[0]), int(e[1]), e[2].detach().float().cpu()) for e in st.loops])
    torch.save(data, tmp / "state.pt")
    rcfg = pipe.cfg.retrieval
    probes = int(st.loop["probe"]) if st.loop else 0
    info = dict(format=STATE_FORMAT, n_map=int(n_map), n_submaps=len(subs), n_probes=probes,
                probe_every=int(rcfg.probe_every), config=cfg_dict(pipe.cfg), modality=pipe.modality,
                edges=dict(adjacent=sum(g is not None for g in st.adjacent), span=len(st.span),
                           long_context=len(st.long_context), loops=len(st.loops)),
                stats=json.loads(json.dumps(res.stats, default=str)), saved=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
    (tmp / "state.json").write_text(json.dumps(info, indent=1))
    shutil.rmtree(state_dir, ignore_errors=True)
    tmp.rename(state_dir)
    return info


class MapState:
    """A stored map, its tensors on `device`."""

    def __init__(self, state_dir, device):
        from amb3r_slam.backend import Submap
        state_dir = Path(state_dir)
        self.info = json.loads((state_dir / "state.json").read_text())
        if self.info.get("format") != STATE_FORMAT:
            raise ValueError(f"{state_dir}: not an AMB3R-SLAM map state ({self.info.get('format')})")
        d = torch.load(state_dir / "state.pt", map_location="cpu", weights_only=True)
        self.n_map = int(self.info["n_map"])
        self.n_probes = int(self.info["n_probes"])
        self.submaps = [Submap(s["start"], s["end"], s["poses"].to(device), s["pts"].to(device), s["conf"].to(device),
                               frames=s["frames"], metric_scale=s["metric_scale"], metric=s["metric"])
                        for s in d["submaps"]]
        self.S_t = [s.to(device) for s in d["S_t"]]
        self.poses = d["poses"].numpy()
        self.online = d["online"].numpy()
        self.loops = d["loops"]
        if not self.submaps or len(self.poses) != self.n_map:
            raise ValueError(f"{state_dir}: {len(self.submaps)} submaps, {len(self.poses)} poses for {self.n_map} frames")

    def check_poses(self, backend):
        """The stored submaps and their poses reproduce the stored frame poses (upstream's _frame_poses)."""
        if len(self.submaps) < 2:
            return 0.0
        P = backend._frame_poses(self.submaps, list(self.S_t), self.n_map).double().cpu().numpy()
        return float(np.abs(P - self.poses).max())


def index_gap(cfg):
    """G: empty retrieval entries between the map's and the query's probes (boundary change 3)."""
    r = cfg.retrieval
    return max(int(r.nms), int(r.min_frame_gap) // max(1, int(r.probe_every)))


def query_start(cfg, n_probes):
    """q0: the stream index of the query's first frame (probe-aligned, after the map's probes and the G gap)."""
    return int(cfg.retrieval.probe_every) * (int(n_probes) + index_gap(cfg))


@contextmanager
def map_fixed(fixed):
    """Upstream's pose graph with the given nodes held fixed (it fixes node 0)."""
    from amb3r_slam import backend as be
    base = be.Sim3PoseGraph

    class FixedNodes(base):
        def optimize(self, iters=30, fix=(0,), **kw):
            return super().optimize(iters=iters, fix=tuple(sorted(set(fix) | set(fixed))), **kw)
    be.Sim3PoseGraph = FixedNodes
    try:
        yield
    finally:
        be.Sim3PoseGraph = base


# ---------------------------------------------------------------------------------------------------------- the session
def session_backend(base):
    """upstream's backend class `base` (HierarchicalBackend, or MetricBackend for stereo / RGB-D) with the session's
    boundary changes (module docstring); used for the query part only."""
    from amb3r_slam.tools.geometry import sim3_inv, sim3_mul

    class SessionBackend(base):

        def begin_session(self, imgs, fe, ms, verbose=False):
            """Start the query (stream indices q0..) in the stored map ms: upstream begin() for the whole index range
            (per-frame arrays, a new retrieval index, new long-context state), then the boundary state."""
            cfg = self.cfg
            if str(cfg.backend.loop.pgo_mode) != "offline":
                raise NotImplementedError("the session protocol solves the query's pose graph once, at its end, with the map "
                                          "held fixed (upstream's default, backend.loop.pgo_mode 'offline'); 'online' would "
                                          "optimise at every accepted loop with only node 0 fixed and move the front end")
            q0 = query_start(cfg, ms.n_probes)
            if imgs.shape[0] <= q0:
                raise ValueError(f"no query frames after stream index {q0}")
            self.begin(imgs, fe, verbose)
            st = self._st
            K = len(ms.submaps)
            self._K, self._q0, self._n_map = K, q0, ms.n_map
            # 1. the stored map: its submaps at their optimised poses (copies: no trial can change another's map); its
            # own edges are not part of the query's graph
            st.submaps = list(ms.submaps)
            st.S = [s.clone() for s in ms.S_t]
            st.S_odo = [s.clone() for s in ms.S_t]
            st.adjacent = [None] * (K - 1)
            st.span, st.long_context, st.loops = [], [], []
            st.online[:ms.n_map] = torch.from_numpy(ms.online).float()
            # 3. retrieval: the map's probes, G empty entries, no history
            t0 = time.time()
            det = st.det
            stride = int(cfg.retrieval.probe_every)
            probes = list(range(0, ms.n_map, stride))
            if len(probes) != ms.n_probes:
                raise ValueError(f"{len(probes)} map probes, the stored map has {ms.n_probes}")
            gap = index_gap(cfg)
            if det is None or not hasattr(det, "db"):
                raise NotImplementedError("the session protocol rebuilds a DBoW2 retrieval index (upstream's default, "
                                          f"retrieval.method 'dbow'); this configuration uses {cfg.retrieval.method!r}")
            for f in probes:                                 # the map run's index: the same images, the same order
                det.db.insert_image(det._to_uint8(imgs[f]))
            blank = np.zeros(tuple(imgs.shape[-2:]) + (3,), dtype=np.uint8)
            for _ in range(gap):                             # no ORB features: never retrieved, never a match
                det.db.insert_image(blank)
            det.n = len(probes) + gap
            det.hits, det.recent = [], []                    # no hit or island history from the map's last probes
            det.accepted, det.inflight = [], []              # no suppression around the map's loops
            st.loop["probe"] = len(probes) + gap
            if stride * st.loop["probe"] != q0:
                raise AssertionError("probe -> frame rule broken")
            self.session_info = dict(q0=q0, n_map=ms.n_map, map_submaps=K, map_probes=len(probes), index_gap=gap,
                                     retrieval_rebuild_s=time.time() - t0)
            # 2. long-context windows from the query's first submap; the warm-up counted from the query's first frame
            st.lc["next"] = K
            size = int(cfg.backend.size)
            warm = max(0, int(cfg.backend.warmup_min))
            due = warm if 0 < warm < size else size
            st.due, st.warming = q0 + due, due < size

        def add_frame(self, f, pose, conf):
            """upstream add_frame, with the window start and the warm-up counted from the query's first frame (2)."""
            st, q0 = self._st, self._q0
            if pose is not None:
                st.online[f] = pose.detach().cpu()
                st.conf_f[f] = conf
            if st.det is not None:
                self._loop_query(st.det, st.imgs, f)
            if f + 1 < st.due:
                return
            size, step = int(self.cfg.backend.size), int(self.cfg.backend.step)
            a, b = max(q0, f + 1 - size), f + 1
            st.due = min(st.due + step, q0 + size) if st.warming else st.due + step
            own = self._submap_frames(st.conf_f, a, b)
            if len(own) < max(4, int(self.cfg.backend.align.min_shared_frames)):
                return
            sm = self._new_submap(a, b, own)
            if st.warming and len(st.submaps) > self._K:       # a warm-up submap replaces the query's last one
                self._record(sm, replaces=st.submaps[-1])
                st.submaps[-1] = sm
            else:
                self._add_submap(sm, st.imgs)
                self._record(sm)
            if b - q0 >= size:
                st.warming = False
            self._reanchor(sm)
            self._verify_ready()
            if st.verbose and (len(st.submaps) - self._K) % 20 == 1:
                print(f"  [session] frame {f + 1 - q0}/{st.n - q0}, query submap {len(st.submaps) - self._K} over "
                      f"[{a - q0}, {b - q0}) with {len(own)} keyframes", flush=True)

        def _submap_frames(self, conf_f, a, b):
            """upstream's keyframe choice on the query's own frames (groups counted from its first frame) (2)."""
            q0 = getattr(self, "_q0", None)
            if q0 is None or a < q0:
                return super()._submap_frames(conf_f, a, b)
            return [q0 + f for f in super()._submap_frames(np.asarray(conf_f)[q0:], a - q0, b - q0)]

        def _add_submap(self, sm, images):
            """The query's first submap starts a new chain at identity (upstream's first submap); later ones are
            upstream's (2)."""
            st = self._st
            if len(st.submaps) != self._K:
                return super()._add_submap(sm, images)
            g0 = torch.zeros(8, device=self.device)
            g0[6], g0[7] = 1.0, 1.0
            st.S_odo.append(g0)
            st.S.append(g0.clone())
            st.adjacent.append(None)
            st.submaps.append(sm)
            self._long_context_step(images)

        def _verify_loop(self, imgs, fj, fi):
            """A loop between the query and the stored map: upstream's geometric verification without the rules that
            measure along a chain between the two ends (4); a loop inside the query: upstream's, every gate."""
            st, K = self._st, self._K
            ka, kb = self._submap_of(fi, st.submaps), self._submap_of(fj, st.submaps)
            if ka is None or kb is None or (ka < K) == (kb < K):
                return super()._verify_loop(imgs, fj, fi)
            seen = st.loop["seen"]
            if (ka, kb) in seen:
                return self._reject("duplicate submap pair")
            seen.add((ka, kb))
            out = self._loop_constraint(imgs, st.submaps, ka, kb, fi, fj)
            if out is None:
                return self._reject("no usable windows")
            ka, kb, Z, info = out
            if Z is None:
                return self._reject(str(info.get("reason", "?")).split("(")[0].strip())
            self.stats["n_loops"] += 1
            return ka, kb, Z

        def finish_session(self):
            """upstream finish() for the query (tail submap from the query's frames, last windows, pending loops), then
            the query's pose graph in the fixed map (5) and its frames' poses (6).  Returns (query poses (n_q, 4, 4),
            query online poses, summary)."""
            st, K, q0 = self._st, self._K, self._q0
            n, size = st.n, int(self.cfg.backend.size)
            if len(st.submaps) > K and st.submaps[-1].end < n:     # upstream: a tail only after a first submap
                a, b = max(q0, n - size), n
                own = self._submap_frames(st.conf_f, a, b)
                if len(own) >= max(4, int(self.cfg.backend.align.min_shared_frames)):
                    sm = self._new_submap(a, b, own)
                    self._add_submap(sm, st.imgs)
                    self._record(sm)
                    self._reanchor(sm)
            self._long_context_step(st.imgs, final=True)
            self._verify_ready(final=True)
            st.det = None
            gc.collect()
            q = st.submaps[K:]
            cross = [e for e in st.loops if e[0] < K <= e[1]]
            summ = dict(query_submaps=len(q), loops=len(st.loops), map_loops=len(cross), attach=None,
                        edges=dict(adjacent=sum(g is not None for g in st.adjacent), span=len(st.span),
                                   long_context=len(st.long_context)))
            if not q:                                    # no query submap (shorter than upstream's first warm-up
                return st.online[q0:].double().numpy(), st.online[q0:].double().numpy(), summ   # submap): no link
            init = list(st.S)
            if cross:                                    # 5. the first loop to the map sets the query chain's frame
                ka, kb, Z = cross[0]
                D = sim3_mul(sim3_mul(st.S[ka], Z.to(st.S[ka])), sim3_inv(st.S[kb]))
                init = init[:K] + [sim3_mul(D, s) for s in init[K:]]
                summ["attach"] = [int(ka), int(kb)]
            # 6. upstream skips the pose graph (and returns the online trajectory) below two submaps; the session's graph
            # holds the map's submaps as well, so a query with one submap is solved and posed like any other
            with map_fixed(range(K) if cross else range(K + 1)):
                S_t = list(self._optimise(init))
            P = self._frame_poses(q, S_t[K:], n)[q0:]
            return P.double().cpu().numpy(), st.online[q0:].double().numpy(), summ

    SessionBackend.__name__ = f"Session{base.__name__}"
    return SessionBackend
