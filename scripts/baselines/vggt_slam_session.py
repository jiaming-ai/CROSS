#!/usr/bin/env python3
"""VGGT-SLAM 2.0 with a stored map (used by run_vggt_slam.py --protocol session; runs inside the VGGT-SLAM 2.0 venv).

    <venv>/bin/python vggt_slam_session.py <VGGT-SLAM repo> map   <state dir> [main.py arguments ...]
    <venv>/bin/python vggt_slam_session.py <VGGT-SLAM repo> query <state dir> [--attach-init identity|loop] [main.py arguments ...]

VGGT-SLAM 2.0 cannot save or load a map.  `map` runs its main.py unchanged on the map session (viewer stubbed, as in
vggt_slam_headless.py) and then writes the solver's state to <state dir>: every submap's arrays (images, retrieval
vectors, camera matrices, point maps, confidences), the pose graph's SL(4) values, and its factors, recorded as main.py
adds them.  `query` restores that state into a new solver and processes the query images as main.py processes a session
(optical-flow keyframes, batches of submap_size new keyframes plus the overlap keyframe, one VGGT pass per batch,
retrieval and a VGGT pair check for at most one loop per batch, SL(4) optimisation after every batch), with three changes
that make the query a session of its own instead of a continuation of the map session:

  1. Its first batch is not tied to the map's last batch.  Upstream would add the overlap factor between the two, as if
     the query continued the map session at the place where the map ended.  Instead the first batch is initialised as
     upstream initialises a session's first batch: at identity, with a prior (its own gauge).
  2. When the first loop from a query frame to a map frame is inserted, that prior is removed, so that the loop alone
     places the query in the map.  With --attach-init loop (default) the query's nodes are first moved to where that
     loop puts them (the same initialisation that upstream gives a new submap from the factor that links it); with
     identity they stay at the gauge and the optimiser has to move them (the other runner's adapter does this; it leaves
     some correct loops unsatisfied when the map frame is turned far from the gauge).
  3. The first query batch may retrieve from the map's last batch (upstream skips the previous batch of the same session,
     which here is not a neighbour in time).

The query's later batches are chained and loop-closed as upstream does.  The restored map is optimised together with the
query in memory; the stored state is not changed.  At the end the poses of all keyframes (map and query) are written with
VGGT-SLAM's own write_poses_to_file, and the VGGT_SUBMAP / VGGT_LOOP lines of vggt_slam_headless.py are printed (plus
VGGT_SESSION_COMMIT when the query joins the map).  Query image names must continue the map's stream indices
(n_map + i), so that frame numbers never collide.
"""

import json
import os
import runpy
import sys
import time
from pathlib import Path

STATE_FORMAT = "cross-vggt-slam-state-v1"
SETTINGS = ("submap_size", "overlapping_window_size", "max_loops", "min_disparity", "conf_threshold", "lc_thres")
VGGT_URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"   # main.py's checkpoint


class _NoViewer:
    """Absorbs any attribute access / call chain (visualisation only)."""

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self


def _frame_number(name):
    stem = os.path.splitext(os.path.basename(str(name)))[0]
    return int(stem) if stem.isdigit() else None


def _patch(solver_module):
    """Viewer stub and the marker lines of vggt_slam_headless.py (identical text, so run_vggt_slam.map_link reads both)."""
    solver_module.Viewer = _NoViewer
    solver_module.Solver.update_all_submap_vis = lambda self: None
    solver_module.Solver.update_latest_submap_vis = lambda self: None
    run_predictions = solver_module.Solver.run_predictions

    def logged_predictions(self, image_names, *args, **kwargs):
        pred = run_predictions(self, image_names, *args, **kwargs)
        idx = [i for i in (_frame_number(n) for n in image_names) if i is not None]
        if idx:
            print(f"VGGT_SUBMAP {min(idx)} {max(idx)}", flush=True)
        names = pred.get("frames_lc_names") if isinstance(pred, dict) else None
        if names and pred.get("detected_loops") and idx:          # accepted (a rejected loop clears both)
            q, r = _frame_number(names[0]), _frame_number(names[1])
            if q is not None and r is not None:
                print(f"VGGT_LOOP {q} {r} {min(idx)}", flush=True)
        return pred
    solver_module.Solver.run_predictions = logged_predictions


def _record_factors(graph_module, log):
    """Record every factor main.py adds (node ids, matrix, noise sigmas), so that the graph can be rebuilt exactly."""
    import numpy as np
    pg = graph_module.PoseGraph
    between, prior = pg.add_between_factor, pg.add_prior_factor

    def rec_between(self, key1, key2, relative_h, noise):
        log.append(("between", int(key1), int(key2), np.array(relative_h, dtype=np.float64), np.array(noise.sigmas(), dtype=np.float64)))
        return between(self, key1, key2, relative_h, noise)

    def rec_prior(self, key, global_h):
        log.append(("prior", int(key), -1, np.array(global_h, dtype=np.float64), None))
        return prior(self, key, global_h)
    pg.add_between_factor, pg.add_prior_factor = rec_between, rec_prior


def _main_parser(repo):
    """main.py's own argument parser (its module code without running main())."""
    return runpy.run_path(os.path.join(repo, "main.py"), run_name="vggt_slam_main")["parser"]


def _image_names(folder):
    """main.py's image list: the folder's files without depth / txt / db names, sorted by number."""
    import glob
    import vggt_slam.slam_utils as utils
    names = [f for f in glob.glob(os.path.join(folder, "*"))
             if "depth" not in os.path.basename(f).lower() and "txt" not in os.path.basename(f).lower()
             and "db" not in os.path.basename(f).lower()]
    return utils.downsample_images(utils.sort_images_by_number(names), 1)


# ------------------------------------------------------------------------------------------------------------- state
ARRAYS = ("frames", "retrieval_vectors", "poses", "proj_mats", "pointclouds", "conf_masks")


def save_state(solver, state_dir: Path, settings, n_frames, factors):
    import numpy as np
    import torch
    tmp = state_dir.with_name(state_dir.name + ".partial")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    subs = []
    for key in sorted(solver.map.submaps):
        s = solver.map.submaps[key]
        d = tmp / "submaps" / f"{key:08d}"
        d.mkdir(parents=True)
        fields = []
        for name in ARRAYS:
            v = getattr(s, name, None)
            if v is None:
                continue
            if torch.is_tensor(v):
                v = v.detach().float().cpu().numpy()
            np.save(d / f"{name}.npy", np.asarray(v), allow_pickle=False)
            fields.append(name)
        subs.append(dict(id=int(key), is_lc=bool(s.is_lc_submap), frame_ids=[float(f) for f in (s.frame_ids or [])],
                         img_names=[str(n) for n in (s.img_names or [])],
                         last_non_loop_frame_index=int(s.last_non_loop_frame_index),
                         conf_threshold=float(s.conf_threshold), fields=fields))
    g = solver.graph
    kinds = [f[0] for f in factors]
    np.savez(tmp / "factors.npz", kind=np.array([k == "between" for k in kinds]),
             key1=np.array([f[1] for f in factors], dtype=np.int64), key2=np.array([f[2] for f in factors], dtype=np.int64),
             H=np.array([f[3] for f in factors]), sigmas=np.array([f[4] if f[4] is not None else np.zeros(15) for f in factors]))
    keys = sorted(int(k) for k in g.values.keys())
    np.savez(tmp / "values.npz", keys=np.array(keys, dtype=np.uint64), H=np.array([g.values.atSL4(k).matrix() for k in keys]))
    state = dict(format=STATE_FORMAT, settings=settings, n_frames=int(n_frames), submaps=subs,
                 non_lc_submap_ids=[int(x) for x in solver.map.non_lc_submap_ids],
                 initialized_nodes=sorted(int(k) for k in g.initialized_nodes), num_loop_closures=int(g.num_loop_closures),
                 auto_cal_H_mats={str(k): np.asarray(v).tolist() for k, v in g.auto_cal_H_mats.items()},
                 n_factors=int(g.graph.size()), graph_error=float(g.graph.error(g.values)), saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    if len(factors) != g.graph.size():
        raise RuntimeError(f"recorded {len(factors)} factors, the graph has {g.graph.size()}")
    (tmp / "state.json").write_text(json.dumps(state))
    tmp.rename(state_dir)


def restore_state(solver, state_dir: Path):
    """The stored map in a new solver; returns (state, ids of the map's submaps, gtsam keys of the map's nodes)."""
    import gtsam
    import numpy as np
    import torch
    from vggt_slam.submap import Submap

    class StoredSubmap(Submap):
        """A map submap read from disk: images and point maps stay memory-mapped, images go to the GPU on demand."""

        def get_frame_at_index(self, index):
            return torch.from_numpy(np.array(self.frames[index], copy=True)).to("cuda")

    state = json.loads((state_dir / "state.json").read_text())
    if state.get("format") != STATE_FORMAT:
        raise ValueError(f"unsupported VGGT-SLAM state {state.get('format')}")
    g = solver.graph
    vals = np.load(state_dir / "values.npz")
    g.values = gtsam.Values()
    for k, H in zip(vals["keys"], vals["H"]):
        g.values.insert(int(k), gtsam.SL4(H))
    g.initialized_nodes = set(int(k) for k in state["initialized_nodes"])
    g.num_loop_closures = int(state["num_loop_closures"])
    g.auto_cal_H_mats = {int(k): np.asarray(v) for k, v in state["auto_cal_H_mats"].items()}
    fac = np.load(state_dir / "factors.npz")
    from gtsam import noiseModel
    for is_between, k1, k2, H, sig in zip(fac["kind"], fac["key1"], fac["key2"], fac["H"], fac["sigmas"]):
        if is_between:
            g.add_between_factor(int(k1), int(k2), H, noiseModel.Diagonal.Sigmas(sig))
        else:
            g.add_prior_factor(int(k1), H)
    err = float(g.graph.error(g.values))
    if g.graph.size() != state["n_factors"] or abs(err - state["graph_error"]) > 1e-6 * max(1.0, abs(state["graph_error"])):
        raise RuntimeError(f"restored graph differs: {g.graph.size()} factors, error {err} (stored {state['n_factors']}, {state['graph_error']})")
    for meta in state["submaps"]:
        s = StoredSubmap(meta["id"])
        s.is_lc_submap = meta["is_lc"]
        s.frame_ids = meta["frame_ids"]
        s.img_names = meta["img_names"]
        s.last_non_loop_frame_index = meta["last_non_loop_frame_index"]
        s.conf_threshold = meta["conf_threshold"]
        d = state_dir / "submaps" / f"{meta['id']:08d}"
        for name in meta["fields"]:
            arr = np.load(d / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if name == "retrieval_vectors":
                s.retrieval_vectors = torch.from_numpy(np.array(arr)).to("cuda")
            elif name == "conf_masks":
                s.conf_masks = s.conf = arr
            elif name in ("poses", "proj_mats"):
                setattr(s, name, np.array(arr))
            else:
                setattr(s, name, arr)
        solver.map.add_submap(s)
    if [int(x) for x in solver.map.non_lc_submap_ids] != state["non_lc_submap_ids"]:
        raise RuntimeError("restored submap order differs")
    ref_ids = {m["id"] for m in state["submaps"]}
    return state, ref_ids, {int(k) for k in g.values.keys()}


# ------------------------------------------------------------------------------------------------------------- query
class SessionBoundary:
    """The three changes of the query session (module docstring); everything else is upstream's code."""

    def __init__(self, solver, ref_ids, ref_keys, attach_init):
        self.s, self.ref, self.ref_keys, self.attach_init = solver, set(ref_ids), set(ref_keys), attach_init
        self.first_query = None
        self.prior_index = None
        self.link = None            # (key of the loop submap's frame, key of the map frame, factor matrix) of the first link
        self.committed = None
        self.attached = None
        self.batches = 0
        self._add_edge = solver.add_edge
        solver.add_edge = self.add_edge
        retrieve = solver.map.retrieve_best_score_frame

        def retrieve_any_map_batch(query_vector, current_submap_id, ignore_last_submap=True):
            ids = solver.map.non_lc_submap_ids
            if ids and ids[-1] in self.ref:          # the first query batch: the map's last batch is no neighbour in time
                ignore_last_submap = False
            return retrieve(query_vector, current_submap_id, ignore_last_submap)
        solver.map.retrieve_best_score_frame = retrieve_any_map_batch

    def add_edge(self, submap_id_curr, frame_id_curr, submap_id_prev=None, frame_id_prev=None, is_loop_closure=False):
        import numpy as np
        g = self.s.graph
        if (not is_loop_closure and self.first_query is None and submap_id_prev in self.ref
                and submap_id_curr not in self.ref):
            # change 1: upstream's initialisation of a session's first batch (Solver.add_edge without a previous submap),
            # and no factor to the map's last batch
            self.first_query = submap_id_curr
            g.add_homography(submap_id_curr + frame_id_curr, np.eye(4))
            self.prior_index = g.graph.size()
            g.add_prior_factor(submap_id_curr + frame_id_curr, np.eye(4))
            world_to_cam = self.s.map.get_submap(submap_id_curr).get_all_poses()
            for index in range(1, len(world_to_cam)):
                H_inner = world_to_cam[index - 1] @ np.linalg.inv(world_to_cam[index])
                node = g.get_homography(submap_id_curr + index - 1) @ H_inner
                g.add_homography(submap_id_curr + index, node)
                g.add_between_factor(submap_id_curr + index - 1, submap_id_curr + index, H_inner, g.inner_submap_noise)
            return
        if is_loop_closure and submap_id_curr in self.ref and submap_id_prev not in self.ref and self.link is None \
                and self.prior_index is not None:
            # the first loop from the query to the map: keep the factor it adds (to place the query, change 2)
            added = []
            between = g.add_between_factor

            def keep(key1, key2, relative_h, noise):
                added.append((int(key1), int(key2), np.array(relative_h, dtype=np.float64)))
                return between(key1, key2, relative_h, noise)
            g.add_between_factor = keep
            try:
                self._add_edge(submap_id_curr, frame_id_curr, submap_id_prev, frame_id_prev, is_loop_closure)
            finally:
                g.add_between_factor = between
            self.link = added[-1] if added else None
            return
        self._add_edge(submap_id_curr, frame_id_curr, submap_id_prev, frame_id_prev, is_loop_closure)

    def _attach(self):
        """Move every node of the query session by the SL(4) transform that satisfies its first loop factor exactly."""
        import gtsam
        import numpy as np
        from gtsam.symbol_shorthand import X
        g = self.s.graph
        k_lc, k_map, H = self.link            # factor: node(k_map) = node(k_lc) @ H
        T = g.values.atSL4(X(k_map)).matrix() @ np.linalg.inv(H) @ np.linalg.inv(g.values.atSL4(X(k_lc)).matrix())
        det = np.linalg.det(T)
        if not np.isfinite(det) or det <= 0:
            self.attached = f"skipped (det {det:.3g})"
            return
        T = T / det ** 0.25
        new = gtsam.Values()
        moved = 0
        for k in g.values.keys():
            M = g.values.atSL4(k).matrix()
            if int(k) in self.ref_keys:
                new.insert(k, gtsam.SL4(M))
            else:
                new.insert(k, gtsam.SL4(T @ M))
                moved += 1
        g.values = new
        self.attached = f"moved {moved} nodes"

    def optimize(self):
        g = self.s.graph
        self.batches += 1
        if self.link is not None and self.prior_index is not None:
            if self.attach_init == "loop":
                self._attach()
            g.graph.remove(self.prior_index)     # change 2: the loop alone places the query
            self.prior_index = None
            g.optimize()
            self.committed = self.batches
            print(f"VGGT_SESSION_COMMIT batch {self.batches} link {self.link[0]} {self.link[1]} attach {self.attached or self.attach_init}",
                  flush=True)
            return
        g.optimize()


def run_query(repo, state_dir: Path, argv, attach_init):
    import cv2
    import numpy as np
    import torch
    import vggt_slam.solver as solver_module
    from vggt.models.vggt import VGGT
    _patch(solver_module)
    args = _main_parser(repo).parse_args(argv)
    solver = solver_module.Solver(init_conf_threshold=args.conf_threshold, lc_thres=args.lc_thres,
                                  vis_voxel_size=args.vis_voxel_size, vis_imgs=args.vis_imgs)
    t0 = time.time()
    state, ref_ids, ref_keys = restore_state(solver, state_dir)
    settings = {k: getattr(args, k) for k in SETTINGS}
    if settings != state["settings"]:
        raise ValueError(f"query settings {settings} differ from the map's {state['settings']}")
    print(f"VGGT_SESSION_RESTORED submaps {len(ref_ids)} nodes {len(ref_keys)} factors {state['n_factors']} "
          f"in {time.time() - t0:.1f} s", flush=True)
    boundary = SessionBoundary(solver, ref_ids, ref_keys, attach_init)
    model = VGGT()
    model.load_state_dict(torch.hub.load_state_dict_from_url(VGGT_URL))
    model.eval()
    model = model.to(torch.bfloat16).to("cuda")
    names = _image_names(args.image_folder)
    first = _frame_number(names[0]) if names else None
    if first is None or first < state["n_frames"]:
        raise ValueError(f"query image numbers must start at the map's frame count {state['n_frames']} (got {first})")
    subset = []
    for name in names:                       # main.py's loop
        img = cv2.imread(name)
        if solver.flow_tracker.compute_disparity(img, args.min_disparity, args.vis_flow):
            subset.append(name)
        if len(subset) == args.submap_size + args.overlapping_window_size or name == names[-1]:
            print(subset, flush=True)
            predictions = solver.run_predictions(subset, model, args.max_loops, None, None)
            solver.add_points(predictions)
            boundary.optimize()
            subset = subset[-args.overlapping_window_size:]
    if args.log_results:
        solver.map.write_poses_to_file(args.log_path, solver.graph, kitti_format=False)
    print("VGGT_SESSION " + json.dumps(dict(committed_batch=boundary.committed, batches=boundary.batches,
                                            attach_init=attach_init, attached=boundary.attached,
                                            loops=solver.graph.get_num_loops())), flush=True)


def run_map(repo, state_dir: Path, argv):
    import numpy as np  # noqa: F401  (main.py's environment)
    import vggt_slam.graph as graph_module
    import vggt_slam.solver as solver_module
    _patch(solver_module)
    factors, captured = [], {}
    _record_factors(graph_module, factors)
    init = solver_module.Solver.__init__

    def capture(self, *a, **k):
        init(self, *a, **k)
        captured["solver"] = self
    solver_module.Solver.__init__ = capture
    args = _main_parser(repo).parse_args(argv)
    sys.argv = [os.path.join(repo, "main.py")] + argv
    runpy.run_path(sys.argv[0], run_name="__main__")        # main.py, unchanged
    save_state(captured["solver"], state_dir, {k: getattr(args, k) for k in SETTINGS},
               len(_image_names(args.image_folder)), factors)
    print(f"VGGT_SESSION_SAVED {state_dir}", flush=True)


def main():
    repo, mode, state_dir = os.path.abspath(sys.argv[1]), sys.argv[2], Path(sys.argv[3]).resolve()
    rest = sys.argv[4:]
    attach_init = "loop"
    if "--attach-init" in rest:
        i = rest.index("--attach-init")
        attach_init = rest[i + 1]
        del rest[i:i + 2]
    if attach_init not in ("loop", "identity"):
        raise SystemExit(f"--attach-init {attach_init}: loop or identity")
    sys.path.insert(0, repo)
    os.chdir(repo)
    rc = 0
    try:
        if mode == "map":
            run_map(repo, state_dir, rest)
        elif mode == "query":
            run_query(repo, state_dir, rest, attach_init)
        else:
            raise SystemExit(f"mode {mode}: map or query")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    try:
        import torch
        if torch.cuda.is_available():
            print(f"VGGT_SLAM_PEAK_GPU_GB {torch.cuda.max_memory_allocated() / 2**30:.3f} "
                  f"{torch.cuda.max_memory_reserved() / 2**30:.3f}")
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
