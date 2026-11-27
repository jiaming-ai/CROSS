# CROSS benchmark

A fixed evaluation protocol for CROSS and for SLAM systems compared with it. It has three tracks:

- **T1 mapping accuracy.** ATE of a single session.
- **T2 multi-session localization.** A later session is localized in a stored map.
- **T3 relocalization success.** The CROSS paper's metric.

The datasets are KITTI, OpenLORIS-Scene, ROVER and SimChange (v3 in the overall scores since 2026-10-25; the v2 tables are kept), each with RGB-D, stereo and monocular setups.

- [PROTOCOL.md](PROTOCOL.md): datasets, splits, setups, odometry, metrics and run rules.
- [RESULTS.md](RESULTS.md): result tables, generated from `results/results.json`.
- [DEV.md](DEV.md): a development split with the same protocol, to test a change in minutes (`dev.py`).
- [site/index.html](site/index.html): interactive results page with trajectories, localization error curves, trial outcomes,
  and a failure analysis: what the failed trials have in common across systems, with a video and every system's pose for
  one representative case per cause. A filter bar above the tables selects methods by sensor (RGB-D / stereo / mono),
  local motion input (wheel / INS odometry, Basalt VIO odometry, IMU, camera only), CROSS or baselines, and by name.
  Open it from the file system, or serve the `site/` folder.

## Layout

| path | content |
|---|---|
| `configs/datasets.yaml` | datasets, scenes, map/query splits, success radius, trial length |
| `configs/systems.yaml` | systems, their setups and how they are run |
| `datasets/` | download scripts (`download_*.sh`) and converters to the benchmark folder layout (`prepare_*.py`); NCLT for the large-scale / GPS tests (`nclt_download.py`, `prepare_nclt.py`, `nclt_descriptors.py`) |
| `run.py` | runs one job (`--task map | t1 | query`) and writes `result.json` ([schema](eval/schema.md)) |
| `jobs.py` | prints the job list of a dataset / set of systems (one `run.py` argument line per job) |
| `dev.py` | runs the development split and compares two runs ([DEV.md](DEV.md)); `datasets/make_dev.py` writes its clipped sequences |
| `eval/metrics.py` | ATE, completeness, localization recall, Wilson intervals |
| `xcam_summary.py` | tables of the cross-camera dataset `xcam_simchange` (map with one camera, query / extend the map with another): T2 / T3 per map and query camera, split into the first session's and the extension-only area, and the extension sessions' scores |
| `make_dataset_assets.py`, `configs/dataset_samples.yaml` | representative images of the Datasets tab: the same place across the sessions of a scene (`site/assets/datasets/`, `results/dataset_samples.json`); run where the prepared data is |
| `collect.py`, `make_tables.py`, `build_site.py` | merge results, write RESULTS.md, write the page data: `site/data.js` (tables, loaded with the page), `site/runs/<track>_<dataset>_<scene>.js` (the plotted runs, loaded when a cell or plot needs them), `site/failures.js` and `site/history.js` (their tabs) |
| `failure_stats.py`, `failure_analysis.py` | Failure cases tab: features of every T3 trial from the data (motion, viewpoint, image statistics, SIFT matchability against the map; run where the data is, `results/failure_trials.json`), and the cause analysis (`results/failure_analysis.json`) |
| `make_failure_assets.py`, `configs/failure_cases.yaml` | the tab's cases and text: per case a video (`site/assets/failures/`) and every system's per-frame pose from the stored runs (`results/failure_cases.json`; CROSS T3 needs `run.py --keep-rows`) |
| `results/` | merged results (`results.json`: the metrics of the newest run of every cell), every run of every code version (`history.json`), and earlier results obtained with other protocols (`legacy.*`) |
| `results_io.py`, `results/frames.json` | the per-frame data the page plots (trajectories, error curves) is not in git: `results/frames/<track>/<dataset>/<scene>.json.gz`, published in the dataset [Jamie-nus/CROSS-benchmark-runs](https://huggingface.co/datasets/Jamie-nus/CROSS-benchmark-runs); `frames.json` pins its revision and file hashes, and `build_site.py` downloads it when missing. `results_io.py push` uploads a new version (needs a write token) |
| `publish_page.sh` | builds the page and copies `site/` into the `gh-pages` branch (`--push` to publish; `site/runs/` is built, not committed) |

## Running

```bash
export BENCH_DATA=/path/to/benchmark_data BENCH_RESULTS=/path/to/runs
# 1. data (OpenLORIS-Scene shown; KITTI and ROVER likewise)
bash benchmark/datasets/download_openloris.sh /path/to/openloris
python benchmark/datasets/prepare_openloris.py /path/to/openloris $BENCH_DATA/openloris
python benchmark/datasets/prepare_kitti.py /path/to/kitti_raw $BENCH_DATA/kitti
NO_UNZIP=1 bash benchmark/datasets/download_rover.sh /path/to/rover campus_large     # keeps the zips (~320 GB)
python benchmark/datasets/prepare_rover.py /path/to/rover $BENCH_DATA/rover          # reads the frames from the zips
# 2. jobs: maps first, then single-session sequences, then query sessions (T2 + T3)
python benchmark/jobs.py --dataset openloris --systems cross_rgbd cross_stereo orbslam3 rtabmap > queue.txt
while read -r job; do python benchmark/run.py $job; done < queue.txt     # or distribute the lines over workers
# 3. tables and page
python benchmark/make_dataset_assets.py --data $BENCH_DATA     # images of the Datasets tab (optional)
python benchmark/collect.py $BENCH_RESULTS && python benchmark/make_tables.py && python benchmark/build_site.py
python benchmark/results_io.py push       # per-frame data to the Hub; commit results/ (frames.json pins it)
bash benchmark/publish_page.sh --push     # after pushing master: the page links its PROTOCOL / RESULTS
# 4. failure analysis and cases of the page (optional; where the data and the run folders are)
python benchmark/failure_stats.py --data $BENCH_DATA --runs $BENCH_RESULTS && python benchmark/failure_analysis.py
python benchmark/make_failure_assets.py --data $BENCH_DATA --runs $BENCH_RESULTS && python benchmark/build_site.py
```

Query jobs build the scene's map themselves when it is missing (with a lock, so parallel workers share one map).
A job whose input folders are not prepared yet exits with code 3 without writing a result;
`benchmark/redo_failed.py $BENCH_RESULTS` prints the re-run lines of failed results.

Environment: set `CUDA_VISIBLE_DEVICES` for each worker (the result records that GPU's name; without it, `cpu`).
The jobs run with `PYTHONPATH` set to this repository; `CROSS_EXTRA_PYTHONPATH` adds packages installed elsewhere.
`download_openloris.sh` extracts the packages with a Python that has `py7zr` (`PY7Z=/path/to/python`).
KITTI: `bash benchmark/datasets/download_kitti.sh /path/to/kitti_raw` before `prepare_kitti.py`.

### NCLT: large-scale and GPS tests (not part of the protocol)

NCLT (University of Michigan North Campus Long-Term, IJRR 2016) has 27 sessions of a Segway driving indoors and
outdoors (~6 km each) with consumer GPS, RTK GPS, a magnetometer, wheel + FOG odometry, lidar-SLAM ground truth and a
Ladybug3 (5 horizontal cameras, ~90-115 GB of images per session). It serves the GPS / compass anchoring and the
million-image retrieval tests.

```bash
python benchmark/datasets/nclt_download.py $NCLT/raw --kinds calib gt cov sensors       # small files, all sessions
python benchmark/datasets/prepare_nclt.py sensors $NCLT/raw $NCLT/prepared              # standardised sensors
python benchmark/datasets/prepare_nclt.py stats $NCLT/prepared                          # GPS / compass vs GT
# frames of the 5 horizontal cameras, streamed from S3 (or --tar <session>_lb3.tar.gz); U2D_ALL_1616X1232.tar.gz
# from the NCLT site, extracted into $NCLT/u2d
python benchmark/datasets/prepare_nclt.py images $NCLT/prepared --session 2012-01-08 --u2d $NCLT/u2d
python benchmark/datasets/prepare_nclt.py posed $NCLT/prepared --session 2012-01-08     # CROSS folder, forward Cam5
python benchmark/datasets/nclt_descriptors.py $NCLT/prepared $NCLT/desc --session 2012-01-08   # BoQ descriptors
```

World frame: NCLT's local NED frame (x north, y east, z down), linearised WGS84 at 42.293227 N, 83.709657 W, 270 m
(`prepare_nclt.to_local` / `from_local`). Frames: undistorted, upright, 640 x 480 (88 x 71 deg). The consumer GPS
reports no fix quality (no satellites / HDOP) and goes silent indoors; `gnss_rtk.txt` `err_m` is the distance to the
ground truth (evaluation only). `prepare_nclt.py` documents every file.

## Baselines

The baselines are built separately; `benchmark/run.py` finds them at these places:

| system | install | driver |
|---|---|---|
| ORB-SLAM3 | [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) in `third_party/ORB_SLAM3` with `scripts/baselines/orbslam3.patch` applied (bug fixes, PROTOCOL.md §5), Pangolin installed into `third_party/install` | `scripts/baselines/orbslam3_reloc.cc` |
| RTAB-Map | [introlab/rtabmap](https://github.com/introlab/rtabmap) installed into `third_party/install` | `scripts/baselines/rtabmap_reloc.cc` |
| MASt3R-SLAM | `bash scripts/baselines/install_mast3r_slam.sh` ([rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) at a pinned commit with `scripts/baselines/mast3r_slam.patch` applied: evaluation configuration, per-frame states, trials as new sessions in the map; into `third_party/MASt3R-SLAM` and `.venv-mast3r`) | `scripts/baselines/run_mast3r_slam.py` (`MAST3R_SLAM_DIR`, `MAST3R_SLAM_PY`) |
| VGGT-SLAM 2.0 | `bash scripts/baselines/install_vggt_slam.sh` (pinned commits, into `third_party/vggt_slam`) | `scripts/baselines/run_vggt_slam.py` |
| LingBot-Map | `bash scripts/baselines/install_lingbot_map.sh` (pinned commit and checkpoint, into `third_party/lingbot_map`) | `scripts/baselines/run_lingbot_map.py` |
| AMB3R-SLAM | `bash scripts/baselines/install_amb3r_slam.sh` (pinned commit, Python 3.9 micromamba environment, DA3 checkpoints; into `third_party/amb3r_slam`, or `AMB3R_ROOT`) | `scripts/baselines/run_amb3r_slam.py` (runs `amb3r_slam_driver.py` in its environment; `AMB3R_DIR`, `AMB3R_PY`) |

The two C++ drivers build with `cmake -S scripts/baselines -B scripts/baselines/build && cmake --build
scripts/baselines/build` (`-DTHIRD_PARTY=<dir>` for another `third_party/`; `rtabmap_reloc` is skipped when RTAB-Map
is not found). `scripts/baselines/run_baselines.py` runs ORB-SLAM3 and RTAB-Map on one map + query pair and scores
them like `benchmark/run.py` does.

## Adding a system

Write a runner that produces the same `result.json` fields (see `run.py`: the CROSS, baseline and concat runners, the
last for systems without map persistence), and add an entry to `configs/systems.yaml` with its setups, whether it uses odometry, and how it
reuses a map.
