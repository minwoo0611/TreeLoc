---
venue: ICRA
year: 2026
repo: minwoo0611__TreeLoc
url: https://github.com/minwoo0611/TreeLoc
commit: 28e898e
paper: "TreeLoc: 6-DoF LiDAR Global Localization in Forests via Inter-Tree Geometric Matching"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh
base_image: ubuntu:22.04
gpu_required: "no"
data: bundled (oxford_single_evo, 2335 tree-map frames, 77 MB)
demo: runs tree_localization_main on the bundled Oxford Forest Evo sequence (intra-session place recognition + 3/6-DoF pose recovery) and checks Recall@1
run_command: docker build -t osrr/minwoo0611__treeloc:demo . && docker run --rm --cpus=3 -e OMP_NUM_THREADS=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/minwoo0611__treeloc:demo
result: success
result_detail: "Oxford Evo (bundled): 1715 queries, Recall@1 0.9114, max F1 0.9630, AUC 0.9908 vs paper Table I 0.907/0.966/0.992; Success_6dof 0.9615, 6-DoF err 0.087 m / 0.43 deg; 19 ms/frame matching on 3 CPUs"
fixes: none needed in upstream code; added Dockerfile (Release build, libomp-dev, non-root user) and demo wrapper with result line
image_size: 636 MB
build_minutes: 1
work_minutes: 20
date: "2026-12-18"
---

## Summary

TreeLoc is a learning-free C++17 (Eigen, OpenMP) LiDAR global localization method for forests that works on
tree-level observations. The repository ships the Oxford Forest "Evo" sequence already converted to its
input format, and the main executable runs the paper's intra-session evaluation. It built on the first try in
an Ubuntu 22.04 image and ran in about 35 s on 3 CPUs. Recall@1, max F1 and AUC match the paper's Table I Evo
column to within about 0.004 (0.9114/0.9630/0.9908 vs 0.907/0.966/0.992). Result: success.

## Repository

- HEAD 28e898e ("Update acknowledgements in README.md"); plain CMake project, no ROS, no GPU, no neural networks.
- Inputs: `trajectory.txt` (timestamp x y z qx qy qz qw) and `TreeManagerState_<i>.csv` per frame (tree axis,
  location, DBH), produced upstream by RealtimeTrees from Oxford Forest recordings.
- Evaluation (`src/app.cpp`): for each query frame, the candidates are the frames at least 50 indices older. A query
  counts if a candidate lies within 10 m. The pipeline is TDH chi-squared retrieval (top 100), then triangle-hash
  verification, then 2D alignment and 6-DoF lift.
- The upstream `.gitignore` is `*` plus whitelist entries, so the added replication files show as ignored, not
  untracked. They have to be added with `git add -f`.

## Steps

1. Read README, CMakeLists.txt, config/default.yaml and src/app.cpp. Dependencies are only Eigen3 and OpenMP, and
   the data is bundled (77 MB).
2. Wrote `Dockerfile` (ubuntu:22.04, build-essential, cmake, libeigen3-dev, libomp-dev; `cmake --build -j3` via
   `ARG JOBS=3`; non-root `USER treeloc`), `.dockerignore` (build/, .git) and `docker/run_demo.sh`. The script
   tees output to a mktemp dir (or `$TREELOC_OUT`), parses `Recall@1` and `Total Evaluated`, and prints
   `[demo] RESULT: PASS|FAIL` with threshold `TREELOC_MIN_RECALL=0.5`.
3. `docker build --progress=plain` succeeded at the first attempt (compile about 5 s, about 1 min total including
   apt). There were no
   compiler warnings, only apt man-page notices.
4. Ran with `--cpus=3 -e OMP_NUM_THREADS=3 -e NVIDIA_VISIBLE_DEVICES=void` (the host GPU is unavailable and none is
   needed). The demo ran as non-root user and gave PASS in 35 s wall time.
5. Compared with the arXiv version of the paper (2602.01501): Table I, Oxford (Evo), TreeLoc row R@1 0.907,
   F1 0.966, AUC 0.992. The protocol is the same: 10 m threshold, 50 most recent queries excluded.

Resource limits: every container ran with `--cpus=3`; the build used `-j3` (`ARG JOBS=3`).

## Result

```
Descriptor construction time: 1168 ms
Recall@100% Precision: 0.239923
Average Translation Error: 0.0426m
Average Z Error: 0.0813m
Average Yaw Error: 0.0356 degrees
Average Roll Error: 0.2767 degrees
Average Pitch Error: 0.2641 degrees
Max F1 Score: 0.9630
AUC Score: 0.9908
Recall@1: 0.9114
Success_3dof@1: 0.9971
Success2_3dof@1: 1.0000
Success_6dof: 0.9615
Success2_6dof: 0.9789
Average Translation Error (6dof): 0.0871m
Average Rotation Error (6dof): 0.4270 degrees
True Positives: 1563
Total Evaluated: 1715
Number of cases with valid candidates (≤10.0000m): 1715
Percentage of cases with valid candidates: 73.4475%
Descriptor construction time: 0.5002 ms per frame.
Total matching time per frame: 0.0190 seconds.
[demo] exit code 0, wall time 35 s, output in <mktemp dir>/treeloc_output.txt
[demo] RESULT: PASS (queries=1715, Recall@1=0.9114, Success_6dof=0.9615, threshold 0.5)
```

| Metric (Oxford Evo) | Paper Table I | Replication |
|---|---|---|
| Recall@1 | 0.907 | 0.9114 |
| max F1 | 0.966 | 0.9630 |
| AUC | 0.992 | 0.9908 |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/minwoo0611__TreeLoc.git
cd minwoo0611__TreeLoc
docker build -t osrr/minwoo0611__treeloc:demo .
docker run --rm --cpus=3 -e OMP_NUM_THREADS=3 osrr/minwoo0611__treeloc:demo
# own data in TreeLoc format:
docker run --rm -v <data>:/data:ro osrr/minwoo0611__treeloc:demo \
    /treeloc/build/tree_localization_main /data /treeloc/config/default.yaml
```

## Limitations / notes

- Only the bundled Evo sequence was evaluated. The paper's other sequences (Oxford Stein, Wild-Places, and others)
  and the multi-session experiments are not bundled; multi-session support is still a README TODO. The
  6-DoF success and error numbers that the program prints have no Evo counterpart in the paper (Table III reports
  Stein and Wild-Places K-04), so they were not compared.
- The small differences from Table I (+0.004 R@1, -0.003 F1, -0.001 AUC) could come from the released code or
  config differing slightly from the paper version. OpenMP scheduling only affects the timings, not the results.
- Timing: 19 ms/frame matching, measured in our container on 3 CPU cores.
- The RealtimeTrees tree-extraction front end (raw LiDAR to CSV) is not part of this repository and was not run.
- The upstream `.gitignore` ignores all new files, so the PR branch needs `git add -f`.

## Reviewer note (2026-12-18)
Verified: the run log prints Max F1 0.9630, AUC 0.9908, Recall@1 0.9114 and `[demo] RESULT: PASS (queries=1715 ...)`. The paper values were checked independently against arXiv 2602.01501v3 (HTML), Table I, Oxford (Evo), TreeLoc row: R@1 0.907, F1 0.966, AUC 0.992; protocol 10 m threshold (Sec. IV-A) and 50 most recent queries excluded (Sec. IV-B). The paper's core method ran on its own bundled data and matched within 0.004, so success stands. Scope: one sequence (Evo) of Table I only; Stein/Wild-Places and the multi-session experiments were not run.
