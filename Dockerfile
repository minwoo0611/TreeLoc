# TreeLoc (ICRA 2026): learning-free 6-DoF LiDAR global localization in forests.
# CPU-only C++17 / Eigen / OpenMP build; runs the bundled oxford_single_evo evaluation.
#
# Build:   docker build -t osrr/minwoo0611__treeloc:demo .
#
# Run the demo (bundled oxford_single_evo, 2335 tree-map frames, revisit evaluation):
#          docker run --rm --cpus=3 -e OMP_NUM_THREADS=3 osrr/minwoo0611__treeloc:demo
#   Prints TreeLoc's summary (Recall@1, Success_3dof/6dof, errors, timing) and ends with
#   "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
#
# Run on your own TreeLoc-format dataset (trajectory.txt + TreeManagerState_<i>.csv):
#          docker run --rm -v /path/to/dataset:/data:ro osrr/minwoo0611__treeloc:demo \
#              /treeloc/build/tree_localization_main /data /treeloc/config/default.yaml
#
# Build parallelism can be capped with --build-arg JOBS=<n> (default 3).

FROM ubuntu:22.04

ARG JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libeigen3-dev libomp-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /treeloc
WORKDIR /treeloc

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j"${JOBS}"

RUN useradd --create-home --uid 1000 treeloc
USER treeloc

CMD ["/treeloc/docker/run_demo.sh"]
