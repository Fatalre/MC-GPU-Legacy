# Installation

## Tested configuration

Ubuntu 26.04.1 LTS, MATLAB R2025b, Parallel Computing Toolbox, NVIDIA driver 580.196.11, CUDA toolkit 12.4.131, GCC/G++ 13; Ryzen 7 5700X, Quadro M6000 (12 GiB) and M4000 (8 GiB), both compute capability 5.2. This is a tested configuration, not a minimum-version guarantee. MATLAB warns that future releases will remove SM 5.2 support. Retain the tested toolchain for reproducibility.

## Install from source

~~~bash
git clone https://github.com/Fatalre/MC-GPU-Legacy.git
cd MC-GPU-Legacy
mkdir -p results checkpoints
nvidia-smi
nvcc --version
g++-13 --version
./build_cuda.sh
~~~

Private repository access is required while development remains private. Run as a regular user; MATLAB must be installed and licensed separately. Python 3 on PATH and MATLAB JVM are required for checkpoints on Linux. CPU-only use needs no CUDA build; GPU arrayfun needs MATLAB's GPU support but not the external build. PTX and native benchmarks require the build.

The script uses NVCC (default nvcc) and CUDAHOSTCXX (default /usr/bin/g++-13). It creates bin/mc_cuda9 and strict/fma PTX compiled for Maxwell. Keep a toolkit capable of targeting SM 5.2; do not infer the toolkit version from the CUDA version shown in nvidia-smi.

~~~bash
cd matlab
matlab -batch "disp(version); disp(gpuDeviceTable)"
matlab -batch "test_rk4nine_v03"
matlab -batch "test_mc_run_v08"
~~~

The last test requires two available GPUs and a built PTX. Close any existing process pool before multi-GPU use. See [verification](numerical_verification.md). Results and checkpoints are ignored by Git, so directories must be created after cloning.

## Troubleshooting

- NVML mismatch: compare loaded driver and installed packages; coordinate a reboot if updates require it.
- Missing PTX: run build_cuda.sh and check bin/.
- GLIBCXX mismatch launching the native executable from MATLAB: the native benchmark isolates the child with env -u LD_LIBRARY_PATH. Do not replace MATLAB's bundled libraries.
- GPU support warning for SM 5.2: expected in the tested MATLAB release; test before upgrading.
