# Source this file; a private toolchain is optional until it has been installed.
# Keep the Python venv separate. Never add CUDA's driver-stub directory to PATHs.
quarot_toolchain_root="${QUAROT_TOOLCHAIN_ROOT:-$HOME/quarot-toolchain}"
if [[ ! -f "$quarot_toolchain_root/.quarot-toolchain-ready" ]]; then
    if [[ -n "${QUAROT_TOOLCHAIN_ROOT:-}" ]]; then
        printf 'Private toolchain is not ready: %s\n' "$quarot_toolchain_root" >&2
        return 1
    fi
    return 0
fi
for quarot_executable in nvcc x86_64-conda-linux-gnu-gcc x86_64-conda-linux-gnu-g++; do
    if [[ ! -x "$quarot_toolchain_root/bin/$quarot_executable" ]]; then
        printf 'Missing private compiler: %s/bin/%s\n' "$quarot_toolchain_root" "$quarot_executable" >&2
        return 1
    fi
done
export CUDA_HOME="$quarot_toolchain_root"
export CC="$quarot_toolchain_root/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$quarot_toolchain_root/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export NVCC_CCBIN="$CC"
export PATH="$quarot_toolchain_root/bin:$PATH"
# NVIDIA's 12.8 Conda packages put architecture-specific headers/libraries under
# targets/. Match their activation paths without switching the Python interpreter.
quarot_cuda_target="$quarot_toolchain_root/targets/x86_64-linux"
export CPATH="$quarot_cuda_target/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$quarot_cuda_target/lib:$quarot_toolchain_root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -I$quarot_cuda_target/include"
export CPPFLAGS="${CPPFLAGS:-} -I$quarot_cuda_target/include"
export CFLAGS="${CFLAGS:-} -I$quarot_cuda_target/include"
export CXXFLAGS="${CXXFLAGS:-} -I$quarot_cuda_target/include"
export LDFLAGS="${LDFLAGS:-} -L$quarot_cuda_target/lib"
# Ensure the matching C++ runtime is loaded before Torch. The toolkit libraries
# are pinned alongside cu128; this exact environment is used by every backend.
export LD_LIBRARY_PATH="$quarot_toolchain_root/lib:$quarot_cuda_target/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
