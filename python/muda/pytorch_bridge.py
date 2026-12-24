"""PyTorch & ctypes bridge for compiling and executing CUDA C++ (.cu) extensions on Apple Silicon via MUDA."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


def cuda_home() -> Path:
    """Resolve the active MUDA CUDA_HOME directory."""
    env_home = os.environ.get("MUDA_CUDA_HOME") or os.environ.get("CUDA_HOME")
    if env_home and Path(env_home).is_dir():
        return Path(env_home).resolve()

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "release" / "cuda-home",
        repo_root / "build" / "debug" / "cuda-home",
        repo_root / "build" / "asan" / "cuda-home",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate MUDA cuda-home directory. Set MUDA_CUDA_HOME or build the muda_cuda_home target."
    )


def _prepend_unique_path(env_key: str, directory: str) -> None:
    existing = [p for p in os.environ.get(env_key, "").split(os.pathsep) if p]
    if directory in existing:
        existing.remove(directory)
    os.environ[env_key] = os.pathsep.join([directory, *existing])


def configure_environment() -> Dict[str, str]:
    """Configure process environment variables (CUDA_HOME, PATH, DYLD_LIBRARY_PATH) for MUDA."""
    home = cuda_home()
    bin_dir = str(home / "bin")
    lib_dir = str(home / "lib")

    os.environ["CUDA_HOME"] = str(home)
    os.environ["CUDA_PATH"] = str(home)
    _prepend_unique_path("PATH", bin_dir)
    _prepend_unique_path("DYLD_LIBRARY_PATH", lib_dir)

    return {
        "CUDA_HOME": str(home),
        "CUDA_PATH": str(home),
        "BIN_DIR": bin_dir,
        "LIB_DIR": lib_dir,
        "INCLUDE_DIR": str(home / "include"),
    }


class MudaRuntimeBindings:
    """Thin ctypes wrapper around MUDA's libcudart.dylib and libcublas.dylib."""

    cudaMemcpyHostToDevice = 1
    cudaMemcpyDeviceToHost = 2
    CUBLAS_OP_N = 0
    CUBLAS_OP_T = 1

    def __init__(self, home: Optional[Path] = None) -> None:
        self.home = home or cuda_home()
        lib_dir = self.home / "lib"

        # Load libcuda.dylib first with RTLD_GLOBAL so RuntimeContext singleton is shared.
        self.libcuda = ctypes.CDLL(str(lib_dir / "libcuda.dylib"), mode=ctypes.RTLD_GLOBAL)
        self.libcudart = ctypes.CDLL(str(lib_dir / "libcudart.dylib"), mode=ctypes.RTLD_GLOBAL)
        self.libcublas = ctypes.CDLL(str(lib_dir / "libcublas.dylib"), mode=ctypes.RTLD_GLOBAL)

        self.libcudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.libcudart.cudaMalloc.restype = ctypes.c_int

        self.libcudart.cudaFree.argtypes = [ctypes.c_void_p]
        self.libcudart.cudaFree.restype = ctypes.c_int

        self.libcudart.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.libcudart.cudaMemcpy.restype = ctypes.c_int

        self.libcudart.cudaDeviceSynchronize.argtypes = []
        self.libcudart.cudaDeviceSynchronize.restype = ctypes.c_int

        self.libcublas.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.libcublas.cublasCreate_v2.restype = ctypes.c_int

        self.libcublas.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
        self.libcublas.cublasDestroy_v2.restype = ctypes.c_int

        self.libcublas.cublasSgemm_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self.libcublas.cublasSgemm_v2.restype = ctypes.c_int

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        err = self.libcudart.cudaMalloc(ctypes.byref(ptr), nbytes)
        if err != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed with error {err}")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            err = self.libcudart.cudaFree(ptr)
            if err != 0:
                raise RuntimeError(f"cudaFree failed with error {err}")

    def copy_to_device(self, dst_dev: ctypes.c_void_p, src_host_ptr: int, nbytes: int) -> None:
        err = self.libcudart.cudaMemcpy(
            dst_dev,
            ctypes.c_void_p(src_host_ptr),
            nbytes,
            self.cudaMemcpyHostToDevice,
        )
        if err != 0:
            raise RuntimeError(f"cudaMemcpy(H2D) failed with error {err}")

    def copy_to_host(self, dst_host_ptr: int, src_dev: ctypes.c_void_p, nbytes: int) -> None:
        err = self.libcudart.cudaMemcpy(
            ctypes.c_void_p(dst_host_ptr),
            src_dev,
            nbytes,
            self.cudaMemcpyDeviceToHost,
        )
        if err != 0:
            raise RuntimeError(f"cudaMemcpy(D2H) failed with error {err}")

    def synchronize(self) -> None:
        err = self.libcudart.cudaDeviceSynchronize()
        if err != 0:
            raise RuntimeError(f"cudaDeviceSynchronize failed with error {err}")


class MudaCudaExtension:
    """Represents a compiled `.cu` shared library extension loaded into Python/PyTorch."""

    def __init__(self, name: str, dylib_path: Path, runtime: MudaRuntimeBindings) -> None:
        self.name = name
        self.dylib_path = dylib_path
        self.runtime = runtime
        self.lib = ctypes.CDLL(str(dylib_path), mode=ctypes.RTLD_GLOBAL)

    def __getattr__(self, item: str):
        return getattr(self.lib, item)


def compile_cuda_extension(
    name: str,
    cu_source: Union[str, Path],
    extra_cflags: Optional[Sequence[str]] = None,
    build_dir: Optional[Union[str, Path]] = None,
) -> MudaCudaExtension:
    """
    Compile a CUDA `.cu` source file or inline CUDA C++ source string into a macOS `.dylib`
    using MUDA's `nvcc`/`mudac` compiler driver and load it for use with PyTorch tensors.
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid CUDA extension name: {name!r}")

    configure_environment()
    home = cuda_home()
    runtime = MudaRuntimeBindings(home)
    nvcc_bin = home / "bin" / "nvcc"
    if not nvcc_bin.exists():
        nvcc_bin = home / "bin" / "mudac"

    is_source_file = isinstance(cu_source, Path) or (
        isinstance(cu_source, str) and "\n" not in cu_source and Path(cu_source).exists()
    )
    if is_source_file:
        src_path: Optional[Path] = Path(cu_source).resolve()
        src_bytes = src_path.read_bytes()
    else:
        src_path = None
        src_bytes = str(cu_source).encode("utf-8")

    hasher = hashlib.sha256()
    hasher.update(src_bytes)
    if extra_cflags:
        hasher.update(b"\0")
        for flag in extra_cflags:
            hasher.update(str(flag).encode("utf-8"))
            hasher.update(b"\0")
    digest = hasher.hexdigest()[:16]

    if build_dir is None:
        cache_root = Path(tempfile.gettempdir()) / f"muda_torch_ext_{os.getuid()}"
        cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(cache_root, 0o700)
        out_dir = cache_root / f"{name}_{digest}"
    else:
        out_dir = Path(build_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    if src_path is None:
        src_path = out_dir / f"{name}.cu"
        if not src_path.exists():
            tmp_src_fd, tmp_src_name = tempfile.mkstemp(prefix=f"{name}_", suffix=".cu", dir=out_dir)
            try:
                with os.fdopen(tmp_src_fd, "wb") as tmp_src_f:
                    tmp_src_f.write(src_bytes)
                os.replace(tmp_src_name, src_path)
            except BaseException:
                if os.path.exists(tmp_src_name):
                    os.unlink(tmp_src_name)
                raise

    dylib_path = out_dir / f"lib{name}.dylib"
    if dylib_path.exists():
        return MudaCudaExtension(name=name, dylib_path=dylib_path, runtime=runtime)

    tmp_dylib_fd, tmp_dylib_name = tempfile.mkstemp(prefix=f"lib{name}_", suffix=".dylib", dir=out_dir)
    os.close(tmp_dylib_fd)
    tmp_dylib_path = Path(tmp_dylib_name)

    cmd: List[str] = [
        str(nvcc_bin),
        "-shared",
        "-fPIC",
        "-O2",
        f"-I{home / 'include'}",
        str(src_path),
        "-o",
        str(tmp_dylib_path),
    ]
    if extra_cflags:
        cmd.extend(extra_cflags)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp_dylib_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"MUDA nvcc failed to compile CUDA extension '{name}' (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    os.replace(tmp_dylib_path, dylib_path)
    return MudaCudaExtension(name=name, dylib_path=dylib_path, runtime=runtime)


_DEFAULT_RUNTIME: Optional["MudaRuntimeBindings"] = None
_CUBLAS_HANDLE: Optional[ctypes.c_void_p] = None


def _get_default_runtime_and_cublas_handle() -> Tuple["MudaRuntimeBindings", ctypes.c_void_p]:
    global _DEFAULT_RUNTIME, _CUBLAS_HANDLE
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = MudaRuntimeBindings()
    if _CUBLAS_HANDLE is None:
        handle = ctypes.c_void_p()
        status = _DEFAULT_RUNTIME.libcublas.cublasCreate_v2(ctypes.byref(handle))
        if status != 0:
            raise RuntimeError(f"cublasCreate_v2 failed with status {status}")
        _CUBLAS_HANDLE = handle
    return _DEFAULT_RUNTIME, _CUBLAS_HANDLE


def muda_cublas_matmul(a_tensor, b_tensor):
    """
    Execute matrix multiplication C = A @ B on 2D float32 PyTorch tensors using MUDA's
    Apple Silicon Metal-backed cuBLAS (`cublasSgemm_v2`).
    """
    import torch

    if a_tensor.ndim != 2 or b_tensor.ndim != 2:
        raise ValueError("muda_cublas_matmul expects 2D tensors")
    if a_tensor.shape[1] != b_tensor.shape[0]:
        raise ValueError(f"Incompatible shapes: {a_tensor.shape} and {b_tensor.shape}")

    a_contig = a_tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    b_contig = b_tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    m, k = a_contig.shape
    _, n = b_contig.shape
    if m == 0 or k == 0 or n == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=a_tensor.device)
    c_contig = torch.empty((m, n), dtype=torch.float32, device="cpu")

    rt, handle = _get_default_runtime_and_cublas_handle()
    bytes_a = a_contig.numel() * 4
    bytes_b = b_contig.numel() * 4
    bytes_c = c_contig.numel() * 4

    d_a = ctypes.c_void_p()
    d_b = ctypes.c_void_p()
    d_c = ctypes.c_void_p()
    try:
        d_a = rt.malloc(bytes_a)
        d_b = rt.malloc(bytes_b)
        d_c = rt.malloc(bytes_c)
        rt.copy_to_device(d_a, a_contig.data_ptr(), bytes_a)
        rt.copy_to_device(d_b, b_contig.data_ptr(), bytes_b)

        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        # Row-major C(m, n) = A(m, k) @ B(k, n) <=> Column-major C^T(n, m) = B^T(n, k) @ A^T(k, m)
        status = rt.libcublas.cublasSgemm_v2(
            handle,
            rt.CUBLAS_OP_N,
            rt.CUBLAS_OP_N,
            n,
            m,
            k,
            ctypes.byref(alpha),
            d_b,
            n,
            d_a,
            k,
            ctypes.byref(beta),
            d_c,
            n,
        )
        if status != 0:
            raise RuntimeError(f"cublasSgemm_v2 failed with status {status}")

        rt.synchronize()
        rt.copy_to_host(c_contig.data_ptr(), d_c, bytes_c)
    finally:
        rt.free(d_c)
        rt.free(d_b)
        rt.free(d_a)

    return c_contig.to(device=a_tensor.device)

