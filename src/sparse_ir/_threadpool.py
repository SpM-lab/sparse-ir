# Copyright (C) 2020-2026 Satoshi Terasaki, Markus Wallerberger,
# Hiroshi Shinaoka, and others
# SPDX-License-Identifier: MIT
"""
ctypes bindings and owning handle wrapper for libsparseir thread pools.

Declares the ``spir_threadpool_*``, ``spir_sve_result_new_threadpool`` and
``spir_basis_new_threadpool`` entry points introduced in
SpM-lab/sparse-ir-rs#414, following ``pylibsparseir``'s pointer conventions.
"""
from ctypes import POINTER, Structure, byref, c_double, c_int, c_int32
import numbers
import weakref

from pylibsparseir import core as _core
from pylibsparseir import ctypes_wrapper as _ctypes_wrapper
from pylibsparseir.constants import (
    COMPUTATION_SUCCESS,
    SPIR_TWORK_FLOAT64X2,
)
from pylibsparseir.core import _lib

# Matches the 1..=1024 bound enforced by spir_threadpool_new in sparseir.h.
MAX_NTHREADS = 1024

# Reuse pylibsparseir's opaque pointer typedefs so ctypes pointer identity
# matches prototypes configured by pylibsparseir.core._setup_prototypes().
spir_kernel = _ctypes_wrapper.spir_kernel
spir_sve_result = _ctypes_wrapper.spir_sve_result
spir_basis = _ctypes_wrapper.spir_basis

if hasattr(_ctypes_wrapper, "spir_threadpool"):
    spir_threadpool = _ctypes_wrapper.spir_threadpool
else:
    class _spir_threadpool(Structure):
        _fields_ = []

    spir_threadpool = POINTER(_spir_threadpool)

_THREADPOOL_PTR = POINTER(spir_threadpool)
_KERNEL_PTR = POINTER(spir_kernel)
_SVE_PTR = POINTER(spir_sve_result)
_BASIS_PTR = POINTER(spir_basis)

# Exact prototypes from sparse-ir-capi/include/sparseir/sparseir.h (sparse-ir-rs#414).
THREADPOOL_PROTOTYPES = {
    "spir_threadpool_new": (
        _THREADPOOL_PTR,
        [c_int, POINTER(c_int)],
    ),
    "spir_threadpool_destroy": (
        None,
        [_THREADPOOL_PTR],
    ),
    "spir_threadpool_is_assigned": (
        c_int32,
        [_THREADPOOL_PTR],
    ),
    "spir_threadpool_get_num_threads": (
        c_int,
        [_THREADPOOL_PTR, POINTER(c_int)],
    ),
    "spir_sve_result_new_threadpool": (
        _SVE_PTR,
        [
            _KERNEL_PTR,
            c_double,
            c_int,
            c_int,
            c_int,
            _THREADPOOL_PTR,
            c_int,
            POINTER(c_int),
        ],
    ),
    "spir_basis_new_threadpool": (
        _BASIS_PTR,
        [
            c_int,
            c_double,
            c_double,
            c_double,
            _KERNEL_PTR,
            _SVE_PTR,
            c_int,
            _THREADPOOL_PTR,
            c_int,
            POINTER(c_int),
        ],
    ),
}


def _setup_threadpool_prototypes(lib=_lib):
    """Ensure argtypes/restype are declared for every thread-pool symbol on ``lib``."""
    for name, (restype, argtypes) in THREADPOOL_PROTOTYPES.items():
        if not hasattr(lib, name):
            continue
        func = getattr(lib, name)
        if getattr(func, "argtypes", None) is None:
            func.restype = restype
            func.argtypes = list(argtypes)


_setup_threadpool_prototypes(_lib)


def has_threadpool_support(lib=_lib) -> bool:
    """True if ``lib`` exposes the spir_threadpool C API (sparse-ir-rs#414+)."""
    return all(hasattr(lib, name) for name in THREADPOOL_PROTOTYPES)


def _require_threadpool_support(lib=_lib):
    if not has_threadpool_support(lib):
        missing = [name for name in THREADPOOL_PROTOTYPES if not hasattr(lib, name)]
        raise RuntimeError(
            "The loaded libsparseir does not support thread pools "
            f"(missing {', '.join(missing)}); upgrade pylibsparseir to a build "
            "that includes SpM-lab/sparse-ir-rs#414."
        )


def validate_nthreads(nthreads) -> int:
    """Validate ``nthreads`` and return a Python ``int`` in ``1..=1024``."""
    if isinstance(nthreads, bool) or not isinstance(nthreads, numbers.Integral):
        raise TypeError(
            f"nthreads must be an integer, got {nthreads!r}"
        )
    n = int(nthreads)
    if n <= 0 or n > MAX_NTHREADS:
        raise ValueError(
            f"nthreads must be in 1..{MAX_NTHREADS}, got {n!r}"
        )
    return n


def _check_status(status: int, message: str):
    if status != COMPUTATION_SUCCESS:
        raise RuntimeError(f"{message}: status {status}")


def _adopt_handle(handle_cls_name: str, raw, lib_override):
    """Adopt a raw C pointer into pylibsparseir's owning handle when available."""
    if lib_override is None:
        handle_cls = getattr(_core, handle_cls_name, None)
        if handle_cls is not None:
            return handle_cls(raw)
    return raw


class ThreadPool:
    """Internal owning wrapper for a ``spir_threadpool`` handle.

    This class is a private implementation detail of the ``nthreads`` support
    on SVE and basis constructors, not part of the public ``sparse_ir`` API.
    It supports the context-manager protocol for deterministic destruction and
    registers a ``weakref.finalize`` guard so the underlying C pool is still
    destroyed if ``close()`` is not called.
    """

    __slots__ = ("_raw", "_lib", "_finalizer", "__weakref__")

    def __init__(self, num_threads: int, *, _lib_override=None):
        n = validate_nthreads(num_threads)
        lib = _lib if _lib_override is None else _lib_override
        _require_threadpool_support(lib)
        _setup_threadpool_prototypes(lib)

        status = c_int()
        raw = lib.spir_threadpool_new(c_int(n), byref(status))
        if status.value != COMPUTATION_SUCCESS:
            if raw:
                lib.spir_threadpool_destroy(raw)
            _check_status(status.value, "Failed to create thread pool")
        if not raw:
            raise RuntimeError("Failed to create thread pool: null handle")

        self._raw = raw
        self._lib = lib
        self._finalizer = weakref.finalize(self, lib.spir_threadpool_destroy, raw)

    @property
    def _as_parameter_(self):
        if not self._finalizer.alive:
            raise ValueError("ThreadPool has already been destroyed")
        return self._raw

    @property
    def closed(self) -> bool:
        """True once the thread pool has been destroyed."""
        return not self._finalizer.alive

    @property
    def is_assigned(self) -> bool:
        """True if the underlying C pointer is non-null and not yet destroyed."""
        if not self._finalizer.alive:
            return False
        return bool(self._lib.spir_threadpool_is_assigned(self._raw))

    @property
    def num_threads(self) -> int:
        """Number of worker threads owned by this pool."""
        if not self._finalizer.alive:
            raise ValueError("ThreadPool has already been destroyed")
        n = c_int()
        status = self._lib.spir_threadpool_get_num_threads(self._raw, byref(n))
        _check_status(status, "Failed to get thread pool size")
        return n.value

    def close(self):
        """Destroy the thread pool now.  Idempotent."""
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __bool__(self) -> bool:
        return self._finalizer.alive


def sve_result_new_threadpool(
    kernel,
    epsilon: float,
    *,
    lmax=None,
    n_gauss=None,
    twork=None,
    pool: ThreadPool,
    nthreads: int,
    _lib_override=None,
):
    """Create an SVE result using ``spir_sve_result_new_threadpool``."""
    n = validate_nthreads(nthreads)
    lib = _lib if _lib_override is None else _lib_override
    _require_threadpool_support(lib)
    _setup_threadpool_prototypes(lib)

    if lmax is None:
        lmax = -1
    if n_gauss is None:
        n_gauss = -1
    if twork is None:
        twork = SPIR_TWORK_FLOAT64X2

    status = c_int()
    raw = lib.spir_sve_result_new_threadpool(
        kernel,
        c_double(epsilon),
        c_int(lmax),
        c_int(n_gauss),
        c_int(twork),
        pool,
        c_int(n),
        byref(status),
    )
    if status.value != COMPUTATION_SUCCESS:
        if raw:
            lib.spir_sve_result_release(raw)
        _check_status(status.value, "Failed to create SVE result")
    if not raw:
        raise RuntimeError("Failed to create SVE result: null handle")
    return _adopt_handle("SVEResultHandle", raw, _lib_override)


def basis_new_threadpool(
    statistics: int,
    beta: float,
    omega_max: float,
    epsilon: float,
    kernel,
    sve,
    max_size: int,
    *,
    pool: ThreadPool,
    nthreads: int,
    _lib_override=None,
):
    """Create a finite-temperature basis using ``spir_basis_new_threadpool``."""
    n = validate_nthreads(nthreads)
    lib = _lib if _lib_override is None else _lib_override
    _require_threadpool_support(lib)
    _setup_threadpool_prototypes(lib)

    status = c_int()
    raw = lib.spir_basis_new_threadpool(
        c_int(statistics),
        c_double(beta),
        c_double(omega_max),
        c_double(epsilon),
        kernel,
        sve,
        c_int(max_size),
        pool,
        c_int(n),
        byref(status),
    )
    if status.value != COMPUTATION_SUCCESS:
        if raw:
            lib.spir_basis_release(raw)
        _check_status(status.value, "Failed to create basis")
    if not raw:
        raise RuntimeError("Failed to create basis: null handle")
    return _adopt_handle("BasisHandle", raw, _lib_override)
