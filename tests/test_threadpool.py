# Copyright (C) 2020-2026 Satoshi Terasaki, Markus Wallerberger,
# Hiroshi Shinaoka, and others
# SPDX-License-Identifier: MIT
"""
Tests for thread-pool SVE / basis construction (SpM-lab/sparse-ir-rs#414).
"""
from ctypes import POINTER, byref, c_double, c_int, c_int32, c_void_p
import gc
import sys

import numpy as np
import pytest

import sparse_ir
from pylibsparseir.constants import (
    COMPUTATION_SUCCESS,
    INTERNAL_ERROR,
    INVALID_ARGUMENT,
    SPIR_STATISTICS_FERMIONIC,
)
from pylibsparseir.core import _lib, basis_get_svals
from sparse_ir import _threadpool as tp

requires_threadpool = pytest.mark.skipif(
    not tp.has_threadpool_support(),
    reason=(
        "loaded libsparseir does not expose spir_threadpool_* "
        "(requires a pylibsparseir build including SpM-lab/sparse-ir-rs#414)"
    ),
)


# ---------------------------------------------------------------------------
# Prototype declarations & parameter validation (run on all libsparseir builds)
# ---------------------------------------------------------------------------

def test_threadpool_prototype_table_matches_c_header():
    """All six C API entry points are declared with the exact arity from sparseir.h."""
    expected_arities = {
        "spir_threadpool_new": 2,
        "spir_threadpool_destroy": 1,
        "spir_threadpool_is_assigned": 1,
        "spir_threadpool_get_num_threads": 2,
        "spir_sve_result_new_threadpool": 8,
        "spir_basis_new_threadpool": 10,
    }
    assert set(tp.THREADPOOL_PROTOTYPES) == set(expected_arities)
    for name, arity in expected_arities.items():
        restype, argtypes = tp.THREADPOOL_PROTOTYPES[name]
        assert len(argtypes) == arity, f"{name}: expected {arity} args"
        if name == "spir_threadpool_destroy":
            assert restype is None
        else:
            assert restype is not None

    # Check scalar and pointer parameter types on the two *_threadpool constructors.
    _, sve_args = tp.THREADPOOL_PROTOTYPES["spir_sve_result_new_threadpool"]
    assert sve_args[0] is tp._KERNEL_PTR
    assert sve_args[1] is c_double
    assert sve_args[2:5] == [c_int, c_int, c_int]
    assert sve_args[5] is tp._THREADPOOL_PTR
    assert sve_args[6] is c_int
    assert sve_args[7] is POINTER(c_int)

    _, basis_args = tp.THREADPOOL_PROTOTYPES["spir_basis_new_threadpool"]
    assert basis_args[0] is c_int
    assert basis_args[1:4] == [c_double, c_double, c_double]
    assert basis_args[4] is tp._KERNEL_PTR
    assert basis_args[5] is tp._SVE_PTR
    assert basis_args[6] is c_int
    assert basis_args[7] is tp._THREADPOOL_PTR
    assert basis_args[8] is c_int
    assert basis_args[9] is POINTER(c_int)

    assert tp.THREADPOOL_PROTOTYPES["spir_threadpool_is_assigned"][0] is c_int32


@pytest.mark.parametrize("bad", [0, -1, -100, tp.MAX_NTHREADS + 1, 10**18])
def test_invalid_nthreads_value_raises(bad):
    kernel = sparse_ir.LogisticKernel(10.0)
    with pytest.raises(ValueError, match="nthreads"):
        tp.ThreadPool(bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.SVEResult(kernel, 1e-6, nthreads=bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.compute(kernel, 1e-6, nthreads=bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.compute_sve(kernel, 1e-6, nthreads=bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.FiniteTempBasis("F", 10.0, 1.0, 1e-6, nthreads=bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.finite_temp_bases(10.0, 1.0, 1e-6, nthreads=bad)
    with pytest.raises(ValueError, match="nthreads"):
        sparse_ir.FiniteTempBasisSet(10.0, 1.0, 1e-6, nthreads=bad)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), 1.5, "4"])
def test_invalid_nthreads_type_raises(bad):
    kernel = sparse_ir.LogisticKernel(10.0)
    with pytest.raises(TypeError, match="nthreads"):
        tp.ThreadPool(bad)
    with pytest.raises(TypeError, match="nthreads"):
        sparse_ir.SVEResult(kernel, 1e-6, nthreads=bad)
    with pytest.raises(TypeError, match="nthreads"):
        sparse_ir.FiniteTempBasis("F", 10.0, 1.0, 1e-6, nthreads=bad)


def test_validate_nthreads_rejects_none():
    with pytest.raises(TypeError, match=r"^nthreads must be an integer, got None$"):
        tp.validate_nthreads(None)


def test_nthreads_none_matches_default_serial():
    """Explicit nthreads=None uses the serial path identically to omitting it."""
    beta, wmax, eps = 10.0, 1.0, 1e-6
    ref = sparse_ir.FiniteTempBasis("F", beta, wmax, eps)
    got = sparse_ir.FiniteTempBasis("F", beta, wmax, eps, nthreads=None)
    assert got.size == ref.size
    np.testing.assert_array_equal(got.s, ref.s)

    sve_ref = sparse_ir.compute(sparse_ir.LogisticKernel(10.0), eps)
    sve_got = sparse_ir.compute(sparse_ir.LogisticKernel(10.0), eps, nthreads=None)
    np.testing.assert_array_equal(sve_got.s, sve_ref.s)

    f_basis, b_basis = sparse_ir.finite_temp_bases(beta, wmax, eps, nthreads=None)
    np.testing.assert_array_equal(f_basis.s, ref.s)
    np.testing.assert_array_equal(b_basis.s, ref.s)

    bset = sparse_ir.FiniteTempBasisSet(beta, wmax, eps, nthreads=None)
    np.testing.assert_array_equal(bset.basis_f.s, ref.s)


def test_missing_symbols_raises_clear_error():
    class _EmptyLib:
        pass

    assert not tp.has_threadpool_support(_EmptyLib())
    with pytest.raises(RuntimeError, match="spir_threadpool_new"):
        tp.ThreadPool(2, _lib_override=_EmptyLib())


# ---------------------------------------------------------------------------
# Mock-lib lifecycle & error-mapping tests (run on all libsparseir builds)
# ---------------------------------------------------------------------------

class _FakeCFunc:
    def __init__(self, impl):
        self._impl = impl
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._impl(*args)


class _FakeThreadPoolLib:
    """In-memory stub of the six spir_threadpool_* C functions."""

    def __init__(self, *, new_status=COMPUTATION_SUCCESS,
                 sve_status=COMPUTATION_SUCCESS,
                 basis_status=COMPUTATION_SUCCESS,
                 return_null_pool=False,
                 return_null_sve=False,
                 return_null_basis=False):
        self.destroyed = []
        self.calls = []
        self._next_handle = 100
        self._pool_sizes = {}
        self._new_status = new_status
        self._sve_status = sve_status
        self._basis_status = basis_status
        self._return_null_pool = return_null_pool
        self._return_null_sve = return_null_sve
        self._return_null_basis = return_null_basis

        self.spir_threadpool_new = _FakeCFunc(self._pool_new)
        self.spir_threadpool_destroy = _FakeCFunc(self._pool_destroy)
        self.spir_threadpool_is_assigned = _FakeCFunc(self._pool_is_assigned)
        self.spir_threadpool_get_num_threads = _FakeCFunc(self._pool_get_num_threads)
        self.spir_sve_result_new_threadpool = _FakeCFunc(self._sve_new)
        self.spir_basis_new_threadpool = _FakeCFunc(self._basis_new)
        self.spir_sve_result_release = _FakeCFunc(lambda p: self.calls.append(("sve_release", p)))
        self.spir_basis_release = _FakeCFunc(lambda p: self.calls.append(("basis_release", p)))

    def _pool_new(self, num_threads, status_ref):
        n = num_threads.value
        status_ref._obj.value = self._new_status
        if self._new_status != COMPUTATION_SUCCESS or self._return_null_pool:
            return c_void_p(0)
        h = self._next_handle
        self._next_handle += 1
        self._pool_sizes[h] = n
        self.calls.append(("new", n, h))
        return c_void_p(h)

    def _pool_destroy(self, pool):
        self.destroyed.append(pool.value)

    def _pool_is_assigned(self, pool):
        return 1 if pool and pool.value else 0

    def _pool_get_num_threads(self, pool, out_ref):
        out_ref._obj.value = self._pool_sizes[pool.value]
        return COMPUTATION_SUCCESS

    def _sve_new(self, kernel, eps, lmax, n_gauss, twork, pool, nthreads, status_ref):
        self.calls.append(("sve_tp", eps.value, lmax.value, n_gauss.value,
                           twork.value, pool._as_parameter_.value, nthreads.value))
        status_ref._obj.value = self._sve_status
        if self._sve_status != COMPUTATION_SUCCESS or self._return_null_sve:
            return c_void_p(0)
        return c_void_p(9001)

    def _basis_new(self, stats, beta, wmax, eps, kernel, sve, max_size, pool,
                   nthreads, status_ref):
        self.calls.append(("basis_tp", stats.value, beta.value, wmax.value,
                           eps.value, max_size.value, pool._as_parameter_.value,
                           nthreads.value))
        status_ref._obj.value = self._basis_status
        if self._basis_status != COMPUTATION_SUCCESS or self._return_null_basis:
            return c_void_p(0)
        return c_void_p(9002)


def test_threadpool_mock_lifecycle_and_deterministic_destroy():
    fake = _FakeThreadPoolLib()
    with tp.ThreadPool(4, _lib_override=fake) as pool:
        assert not pool.closed
        assert bool(pool)
        assert pool.is_assigned
        assert pool.num_threads == 4
        # Prototype setup populated argtypes on the fake functions.
        assert len(fake.spir_threadpool_new.argtypes) == 2
        assert len(fake.spir_basis_new_threadpool.argtypes) == 10

        sve_ptr = tp.sve_result_new_threadpool(
            None, 1e-6, pool=pool, nthreads=4, _lib_override=fake
        )
        assert sve_ptr.value == 9001
        basis_ptr = tp.basis_new_threadpool(
            SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6, None, sve_ptr, -1,
            pool=pool, nthreads=4, _lib_override=fake
        )
        assert basis_ptr.value == 9002

    assert pool.closed
    assert not bool(pool)
    assert not pool.is_assigned
    assert fake.destroyed == [100]

    # Idempotent close; accessing destroyed pool raises ValueError.
    pool.close()
    assert fake.destroyed == [100]
    with pytest.raises(ValueError, match="already been destroyed"):
        _ = pool.num_threads
    with pytest.raises(ValueError, match="already been destroyed"):
        _ = pool._as_parameter_


def test_threadpool_mock_destroyed_on_exception():
    fake = _FakeThreadPoolLib()
    with pytest.raises(RuntimeError, match="boom"):
        with tp.ThreadPool(2, _lib_override=fake):
            raise RuntimeError("boom")
    assert fake.destroyed == [100]


def test_threadpool_mock_gc_finalizer(monkeypatch):
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    fake = _FakeThreadPoolLib()
    pool = tp.ThreadPool(2, _lib_override=fake)
    del pool
    gc.collect()
    assert fake.destroyed == [100]
    assert not unraisable


def test_threadpool_mock_error_statuses():
    with pytest.raises(RuntimeError, match="-6"):
        tp.ThreadPool(2, _lib_override=_FakeThreadPoolLib(new_status=INVALID_ARGUMENT))
    with pytest.raises(RuntimeError, match="-7"):
        tp.ThreadPool(2, _lib_override=_FakeThreadPoolLib(new_status=INTERNAL_ERROR))
    with pytest.raises(RuntimeError, match="null handle"):
        tp.ThreadPool(2, _lib_override=_FakeThreadPoolLib(return_null_pool=True))

    fake_sve_err = _FakeThreadPoolLib(sve_status=INVALID_ARGUMENT)
    with tp.ThreadPool(2, _lib_override=fake_sve_err) as pool:
        with pytest.raises(RuntimeError, match="-6"):
            tp.sve_result_new_threadpool(
                None, 1e-6, pool=pool, nthreads=2, _lib_override=fake_sve_err
            )
    assert fake_sve_err.destroyed == [100]

    fake_basis_err = _FakeThreadPoolLib(basis_status=INTERNAL_ERROR)
    with tp.ThreadPool(2, _lib_override=fake_basis_err) as pool:
        with pytest.raises(RuntimeError, match="-7"):
            tp.basis_new_threadpool(
                1, 10.0, 1.0, 1e-6, None, None, -1,
                pool=pool, nthreads=2, _lib_override=fake_basis_err
            )
    assert fake_basis_err.destroyed == [100]


def test_threadpool_mock_handle_adoption(monkeypatch):
    adopted_sve = []
    adopted_basis = []

    class _StubSVEHandle:
        def __init__(self, raw):
            self.raw = raw
            adopted_sve.append(raw)

    class _StubBasisHandle:
        def __init__(self, raw):
            self.raw = raw
            adopted_basis.append(raw)

    fake = _FakeThreadPoolLib()
    monkeypatch.setattr(tp, "_lib", fake)
    monkeypatch.setattr(tp._core, "SVEResultHandle", _StubSVEHandle, raising=False)
    monkeypatch.setattr(tp._core, "BasisHandle", _StubBasisHandle, raising=False)

    with tp.ThreadPool(2) as pool:
        sve_handle = tp.sve_result_new_threadpool(
            None, 1e-6, pool=pool, nthreads=2, _lib_override=None
        )
        assert isinstance(sve_handle, _StubSVEHandle)
        assert sve_handle.raw.value == 9001

        basis_handle = tp.basis_new_threadpool(
            SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6, None, sve_handle, -1,
            pool=pool, nthreads=2, _lib_override=None,
        )
        assert isinstance(basis_handle, _StubBasisHandle)
        assert basis_handle.raw.value == 9002

    assert len(adopted_sve) == 1
    assert len(adopted_basis) == 1
    assert fake.destroyed == [100]

    # NULL handles must raise RuntimeError and never be adopted.
    fake_null = _FakeThreadPoolLib(return_null_sve=True, return_null_basis=True)
    monkeypatch.setattr(tp, "_lib", fake_null)
    with tp.ThreadPool(2) as pool:
        with pytest.raises(RuntimeError, match="null handle"):
            tp.sve_result_new_threadpool(
                None, 1e-6, pool=pool, nthreads=2, _lib_override=None
            )
        with pytest.raises(RuntimeError, match="null handle"):
            tp.basis_new_threadpool(
                SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6, None, None, -1,
                pool=pool, nthreads=2, _lib_override=None,
            )

    assert len(adopted_sve) == 1
    assert len(adopted_basis) == 1
    assert fake_null.destroyed == [100]


# ---------------------------------------------------------------------------
# Native libsparseir integration tests (run against sparse-ir-rs#414+)
# ---------------------------------------------------------------------------

@requires_threadpool
@pytest.mark.parametrize("stat", ["F", "B"])
def test_basis_nthreads_matches_serial(stat):
    """FiniteTempBasis built with nthreads=1 and nthreads=4 matches serial."""
    beta, wmax, eps = 10.0, 4.2, 1e-8
    ref = sparse_ir.FiniteTempBasis(stat, beta, wmax, eps)

    tau = np.linspace(0.0, beta, 9)
    omega = np.linspace(-wmax, wmax, 9)
    n_matsu = np.array([-5, -1, 1, 3, 7] if stat == "F" else [-4, 0, 2, 6],
                       dtype=np.int64)

    for nthreads in (1, 4):
        got = sparse_ir.FiniteTempBasis(stat, beta, wmax, eps, nthreads=nthreads)
        assert got.size == ref.size
        assert got.accuracy == ref.accuracy
        np.testing.assert_allclose(got.s, ref.s, rtol=1e-14, atol=0)
        np.testing.assert_allclose(got.u(tau), ref.u(tau), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(got.v(omega), ref.v(omega), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(got.uhat(n_matsu), ref.uhat(n_matsu),
                                   rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(got.sve_result.s, ref.sve_result.s,
                                   rtol=1e-14, atol=0)


@requires_threadpool
@pytest.mark.parametrize("work_dtype", ["float64", "float64x2"])
def test_sve_nthreads_matches_serial(work_dtype):
    """SVEResult / compute / compute_sve with nthreads=1 and 4 match serial."""
    kernel = sparse_ir.LogisticKernel(42.0)
    eps = 1e-6
    ref = sparse_ir.compute_sve(kernel, eps, work_dtype=work_dtype)

    for nthreads in (1, 4):
        sve_cls = sparse_ir.SVEResult(kernel, eps, work_dtype=work_dtype, nthreads=nthreads)
        sve_fn = sparse_ir.compute_sve(kernel, eps, work_dtype=work_dtype, nthreads=nthreads)
        assert len(sve_cls) == len(ref)
        assert len(sve_fn) == len(ref)
        np.testing.assert_allclose(sve_cls.s, ref.s, rtol=1e-14, atol=0)
        np.testing.assert_allclose(sve_fn.s, ref.s, rtol=1e-14, atol=0)


@requires_threadpool
def test_finite_temp_bases_and_basis_set_nthreads():
    beta, wmax, eps = 10.0, 2.0, 1e-6
    ref_f, ref_b = sparse_ir.finite_temp_bases(beta, wmax, eps)

    for nthreads in (1, 4):
        got_f, got_b = sparse_ir.finite_temp_bases(beta, wmax, eps, nthreads=nthreads)
        assert got_f.size == ref_f.size
        assert got_b.size == ref_b.size
        np.testing.assert_allclose(got_f.s, ref_f.s, rtol=1e-14, atol=0)
        np.testing.assert_allclose(got_b.s, ref_b.s, rtol=1e-14, atol=0)

        bset = sparse_ir.FiniteTempBasisSet(beta, wmax, eps, nthreads=nthreads)
        np.testing.assert_allclose(bset.basis_f.s, ref_f.s, rtol=1e-14, atol=0)
        np.testing.assert_allclose(bset.basis_b.s, ref_b.s, rtol=1e-14, atol=0)


@requires_threadpool
def test_basis_nthreads_with_precomputed_sve_and_null_sve():
    beta, wmax, eps = 10.0, 2.0, 1e-6
    kernel = sparse_ir.LogisticKernel(beta * wmax)
    sve = sparse_ir.compute(kernel, eps, nthreads=4)
    ref = sparse_ir.FiniteTempBasis("F", beta, wmax, eps, max_size=8, sve_result=sve)

    got = sparse_ir.FiniteTempBasis(
        "F", beta, wmax, eps, max_size=8, sve_result=sve, nthreads=np.int64(2)
    )
    assert got.size == ref.size == 8
    np.testing.assert_allclose(got.s, ref.s, rtol=1e-14, atol=0)

    # Also verify passing NULL sve directly to spir_basis_new_threadpool.
    with tp.ThreadPool(4) as pool:
        basis_handle = tp.basis_new_threadpool(
            SPIR_STATISTICS_FERMIONIC, beta, wmax, eps,
            kernel._ptr, None, 8, pool=pool, nthreads=4,
        )
        np.testing.assert_allclose(basis_get_svals(basis_handle), ref.s,
                                   rtol=1e-14, atol=0)


@requires_threadpool
def test_native_threadpool_handle_and_c_validation(monkeypatch):
    """Native spir_threadpool lifecycle and C-level rejection of invalid sizes."""
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    for n in (1, 4):
        with tp.ThreadPool(n) as pool:
            assert pool.is_assigned
            assert pool.num_threads == n
        assert pool.closed
        assert not pool.is_assigned

    # Verify GC finalizer path on a real C thread pool, SVE, and basis.
    pool = tp.ThreadPool(2)
    assert pool.is_assigned
    sve = sparse_ir.compute(sparse_ir.RegularizedBoseKernel(10.0), 1e-6, nthreads=2)
    basis = sparse_ir.FiniteTempBasis("F", 10.0, 1.0, 1e-6, nthreads=2)
    del pool, sve, basis
    gc.collect()
    assert not unraisable

    # Verify C API itself rejects 0, -1, 1025 with SPIR_INVALID_ARGUMENT.
    for bad in (0, -1, tp.MAX_NTHREADS + 1):
        status = c_int()
        raw = _lib.spir_threadpool_new(c_int(bad), byref(status))
        assert not raw
        assert status.value == INVALID_ARGUMENT
