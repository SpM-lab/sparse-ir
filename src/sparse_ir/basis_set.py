# Copyright (C) 2020-2025 Satoshi Terasaki, Markus Wallerberger, Hiroshi Shinaoka, and others
# SPDX-License-Identifier: MIT
"""
Basis set functionality for SparseIR.

This module provides a convenience class that holds both fermionic and bosonic
bases along with their associated sampling objects.
"""

from typing import Optional

from .basis import FiniteTempBasis, finite_temp_bases
from .sampling import TauSampling, MatsubaraSampling


class FiniteTempBasisSet:
    """
    Class for holding IR bases and sparse-sampling objects.
    
    An object of this class holds IR bases for fermions and bosons
    and associated sparse-sampling objects.
    
    Attributes
    ----------
    basis_f : FiniteTempBasis
        Fermion basis
    basis_b : FiniteTempBasis
        Boson basis
    smpl_tau_f : TauSampling
        Sparse sampling for tau & fermion
    smpl_tau_b : TauSampling
        Sparse sampling for tau & boson
    smpl_wn_f : MatsubaraSampling
        Sparse sampling for Matsubara frequency & fermion
    smpl_wn_b : MatsubaraSampling
        Sparse sampling for Matsubara frequency & boson
    """
    
    def __init__(
        self,
        beta,
        wmax,
        eps=None,
        sve_result=None,
        use_positive_taus=True,
        *,
        nthreads: Optional[int] = None,
    ):
        """
        Create basis sets for fermion and boson and associated sampling objects.
        
        Fermion and bosonic bases are constructed by SVE of the logistic kernel.
        
        Parameters
        ----------
        beta : float
            Inverse temperature
        wmax : float
            Real-frequency cutoff ωmax
        eps : float, optional
            Relative cutoff on the singular values, S_l/S_0 >= eps, as in
            FiniteTempBasis.  If not provided, machine epsilon is used.
        sve_result : SVEResult, optional
            Pre-computed SVE result to use for basis construction.
            If not provided, SVE will be computed internally.
        use_positive_taus : bool, optional
            If `use_positive_taus=True`, the sampling points are
            folded to the positive tau domain [0, β) [default]; they lie in
            (0, β).  If `use_positive_taus=False`, the sampling points are
            unfolded: they lie in (-β/2, β/2] and come in pairs ±τ, plus β/2
            when their number is odd.
        nthreads : int, optional
            Number of worker threads to use when building the underlying bases
            via ``spir_threadpool_new`` (must be in ``1..=1024``).  When
            ``None`` (default), uses the serial entry points.
        """
        if sve_result is None:
            # Create bases by sve of the logistic kernel
            self.basis_f, self.basis_b = finite_temp_bases(
                beta, wmax, eps, nthreads=nthreads
            )
        else:
            # Create bases using the given sve results
            self.basis_f = FiniteTempBasis(
                "F", beta, wmax, eps, sve_result=sve_result, nthreads=nthreads
            )
            self.basis_b = FiniteTempBasis(
                "B", beta, wmax, eps, sve_result=sve_result, nthreads=nthreads
            )
        
        # Tau sampling
        self.smpl_tau_f = TauSampling(self.basis_f, use_positive_taus=use_positive_taus)
        self.smpl_tau_b = TauSampling(self.basis_b, use_positive_taus=use_positive_taus)
        
        # Matsubara sampling
        self.smpl_wn_f = MatsubaraSampling(self.basis_f)
        self.smpl_wn_b = MatsubaraSampling(self.basis_b)
    
    @property
    def lambda_(self):
        """Ultra-violet cutoff of the kernel, Λ = β * wmax."""
        return self.basis_f.lambda_

    @property
    def beta(self):
        """Inverse temperature."""
        return self.basis_f.beta

    @property
    def wmax(self):
        """Real-frequency cutoff ωmax."""
        return self.basis_f.wmax
    
    @property
    def accuracy(self):
        """Accuracy of the bases."""
        return self.basis_f.accuracy
    
    @property
    def sve_result(self):
        """Result of singular value expansion."""
        return self.basis_f.sve_result
    
    @property
    def tau(self):
        """Sampling points in the imaginary-time domain."""
        return self.smpl_tau_f.sampling_points
    
    @property
    def wn_f(self):
        """Fermionic sampling frequencies, as reduced Matsubara frequencies n (odd)."""
        return self.smpl_wn_f.sampling_points

    @property
    def wn_b(self):
        """Bosonic sampling frequencies, as reduced Matsubara frequencies n (even)."""
        return self.smpl_wn_b.sampling_points
    
    def rescale(self, new_beta):
        """
        Return a basis set for a different temperature.
        
        Uses the same kernel with the same ``eps``, but a different
        temperature. Note that this implies a different UV cutoff ``wmax``,
        since ``lambda_ == beta * wmax`` stays constant.
        
        Parameters
        ----------
        new_beta : float
            New inverse temperature
            
        Returns
        -------
        FiniteTempBasisSet
            New basis set for the different temperature
        """
        new_wmax = self.basis_f.lambda_ / new_beta
        return FiniteTempBasisSet(
            new_beta, new_wmax,
            eps=self.basis_f._eps,
            sve_result=self.basis_f.sve_result
        )
