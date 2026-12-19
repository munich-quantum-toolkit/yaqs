# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""User-facing Hamiltonian specification for YAQS analog simulations."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse

from .hamiltonian_utils import (
    attach_mpo,
    attach_piecewise,
    sparse_to_csr,
)
from .mpo import MPO
from .state_utils import infer_chain_length

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["Hamiltonian"]

# Match preprocess_mcwf: warn when full Hilbert-space matrices become expensive.
_LARGE_HILBERT_DIM = 2**14
_HERMITIAN_RTOL = 1e-10
_HERMITIAN_ATOL = 1e-12


def _validate_dense_hermitian(matrix: NDArray[np.complex128], *, name: str) -> None:
    """Validate a finite dense Hermitian matrix with the module tolerance.

    Args:
        matrix: Dense matrix to validate.
        name: Input name used in error messages.

    Raises:
        ValueError: If an entry is non-finite or the matrix is not Hermitian.
    """
    if not np.all(np.isfinite(matrix)):
        msg = f"{name} must contain only finite values."
        raise ValueError(msg)
    adjoint = matrix.conj().T
    tolerance = _HERMITIAN_ATOL + _HERMITIAN_RTOL * np.maximum(np.abs(matrix), np.abs(adjoint))
    if np.any(np.abs(matrix - adjoint) > tolerance):
        msg = f"{name} must be Hermitian within atol={_HERMITIAN_ATOL} and rtol={_HERMITIAN_RTOL}."
        raise ValueError(msg)


def _validate_sparse_hermitian(matrix: scipy.sparse.csr_matrix, *, name: str) -> None:
    """Validate a finite sparse Hermitian matrix without densifying it.

    Args:
        matrix: Sparse matrix to validate.
        name: Input name used in error messages.

    Raises:
        ValueError: If a stored entry is non-finite or the matrix is not Hermitian.
    """
    if not np.all(np.isfinite(matrix.data)):
        msg = f"{name} must contain only finite values."
        raise ValueError(msg)
    adjoint = matrix.getH().tocsr()
    residual = (matrix - adjoint).tocoo()
    residual.eliminate_zeros()
    if residual.nnz == 0:
        return
    matrix_entries = np.asarray(matrix[residual.row, residual.col]).reshape(-1)
    adjoint_entries = np.asarray(adjoint[residual.row, residual.col]).reshape(-1)
    scale = np.maximum(np.abs(matrix_entries), np.abs(adjoint_entries))
    tolerance = _HERMITIAN_ATOL + _HERMITIAN_RTOL * scale
    if np.any(np.abs(residual.data) > tolerance):
        msg = f"{name} must be Hermitian within atol={_HERMITIAN_ATOL} and rtol={_HERMITIAN_RTOL}."
        raise ValueError(msg)


class Hamiltonian:
    """Hamiltonian for :meth:`~mqt.yaqs.Simulator.run` (analog evolution).

    Build via classmethods (``ising``, ``pauli``, ``piecewise``, …) or pass
    ``tensors`` / ``matrix`` / ``sparse_matrix``. These choices describe **source data**,
    not the simulation backend.

    Pair with :class:`~mqt.yaqs.core.data_structures.state.State`: the state's
    ``representation`` alone selects the backend (``"mps"`` → TJM / MPO, ``"vector"`` →
    MCWF / sparse, ``"density_matrix"`` → Lindblad / sparse).
    :meth:`~mqt.yaqs.Simulator.run` converts and caches the required MPO or sparse form.

    Dense and sparse matrices use the same basis order as
    :meth:`~mqt.yaqs.core.data_structures.mps.MPS.to_vec`: site ``0`` is the
    least-significant, fastest-varying subsystem. For qubits, this matches
    Qiskit's statevector and operator order. Manual dense and sparse matrices
    must be finite and Hermitian. YAQS validates manual tensor cores and wrapped
    MPOs structurally but trusts them to represent a globally Hermitian operator.
    """

    def __init__(
        self,
        length: int | None = None,
        *,
        tensors: list[NDArray[np.complex128]] | None = None,
        matrix: NDArray[np.complex128] | None = None,
        sparse_matrix: scipy.sparse.spmatrix | None = None,
        physical_dimension: int = 2,
    ) -> None:
        """Build a Hamiltonian from manual tensor or matrix data.

        For preset Hamiltonians use :meth:`ising`, :meth:`heisenberg`, etc.

        Args:
            length: Number of sites. Inferred from ``len(tensors)`` or matrix dimension when omitted.
            tensors: MPO tensor cores in ascending physical-site order. Each core uses
                ``(left, right, physical_out, physical_in)`` axes and must form a finite,
                open-boundary chain with uniform local dimension ``physical_dimension``.
                YAQS does not check the represented global operator for Hermiticity.
            matrix: Finite Hermitian dense operator matrix in site-0-LSB order.
            sparse_matrix: Finite Hermitian sparse operator in site-0-LSB order.
            physical_dimension: Local Hilbert-space dimension (uniform sites).

        Raises:
            ValueError: If no manual data is given, data are mutually exclusive, shapes are invalid,
                or ``physical_dimension`` is not positive.
        """
        if (
            not isinstance(physical_dimension, Integral)
            or isinstance(physical_dimension, bool)
            or physical_dimension <= 0
        ):
            msg = "physical_dimension must be a positive integer."
            raise ValueError(msg)
        physical_dimension = int(physical_dimension)

        manual = [tensors is not None, matrix is not None, sparse_matrix is not None]
        if sum(manual) != 1:
            msg = "Pass exactly one of tensors, matrix, or sparse_matrix, or use a classmethod preset."
            raise ValueError(msg)

        self.physical_dimension = physical_dimension
        self._tensors: list[NDArray[np.complex128]] | None = None
        self._matrix: NDArray[np.complex128] | None = None
        self._sparse_matrix: scipy.sparse.csr_matrix | None = None
        self._mpo: MPO | None = None
        self._pieces: tuple[tuple[Hamiltonian, float], ...] | None = None

        if tensors is not None:
            self._init_from_tensors(tensors, length)
        elif matrix is not None:
            self._init_from_matrix(matrix, length)
        else:
            assert sparse_matrix is not None
            self._init_from_sparse_matrix(sparse_matrix, length)

    def _init_from_tensors(
        self,
        tensors: list[NDArray[np.complex128]],
        length: int | None,
    ) -> None:
        """Validate and store MPO tensor cores, then materialize the MPO.

        Raises:
            ValueError: If ``tensors`` is empty, structurally invalid, disagrees with
                ``length``, or has physical axes inconsistent with ``physical_dimension``.
        """
        if len(tensors) == 0:
            msg = "tensors must be a non-empty list of MPO cores."
            raise ValueError(msg)
        n_sites = len(tensors)
        if length is not None and length != n_sites:
            msg = f"length={length} does not match len(tensors)={n_sites}."
            raise ValueError(msg)
        self.length = n_sites if length is None else length
        self._tensors = [np.asarray(t, dtype=np.complex128) for t in tensors]
        self.ensure_mpo()
        if self.mpo.physical_dimensions != (self.physical_dimension,) * self.length:
            msg = (
                "Tensor physical dimensions "
                f"{self.mpo.physical_dimensions} do not match physical_dimension={self.physical_dimension}."
            )
            raise ValueError(msg)

    def _init_from_matrix(
        self,
        matrix: NDArray[np.complex128],
        length: int | None,
    ) -> None:
        """Validate and store a dense Hamiltonian matrix.

        Raises:
            ValueError: If ``matrix`` is not square or disagrees with ``length``.
        """
        mat = np.asarray(matrix, dtype=np.complex128)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            msg = "matrix must be a square 2-D array."
            raise ValueError(msg)
        _validate_dense_hermitian(mat, name="matrix")
        hilbert_dim = mat.shape[0]
        if length is None:
            self.length = infer_chain_length(hilbert_dim, physical_dimension=self.physical_dimension)
        else:
            expected = self.physical_dimension**length
            if hilbert_dim != expected:
                msg = f"matrix dimension {hilbert_dim} does not match physical_dimension**length={expected}."
                raise ValueError(msg)
            self.length = length
        self._matrix = mat

    def _init_from_sparse_matrix(
        self,
        sparse_matrix: scipy.sparse.spmatrix,
        length: int | None,
    ) -> None:
        """Validate and store a sparse Hamiltonian matrix.

        Raises:
            ValueError: If ``sparse_matrix`` is not square or disagrees with ``length``.
        """
        sparse = sparse_to_csr(sparse_matrix)
        hilbert_dim = sparse.shape[0]
        if sparse.shape[0] != sparse.shape[1]:
            msg = "sparse_matrix must be square."
            raise ValueError(msg)
        _validate_sparse_hermitian(sparse, name="sparse_matrix")
        if length is None:
            self.length = infer_chain_length(hilbert_dim, physical_dimension=self.physical_dimension)
        else:
            expected = self.physical_dimension**length
            if hilbert_dim != expected:
                msg = f"sparse_matrix dimension {hilbert_dim} does not match physical_dimension**length={expected}."
                raise ValueError(msg)
            self.length = length
        self._sparse_matrix = sparse

    @classmethod
    def from_mpo(cls, mpo: MPO) -> Hamiltonian:
        """Wrap an existing trusted :class:`MPO`.

        YAQS validates the MPO tensor structure and assumes that ``mpo`` represents
        a Hermitian global operator. It does not require individual cores to be
        Hermitian or densify the full operator for a global check.

        Returns:
            A :class:`Hamiltonian` referencing ``mpo``.

        Raises:
            ValueError: If ``mpo`` does not contain a structurally valid tensor chain.
        """
        if not mpo.check_if_valid_mpo():
            msg = "mpo must contain a structurally valid MPO tensor chain."
            raise ValueError(msg)
        wrapped = cls.__new__(cls)
        attach_mpo(wrapped, mpo)
        return wrapped

    @classmethod
    def piecewise(cls, pieces: Sequence[tuple[Hamiltonian, float]]) -> Hamiltonian:
        """Build a Hamiltonian that switches static pieces on the analog ``dt`` grid.

        Each pair is ``(Hamiltonian, duration)``. Durations must be positive integer
        multiples of ``dt`` and sum to ``elapsed_time`` when passed to
        :meth:`~mqt.yaqs.Simulator.run`.

        Returns:
            A piecewise :class:`Hamiltonian`.

        Raises:
            TypeError: If ``pieces`` is not a sequence of ``(Hamiltonian, duration)`` pairs
                or a duration is not a real number.
            ValueError: If ``pieces`` is empty, a piece is itself piecewise, a duration is
                not finite and positive, or piece lengths or local dimensions disagree.
        """
        if isinstance(pieces, (str, bytes)) or not isinstance(pieces, Sequence):
            msg = "pieces must be a non-empty sequence of (Hamiltonian, duration) pairs."
            raise TypeError(msg)
        raw_pieces = tuple(pieces)
        if not raw_pieces:
            msg = "pieces must be a non-empty sequence of (Hamiltonian, duration) pairs."
            raise ValueError(msg)

        normalized: list[tuple[Hamiltonian, float]] = []
        length: int | None = None
        physical_dimensions: tuple[int, ...] | None = None
        for index, item in enumerate(raw_pieces):
            if not isinstance(item, tuple) or len(item) != 2:
                msg = f"pieces[{index}] must be a (Hamiltonian, duration) tuple."
                raise TypeError(msg)
            hamiltonian, duration = item
            if not isinstance(hamiltonian, Hamiltonian):
                msg = f"pieces[{index}] must start with a Hamiltonian, got {type(hamiltonian).__name__}."
                raise TypeError(msg)
            if hamiltonian.is_piecewise:
                msg = "pieces must be static Hamiltonians, not nested piecewise Hamiltonians."
                raise ValueError(msg)
            if isinstance(duration, bool) or not isinstance(duration, (int, float, np.floating, np.integer)):
                msg = f"pieces[{index}] duration must be a real number, got {type(duration).__name__}."
                raise TypeError(msg)
            duration_f = float(duration)
            if not np.isfinite(duration_f) or duration_f <= 0.0:
                msg = f"pieces[{index}] duration must be finite and positive, got {duration_f}."
                raise ValueError(msg)
            if length is None:
                length = hamiltonian.length
                physical_dimensions = hamiltonian.physical_dimensions
            elif hamiltonian.length != length:
                msg = f"pieces[{index}] length {hamiltonian.length} does not match piece 0 length {length}."
                raise ValueError(msg)
            elif hamiltonian.physical_dimensions != physical_dimensions:
                msg = (
                    f"pieces[{index}] physical dimensions {hamiltonian.physical_dimensions} "
                    f"do not match piece 0 physical dimensions {physical_dimensions}."
                )
                raise ValueError(msg)
            normalized.append((hamiltonian, duration_f))

        assert length is not None
        wrapped = cls.__new__(cls)
        attach_piecewise(wrapped, tuple(normalized), length)
        return wrapped

    @property
    def is_piecewise(self) -> bool:
        """Whether this Hamiltonian is a sequence of static pieces with durations."""
        return getattr(self, "_pieces", None) is not None

    @property
    def duration(self) -> float:
        """Total analog duration of a piecewise Hamiltonian.

        Sum of the piece durations. Pass this as ``AnalogSimParams.elapsed_time``.

        Raises:
            ValueError: If this Hamiltonian is not piecewise.
        """
        if self._pieces is None:
            msg = "Static Hamiltonians do not have a piecewise duration."
            raise ValueError(msg)
        return float(sum(duration for _, duration in self._pieces))

    @property
    def pieces(self) -> tuple[tuple[Hamiltonian, float], ...]:
        """Static pieces and durations for a piecewise Hamiltonian.

        Raises:
            ValueError: If this Hamiltonian is not piecewise.
        """
        if self._pieces is None:
            msg = "Static Hamiltonians do not have piecewise durations."
            raise ValueError(msg)
        return self._pieces

    @classmethod
    def ising(
        cls,
        length: int,
        J: float,  # ruff:ignore[non-lowercase-parameter-name]
        g: float,
        *,
        bc: str = "open",
        physical_dimension: int = 2,
        tol: float = 1e-12,
        max_bond_dim: int | None = None,
        n_sweeps: int = 2,
    ) -> Hamiltonian:
        """Build the transverse-field Ising Hamiltonian with negative ZZ and X terms.

        :meth:`~mqt.yaqs.core.data_structures.mpo.MPO.ising` defines the coefficients,
        boundary conditions, and compression settings.

        Returns:
            Hamiltonian wrapping the constructed MPO.
        """
        return cls.from_mpo(
            MPO.ising(
                length,
                J,
                g,
                bc=bc,
                physical_dimension=physical_dimension,
                tol=tol,
                max_bond_dim=max_bond_dim,
                n_sweeps=n_sweeps,
            ),
        )

    @classmethod
    def heisenberg(
        cls,
        length: int,
        Jx: float,  # ruff:ignore[non-lowercase-parameter-name]
        Jy: float,  # ruff:ignore[non-lowercase-parameter-name]
        Jz: float,  # ruff:ignore[non-lowercase-parameter-name]
        h: float = 0.0,
        *,
        bc: str = "open",
        physical_dimension: int = 2,
        tol: float = 1e-12,
        max_bond_dim: int | None = None,
        n_sweeps: int = 2,
    ) -> Hamiltonian:
        """Build the XYZ Heisenberg Hamiltonian with negative XX, YY, ZZ, and Z terms.

        :meth:`~mqt.yaqs.core.data_structures.mpo.MPO.heisenberg` defines the
        coefficients, boundary conditions, and compression settings.

        Returns:
            Hamiltonian wrapping the constructed MPO.
        """
        return cls.from_mpo(
            MPO.heisenberg(
                length,
                Jx,
                Jy,
                Jz,
                h,
                bc=bc,
                physical_dimension=physical_dimension,
                tol=tol,
                max_bond_dim=max_bond_dim,
                n_sweeps=n_sweeps,
            ),
        )

    @classmethod
    def pauli(
        cls,
        *,
        length: int,
        two_body: list[tuple[complex | float, str, str]] | None = None,
        one_body: list[tuple[complex | float, str]] | None = None,
        bc: str = "open",
        physical_dimension: int = 2,
        tol: float = 1e-12,
        max_bond_dim: int | None = None,
        n_sweeps: int = 2,
    ) -> Hamiltonian:
        """Build a Hamiltonian from one- and nearest-neighbor two-body Pauli terms.

        :meth:`~mqt.yaqs.core.data_structures.mpo.MPO.pauli` defines term tuples,
        boundary conditions, and compression settings. Coefficients must be finite and real.

        Returns:
            Hamiltonian wrapping the constructed MPO.
        """
        return cls.from_mpo(
            MPO.pauli(
                length=length,
                two_body=two_body,
                one_body=one_body,
                bc=bc,
                physical_dimension=physical_dimension,
                tol=tol,
                max_bond_dim=max_bond_dim,
                n_sweeps=n_sweeps,
            ),
        )

    @classmethod
    def fermi_hubbard_1d(
        cls,
        length: int,
        t: float,
        u: float,
        *,
        jordan_wigner: bool = False,
    ) -> Hamiltonian:
        """Build a 1D Fermi-Hubbard Hamiltonian with negative hopping and on-site interaction.

        ``length`` counts dimension-four lattice sites by default. With
        ``jordan_wigner=True``, it counts dimension-two spin orbitals and must be
        even and at least two. :meth:`~mqt.yaqs.core.data_structures.mpo.MPO.fermi_hubbard_1d`
        defines the basis, signs, and fermionic conventions.

        Returns:
            Hamiltonian wrapping the constructed MPO.
        """
        return cls.from_mpo(MPO.fermi_hubbard_1d(length, t=t, u=u, jordan_wigner=jordan_wigner))

    @classmethod
    def coupled_transmon(
        cls,
        length: int,
        qubit_dim: int,
        resonator_dim: int,
        qubit_freq: float,
        resonator_freq: float,
        anharmonicity: float,
        coupling: float,
    ) -> Hamiltonian:
        """Build an alternating transmon-resonator chain with dipole coupling.

        :meth:`~mqt.yaqs.core.data_structures.mpo.MPO.coupled_transmon` defines the
        Duffing terms, site dimensions, and physical coefficients.

        Returns:
            Hamiltonian wrapping the constructed MPO.
        """
        return cls.from_mpo(
            MPO.coupled_transmon(
                length,
                qubit_dim,
                resonator_dim,
                qubit_freq,
                resonator_freq,
                anharmonicity,
                coupling,
            ),
        )

    @staticmethod
    def _warn_large_hilbert_dim(dim: int, *, action: str) -> None:
        """Emit the same large-system RuntimeWarning used by ``preprocess_mcwf``."""
        if dim <= _LARGE_HILBERT_DIM:
            return
        msg = (
            f"Hilbert-space dimension {dim} is large when {action}. "
            "This may be very slow or run out of memory. "
            "Prefer an MPO preset, Hamiltonian.from_mpo(...), or tensors= for large TJM runs."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)

    def ensure_mpo(self) -> Hamiltonian:
        """Materialize and cache an MPO form (used by TJM / ``State.representation='mps'``).

        Dense and sparse sources are converted via :meth:`~mqt.yaqs.MPO.from_matrix`
        without changing the public site order. Sparse input is densified only
        when this path is requested. Large Hilbert-space conversions emit a
        ``RuntimeWarning`` matching the ``preprocess_mcwf`` threshold.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If no data is available to build an MPO, or this Hamiltonian is piecewise.
        """
        if self.is_piecewise:
            msg = "A piecewise Hamiltonian has no single static operator."
            raise ValueError(msg)
        if self._mpo is not None:
            return self
        if self._tensors is not None:
            mpo = MPO()
            mpo.custom([np.asarray(t, dtype=np.complex128) for t in self._tensors])
            self._mpo = mpo
            return self
        if self._matrix is not None:
            self._warn_large_hilbert_dim(self._matrix.shape[0], action="factorizing a dense matrix into an MPO")
            self._mpo = MPO.from_matrix(self._matrix, self.physical_dimension)
            return self
        if self._sparse_matrix is not None:
            dim = self._sparse_matrix.shape[0]
            if self._matrix is None:
                self._warn_large_hilbert_dim(dim, action="densifying a sparse matrix to build an MPO")
                self._matrix = self._sparse_matrix.toarray()
            else:
                self._warn_large_hilbert_dim(dim, action="factorizing a dense matrix into an MPO")
            self._mpo = MPO.from_matrix(self._matrix, self.physical_dimension)
            return self
        msg = "No Hamiltonian data available to build an MPO."
        raise ValueError(msg)

    def ensure_sparse(self) -> Hamiltonian:
        """Materialize and cache a sparse matrix (used by MCWF / Lindblad).

        Prefers the authoritative dense matrix when present so a later sparse
        conversion after ``ensure_mpo()`` does not rebuild from a possibly
        truncated MPO.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If no data is available to build a sparse matrix, or this Hamiltonian is piecewise.
        """
        if self.is_piecewise:
            msg = "A piecewise Hamiltonian has no single static operator."
            raise ValueError(msg)
        if self._sparse_matrix is not None:
            return self
        if self._matrix is not None:
            self._sparse_matrix = scipy.sparse.csr_matrix(self._matrix)
            return self
        if self._mpo is not None:
            self._sparse_matrix = sparse_to_csr(self._mpo.to_sparse_matrix())
            return self
        if self._tensors is not None:
            self.ensure_mpo()
            assert self._mpo is not None
            self._sparse_matrix = sparse_to_csr(self._mpo.to_sparse_matrix())
            return self
        msg = "Cannot build sparse matrix from Hamiltonian specification."
        raise ValueError(msg)

    @property
    def mpo(self) -> MPO:
        """Cached MPO, if one has been materialized.

        Raises:
            RuntimeError: If no MPO has been materialized yet; call :meth:`ensure_mpo`.
        """
        if self._mpo is None:
            msg = "MPO is not available; call ensure_mpo() first."
            raise RuntimeError(msg)
        return self._mpo

    @property
    def sparse_matrix(self) -> scipy.sparse.csr_matrix:
        """Cached sparse matrix in site-0-LSB order, if materialized.

        Raises:
            RuntimeError: If no sparse matrix has been materialized yet; call :meth:`ensure_sparse`.
        """
        if self._sparse_matrix is None:
            msg = "Sparse matrix is not available; call ensure_sparse() first."
            raise RuntimeError(msg)
        return self._sparse_matrix

    @property
    def matrix(self) -> NDArray[np.complex128]:
        """Cached dense matrix in site-0-LSB order, if materialized.

        Raises:
            RuntimeError: If no dense matrix has been materialized yet.
        """
        if self._matrix is None:
            msg = "Dense matrix is not available."
            raise RuntimeError(msg)
        return self._matrix

    @property
    def physical_dimensions(self) -> tuple[int, ...]:
        """Local physical dimension at each Hamiltonian site."""
        if self.is_piecewise:
            return self.pieces[0][0].physical_dimensions
        if self._mpo is not None:
            return self._mpo.physical_dimensions
        return (self.physical_dimension,) * self.length

    def to_matrix(self) -> NDArray[np.complex128]:
        """Return a dense matrix in site-0-LSB order.

        Converts from a cached MPO or sparse matrix without mutating the caches.

        Returns:
            Dense Hamiltonian matrix on the full Hilbert space.

        Raises:
            RuntimeError: If no materialized data is available to convert.
        """
        if self._matrix is not None:
            return np.asarray(self._matrix, dtype=np.complex128)
        if self._mpo is not None:
            return self._mpo.to_matrix()
        if self._sparse_matrix is not None:
            return self._sparse_matrix.toarray()
        msg = "Hamiltonian has no materialized data to convert to a dense matrix."
        raise RuntimeError(msg)

    def to_sparse_matrix(self) -> scipy.sparse.csr_matrix:
        """Return a sparse matrix in site-0-LSB order without mutating caches.

        Prefer :meth:`ensure_sparse` when the sparse form should be cached for reuse.

        Returns:
            Sparse Hamiltonian matrix on the full Hilbert space.

        Raises:
            RuntimeError: If no materialized data is available to convert.
        """
        if self._sparse_matrix is not None:
            return self._sparse_matrix
        if self._mpo is not None:
            return self._mpo.to_sparse_matrix()
        if self._matrix is not None:
            return scipy.sparse.csr_matrix(self._matrix)
        msg = "Hamiltonian has no materialized data to convert to sparse form."
        raise RuntimeError(msg)
