# =====================================================================
# THC-CCSD program: RI + THC.
# =====================================================================

import time
import numpy as np
import torch
from pyscf import gto, scf, df, tdscf, lib, symm
import warnings
from dataclasses import dataclass, replace

import os
import logging
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

# silence PyTorch's optional TF32 performance hint
warnings.filterwarnings(
    "ignore",
    message = r"TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled.*",
    category = UserWarning,
)

# Silence PySCF's unavailable OpenMP thread-setting warning.
warnings.filterwarnings(
    "ignore",
    message = r"OpenMP is not available\. Setting omp_threads to \d+ has no effects\.",
    category = UserWarning,
    module = r"pyscf\.lib\.misc",
)

# check numpy version to avoid incompatible binary extensions
numpy_version = tuple(map(int, np.__version__.split(".")[:2]))
if numpy_version >= (2, 0):
    print(
        "\n Warning: NumPy >= 2.0 detected. "
        "Some PyTorch/PySCF compiled extensions may be incompatible. "
        "Consider installing numpy < 2.0.",
        flush = True
    )

# set output format
np.set_printoptions(precision = 4, linewidth = 200, suppress = False, threshold = np.inf)
torch.set_printoptions(precision = 4, linewidth = 200, sci_mode = True, threshold = np.inf)

# =====================================================================
# THC-CCSD input dataclass: everything the calculation needs as an
# input, i.e. the molecular geometry/basis, the convergence settings
# and the THC/RI parameters
# =====================================================================

@dataclass
class CCSDInput:
    # --- molecular input ---
    atom: str
    basis: str = 'sto-3g'
    aux_basis: str = 'cc-pvdz-ri'
    unit: str = 'Angstrom'
    symmetry: bool = True
    verbose: int = 0

    # --- frozen core ---
    auto_frozen_core: bool = False

    # --- THC / RI ---
    rcond_g: float = 1.0e-6

    # --- block ---
    vir_block: int = None
    occ_block: int = None
    aux_block: int = None

    # --- DIIS ---
    flag_diis: bool = True
    diis_max_count: int = 6
    diis_factor: float = 0.1

    # --- SCF convergence ---
    scf_conv_tol: float = 1.0e-6
    hf_threads: int = 8

    # --- ground state ---
    maxiter: int = 100
    e_convergence: float = 1.0e-5
    r_convergence: float = 1.0e-5

    # --- excited states ---
    nroot: int = 0
    singlet: bool = False
    triplet: bool = False
    flag_cis: str = 'pyscf'
    cis_self_nmo: int = 100
    holdout_tol: float = 0.02
    flag_davidson: bool = True

    # --- Lagrangian multiplier and analytic gradient ---
    flag_lambda: bool = False
    flag_gradient: bool = False

    # --- CCSD(T) ---
    flag_ccsd_t: bool = False

    # --- platform / debugging ---
    dtype: torch.dtype = torch.float32
    dtype2: torch.dtype = torch.float64
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_print: int = 0
    m_debug: int = 0
    cpu_offload: bool = True
    use_compile: bool = False         # enable only after checking the CUDA/offload path
    compile_min_ninterp: int = 1000   # skip torch.compile below this amplitude rank
    ninterp_block: int = 0
    ninterp_mem_frac: float = 0.5     # CUDA auto-block: fraction of free VRAM after reserving live buffers
    xchunk: int = 0                   # chunk size for the batched RI auxiliary loops
    xchunk_mb: float = 100.0          # auto-xchunk budget: MB per (chunk, K, K) f64 intermediate
    xchunk_mem_frac: float = 0.10     # CUDA auto-xchunk: fraction of free VRAM budgeted for the (chunk, K, K) chains

# =========================
# THC-CCSD output dataclass
# =========================

@dataclass
class CCSDOutput:
    # --- ground-state energy ---
    e_scf: float
    t1: torch.Tensor
    T_KL: torch.Tensor
    e_ccsd: float

    # --- perturbative triples ---
    ec_ccsd_t: float = None
    e_ccsd_t: float = None

    # --- singlet excited-state energy ---
    e_exc_s: torch.Tensor = None
    r1_s: torch.Tensor = None
    R_KL_s: torch.Tensor = None
    xo_s: torch.Tensor = None
    yv_s: torch.Tensor = None

    # --- triplet excited-state energy ---
    e_exc_t: torch.Tensor = None
    r1_t: torch.Tensor = None
    R_KL_t: torch.Tensor = None # (root, channel [+,-], K, L).
    xo_t: torch.Tensor = None
    yv_t: torch.Tensor = None

    # --- ground-state lagrangian multiplier ---
    l1: torch.Tensor = None
    L_KL: torch.Tensor = None

    # --- ground-state analytic gradient ---
    gradient: torch.Tensor = None

def print_amplitudes_t1(t1, name = "T", n = 5):
    t1_cpu = t1.cpu().numpy()
    t1_args = np.abs(t1_cpu).ravel().argsort()[::-1][:n]

    print(" largest", name, "1 amplitudes", flush = True)
    for pos in t1_args:
        value = t1_cpu.flat[pos]
        inds = np.unravel_index(pos, t1_cpu.shape)
        print("%4.f  %4.f            |   %18.12f" %(inds[0], inds[1], value), flush = True)

def diis_cal(state_vectors, error_vectors, max_vec, dtype, device, dtype2):

    count = state_vectors.shape[0]
    if count == 0:
        return state_vectors, error_vectors, None
    newest_raw = state_vectors[-1].clone()  # fallback: raw newest state
    if count < 2:
        return state_vectors, error_vectors, newest_raw

    # drop zero-norm error vectors
    E = error_vectors.to(dtype2)
    norms = torch.sum(E * E, dim = 1)
    eps = torch.finfo(dtype2).eps
    keep = torch.isfinite(norms) & (norms > eps * norms.max())
    if not torch.all(keep).item():
        state_vectors = state_vectors[keep]
        error_vectors = error_vectors[keep]
        count = state_vectors.shape[0]
        if count < 2:
            return state_vectors, error_vectors, newest_raw

    # over capacity: drop the largest-error-norm vector
    if count > max_vec:
        E = error_vectors.to(dtype2)
        drop = int(torch.argmax(torch.sum(E * E, dim = 1)))
        idx = [i for i in range(count) if i != drop]
        state_vectors = state_vectors[idx]
        error_vectors = error_vectors[idx]
        count -= 1

    # prune linear-dependent vectors (eigh on PSD B_ee)
    rcond_lin = 1.0e-8
    while True:
        E = error_vectors.to(dtype2)
        Bee = E @ E.T
        B = torch.empty((count + 1, count + 1), dtype = dtype2, device = device)
        B[:-1, :-1] = Bee
        B[-1, :] = 1.0
        B[:, -1] = 1.0
        B[-1, -1] = 0.0

        if count <= 2:
            break
        Bee = B[:-1, :-1]
        d = torch.diag(Bee)
        if torch.any(d <= 0).item():
            break
        s = d.pow(-0.5)
        Bee_scaled = Bee * s[:, None] * s[None, :]
        evals, evecs = torch.linalg.eigh(Bee_scaled)
        if evals[0] > rcond_lin * evals[-1]:
            break
        drop = int(torch.argmax(torch.abs(evecs[:, 0])))
        idx = [i for i in range(count) if i != drop]
        state_vectors = state_vectors[idx]
        error_vectors = error_vectors[idx]
        count -= 1

    S = torch.diag(B)
    S[:-1] = S[:-1].pow(-0.5)
    S[-1] = 1.0
    B_scaled = B * S[:, None] * S
    resid = torch.zeros(count + 1, dtype = dtype2, device = device)
    resid[-1] = 1.0

    invB = torch.linalg.pinv(B_scaled, rcond = 1.0e-10)
    ci_scaled = invB @ resid

    # sanity checks -> fall back to raw on failure
    solve_resid = torch.linalg.vector_norm(B_scaled @ ci_scaled - resid)
    if not torch.isfinite(solve_resid).item() or solve_resid.item() > 1.0e-6:
        return state_vectors, error_vectors, newest_raw

    ci = ci_scaled * S
    c = ci[:count]
    if not torch.isfinite(c).all().item() or torch.max(torch.abs(c)).item() > 1.0e2:
        return state_vectors, error_vectors, newest_raw

    e_ext = c @ E
    e_ext_norm = torch.linalg.vector_norm(e_ext)
    best_norm = torch.sqrt(torch.min(torch.sum(E * E, dim = 1)))
    if not torch.isfinite(e_ext_norm).item() or e_ext_norm.item() > 1.5 * best_norm.item():
        return state_vectors, error_vectors, newest_raw

    out = torch.zeros(state_vectors.shape[1], dtype = dtype, device = device)
    for k in range(count):
        out += c[k].to(dtype) * state_vectors[k]

    return state_vectors, error_vectors, out

def use_adaptive_thc_rank(inp, fixed_rank = False):
    return not (fixed_rank or inp.flag_lambda or inp.flag_gradient)

def cp_gram_eigenvectors(flattened_target, column_chunk, device):
    n_targets, n_pairs = flattened_target.shape
    gram = torch.zeros((n_targets, n_targets), dtype = flattened_target.dtype, device = device)
    for start in range(0, n_pairs, column_chunk):
        stop = min(start + column_chunk, n_pairs)
        block = flattened_target[:, start:stop].to(device)
        gram += block @ block.T
        del block
    if not torch.isfinite(gram).all().item():
        raise FloatingPointError("Nonfinite THC initialization Gram matrix")
    _, eigenvectors = torch.linalg.eigh(gram)
    return eigenvectors

def svd_cp_init(L, R, nocc, nvir, naux, dtype2, device, force_gram = False):
    # Tucker-1 + rank-1 slice init for the CP (deterministic, any R)
    n_flat = nocc * nvir
    L_flat = L.reshape(naux, n_flat)
    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    dense_elements = naux * n_flat
    if device.type == 'cuda':
        # Include the device input, its factorization copy and reduced SVD outputs.
        dense_elements = 2 * dense_elements + min(naux, n_flat) * (naux + n_flat + 1)
    U = S = Vh = None
    full_rank = (nocc * nocc + nvir * nvir) * elem <= budget
    if not force_gram and dense_elements * elem <= budget:
        try:
            L_full = L_flat.to(device)
            U, S, Vh = torch.linalg.svd(L_full, full_matrices = False)
        except RuntimeError as error:
            retryable = isinstance(error, torch.cuda.OutOfMemoryError) or "CUSOLVER_STATUS_INVALID_VALUE" in str(error)
            if device.type != 'cuda' or not retryable:
                raise
            warnings.warn(f"THC target SVD failed on CUDA for shape {(naux, n_flat)}; using the blocked Gram initializer.", RuntimeWarning)
        finally:
            L_full = None
    if U is not None:
        tau = U[:, :R].contiguous()
        P = S[:R, None] * Vh[:R, :]
        del U, S, Vh, L_flat
        xo = torch.empty((R, nocc), dtype = dtype2, device = device)
        yv = torch.empty((R, nvir), dtype = dtype2, device = device)
        for r in range(R):
            u, s, vh = torch.linalg.svd(P[r].reshape(nocc, nvir), full_matrices = full_rank)
            xo[r] = u[:, 0]
            yv[r] = s[0] * vh[0, :]
        del P, u, s, vh
        return xo, yv, tau

    # Reuse each Gram target block across a batch of rank projections.
    col_chunk = max(1, min(n_flat, int(budget / (4 * naux * elem))))
    eigenvectors = cp_gram_eigenvectors(L_flat, col_chunk, device)
    rank = min(R, naux)
    tau = eigenvectors[:, -rank:].flip(1).contiguous()
    del eigenvectors

    xo = torch.empty((R, nocc), dtype = dtype2, device = device)
    yv = torch.empty((R, nvir), dtype = dtype2, device = device)
    rank_batch = max(1, min(rank, 64, budget // (4 * n_flat * elem)))
    for r0 in range(0, rank, rank_batch):
        r1 = min(r0 + rank_batch, rank)
        weights = tau[:, r0:r1].T.contiguous()
        projected = torch.empty((r1 - r0, n_flat), dtype = dtype2, device = device)
        for c0 in range(0, n_flat, col_chunk):
            c1 = min(c0 + col_chunk, n_flat)
            Lc = L_flat[:, c0:c1].to(device)
            projected[:, c0:c1] = weights @ Lc
            del Lc
        for offset in range(r1 - r0):
            u, s, vh = torch.linalg.svd(projected[offset].reshape(nocc, nvir), full_matrices = full_rank)
            xo[r0 + offset] = u[:, 0]
            yv[r0 + offset] = s[0] * vh[0, :]
            del u, s, vh
        del projected, weights
    del L_flat
    return xo, yv, tau

def make_amplitude_cp_initializer(target, device):
    """Cache the Gram initialization for successive ranks of one amplitude target."""
    nocc, nvir, n_targets = target.shape
    n_pairs = nocc * nvir
    flattened_target = target.permute(2, 0, 1).reshape(n_targets, n_pairs)
    itemsize = target.element_size()
    if device.type == 'cuda':
        free_bytes = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free_bytes))
    else:
        budget = 2 << 30
    column_chunk = max(1, min(n_pairs, budget // (4 * n_targets * itemsize)))
    rank_batch = max(1, min(64, budget // (4 * n_pairs * itemsize)))
    full_rank = (nocc * nocc + nvir * nvir) * itemsize <= budget

    # Keep the eigenvectors and initialized components on the host between trials.
    eigenvectors = cp_gram_eigenvectors(flattened_target, column_chunk, device).cpu()
    cached_xo = target.new_empty((0, nocc), device = 'cpu')
    cached_yv = target.new_empty((0, nvir), device = 'cpu')

    def initialize(rank):
        nonlocal cached_xo, cached_yv
        if not 0 < rank <= n_targets:
            raise ValueError("Amplitude CP rank must be within the target dimension")

        tau = eigenvectors[:, -rank:].flip(1).contiguous().to(device)
        cached_rank = cached_xo.shape[0]
        if rank > cached_rank:
            new_xo = target.new_empty((rank - cached_rank, nocc), device = device)
            new_yv = target.new_empty((rank - cached_rank, nvir), device = device)
            for start in range(cached_rank, rank, rank_batch):
                stop = min(start + rank_batch, rank)
                weights = tau[:, start:stop].T.contiguous()
                projected = target.new_empty((stop - start, n_pairs), device = device)
                # Transfer each target block once for the entire batch of components.
                for c0 in range(0, n_pairs, column_chunk):
                    c1 = min(c0 + column_chunk, n_pairs)
                    block = flattened_target[:, c0:c1].to(device)
                    projected[:, c0:c1] = weights @ block
                    del block
                for offset in range(stop - start):
                    matrix = projected[offset].reshape(nocc, nvir)
                    u, s, vh = torch.linalg.svd(matrix, full_matrices = full_rank)
                    component = start - cached_rank + offset
                    new_xo[component] = u[:, 0]
                    new_yv[component] = s[0] * vh[0, :]
                    del matrix, u, s, vh
                del projected, weights
            cached_xo = torch.cat((cached_xo, new_xo.cpu()), dim = 0)
            cached_yv = torch.cat((cached_yv, new_yv.cpu()), dim = 0)

        return cached_xo[:rank].to(device, copy = True), cached_yv[:rank].to(device, copy = True), tau

    return initialize

def als_solve(Gram, rhs, reg, I):
    # Regularized normal-equation solve; a zero ridge keeps the CP fit unbiased.
    if reg > 0.0:
        Gram = Gram + reg * I
    try:
        out = torch.linalg.solve(Gram, rhs)
    except RuntimeError:
        out = torch.linalg.lstsq(Gram, rhs).solution
    if not torch.isfinite(out).all():
        out = torch.linalg.lstsq(Gram, rhs).solution
    return out

def cp_projectors(U_P, n_amp, niter = 500, tol = 1.0e-8, reg = 1.0e-6, device = None,
                  initializer = None):
    # ALS-CP of the normalized common-space targets.
    nocc, nvir, n_rr = U_P.shape
    if device is None:
        device = U_P.device
    dtype2 = U_P.dtype
    offload = U_P.device.type == 'cpu' and device.type != 'cpu'

    if initializer is None:
        xo, yv, tau = svd_cp_init(U_P.permute(2, 0, 1), n_amp, nocc, nvir, n_rr, dtype2, device, force_gram = offload)
    else:
        xo, yv, tau = initializer(n_amp)

    I = torch.eye(n_amp, dtype = dtype2, device = device)
    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    bW = max(1, min(n_amp, int(budget / (4 * nocc * nvir * elem))))
    bP = max(1, min(n_rr, int(budget / (4 * nocc * max(nvir, n_amp) * elem))))

    host_targets = U_P.permute(2, 0, 1)
    pipeline = None
    if offload and device.type == 'cuda' and bP < n_rr and host_targets.is_pinned() and host_targets.is_contiguous():
        try:
            pipeline = _CPTargetPrefetch(host_targets, bP, device)
        except torch.cuda.OutOfMemoryError:
            warnings.warn("CP prefetch buffers did not fit. Using single-block transfers.", RuntimeWarning)

    def target_blocks():
        if pipeline is not None:
            yield from pipeline
        else:
            for P0 in range(0, n_rr, bP):
                P1 = min(P0 + bP, n_rr)
                yield P0, P1, U_P[:, :, P0:P1].to(device, non_blocking = offload)

    def factor_rhs(tau, factor, contract, n_rows):
        rhs = torch.empty((n_rows, n_amp), dtype = dtype2, device = device)
        if offload and bW < n_amp:
            # Contract each uploaded target block with all rank blocks before releasing it.
            rhs.zero_()
            for P0, P1, Uc in target_blocks():
                for W0 in range(0, n_amp, bW):
                    W1 = min(W0 + bW, n_amp)
                    Ut = torch.einsum('iaP, PW->iaW', Uc, tau[P0:P1, W0:W1])
                    rhs[:, W0:W1].add_(torch.einsum(contract, factor[W0:W1], Ut))
                    del Ut
                del Uc
            return rhs

        for W0 in range(0, n_amp, bW):
            W1 = min(W0 + bW, n_amp)
            if offload:
                Ut = torch.zeros((nocc, nvir, W1 - W0), dtype = dtype2, device = device)
                for P0, P1, Uc in target_blocks():
                    Ut += torch.einsum('iaP, PW->iaW', Uc, tau[P0:P1, W0:W1])
                    del Uc
            else:
                Ut = torch.einsum('iaP, PW->iaW', U_P, tau[:, W0:W1])
            rhs[:, W0:W1] = torch.einsum(contract, factor[W0:W1], Ut)
            del Ut
        return rhs

    for _ in range(niter):
        xo_old, yv_old, tau_old = xo, yv, tau
        # xo and yv use the same tau, and yv and tau use the same updated xo.
        tau_gram = tau.T @ tau
        rhs = factor_rhs(tau, yv, 'Wa, iaW->iW', nocc)
        Gram = (yv @ yv.T).mul_(tau_gram)
        xo = als_solve(Gram, rhs.T, reg, I)
        del Gram, rhs

        xo_gram = xo @ xo.T
        rhs = factor_rhs(tau, xo, 'Wi, iaW->aW', nvir)
        Gram = xo_gram * tau_gram
        del tau_gram
        yv = als_solve(Gram, rhs.T, reg, I)
        del Gram, rhs

        # tau update
        rhs = torch.empty((n_rr, n_amp), dtype = dtype2, device = device)
        for P0, P1, Uc in target_blocks():
            Uy = torch.einsum('iaP, Wa->iPW', Uc, yv)
            rhs[P0:P1] = torch.einsum('Wi, iPW->PW', xo, Uy)
            del Uc, Uy
        Gram = (yv @ yv.T).mul_(xo_gram)
        del xo_gram
        tau = als_solve(Gram, rhs.T, reg, I).T
        del Gram, rhs
        dx = (xo - xo_old).abs().max() / xo.abs().max()
        dy = (yv - yv_old).abs().max() / yv.abs().max()
        dt = (tau - tau_old).abs().max() / tau.abs().max()
        if max(dx, dy, dt) <= tol:
            break

    return xo, yv

def normalize_amplitude_factors(xo, yv, n_amp):
    x_norm = torch.linalg.vector_norm(xo, dim = 1)
    y_norm = torch.linalg.vector_norm(yv, dim = 1)
    if ((x_norm > 0) & (y_norm > 0) & torch.isfinite(x_norm) & torch.isfinite(y_norm)).all():
        xo /= x_norm[:, None]
        yv /= y_norm[:, None]
        return xo, yv, n_amp
    del x_norm, y_norm

    if not (torch.isfinite(xo).all() & torch.isfinite(yv).all()):
        raise FloatingPointError("Nonfinite amplitude CP factors before normalization")

    # Test for exact zeros and scale first to avoid norm underflow or overflow.
    x_scale = xo.abs().amax(dim = 1)
    y_scale = yv.abs().amax(dim = 1)
    keep = (x_scale > 0) & (y_scale > 0)
    active_rank = int(keep.sum())
    if active_rank == 0:
        raise RuntimeError("Amplitude CP fit returned no nonzero product factors")
    if active_rank < n_amp:
        print(" dropped %d zero amplitude CP factors" % (n_amp - active_rank), flush = True)
    x = xo[keep].double() / x_scale[keep, None]
    y = yv[keep].double() / y_scale[keep, None]
    del x_scale, y_scale, keep
    x /= torch.linalg.vector_norm(x, dim = 1)[:, None]
    y /= torch.linalg.vector_norm(y, dim = 1)[:, None]
    return x.to(xo.dtype), y.to(yv.dtype), active_rank


def ls_thc_eri(L_ia, n_thc, rcond_g, niter = 500, tol = 1.0e-8, reg = 1.0e-6, chunk = 0, diag = 0, line_search = 1):
    # Unweighted ALS LS-THC of the (ia|Q) vectors (Eq.20), Q-chunked
    offload = not isinstance(L_ia, torch.Tensor)
    if offload:
        L_cpu = L_ia.data
        device = L_ia.device
    else:
        L_cpu = L_ia
        device = L_cpu.device
    naux, nocc, nvir = L_cpu.shape
    dtype2 = L_cpu.dtype

    xo, yv, tau = svd_cp_init(L_cpu, n_thc, nocc, nvir, naux, dtype2, device)
    I = torch.eye(n_thc, dtype = dtype2, device = device)

    elem = torch.finfo(dtype2).bits // 8
    if device.type == 'cuda':
        free = torch.cuda.mem_get_info(device)[0]
        budget = max(64 << 20, int(0.10 * free))
    else:
        budget = 2 << 30
    if chunk <= 0:
        chunk = budget // (4 * nocc * max(nvir, n_thc) * elem)
    chunk = max(1, min(chunk, naux))
    bW = max(1, min(n_thc, budget // (4 * nocc * nvir * elem)))
    reuse_ut = bW == n_thc
    normB2 = (torch.linalg.vector_norm(L_cpu) ** 2).to(device)
    for _it in range(niter):
        xo_old, yv_old, tau_old = xo, yv, tau
        # xo update, W-chunked to avoid a full (nocc, nvir, n_thc) temporary
        rhs = torch.empty((n_thc, nocc), dtype = dtype2, device = device)
        for W0 in range(0, n_thc, bW):
            W1 = min(W0 + bW, n_thc)
            Ut = torch.zeros(nocc, nvir, W1 - W0, dtype = dtype2, device = device)
            for Q0 in range(0, naux, chunk):
                Q1 = min(Q0 + chunk, naux)
                Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                Ut += torch.einsum('iaQ, QW->iaW', Uc, tau[Q0:Q1, W0:W1])
                del Uc
            rhs[W0:W1] = torch.einsum('Wa, iaW->Wi', yv[W0:W1], Ut)
            if not reuse_ut:
                del Ut
        tau_gram = tau.T @ tau
        Gram = (yv @ yv.T) * tau_gram
        xo = als_solve(Gram, rhs, reg, I)
        del rhs
        rhs = torch.empty((n_thc, nvir), dtype = dtype2, device = device)
        if reuse_ut:
            # tau has not changed; keep the single rank block through the xo solve.
            rhs[:] = torch.einsum('Wi, iaW->Wa', xo, Ut)
            del Ut
        else:
            for W0 in range(0, n_thc, bW):
                W1 = min(W0 + bW, n_thc)
                Ut = torch.zeros(nocc, nvir, W1 - W0, dtype = dtype2, device = device)
                for Q0 in range(0, naux, chunk):
                    Q1 = min(Q0 + chunk, naux)
                    Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                    Ut += torch.einsum('iaQ, QW->iaW', Uc, tau[Q0:Q1, W0:W1])
                    del Uc
                rhs[W0:W1] = torch.einsum('Wi, iaW->Wa', xo[W0:W1], Ut)
                del Ut
        Gram = (xo @ xo.T) * tau_gram
        del tau_gram
        yv = als_solve(Gram, rhs, reg, I)
        del rhs
        rhs = torch.empty(naux, n_thc, dtype = dtype2, device = device)
        for Q0 in range(0, naux, chunk):
            Q1 = min(Q0 + chunk, naux)
            Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
            Uy = torch.einsum('iaQ, Wa->iQW', Uc, yv)
            rhs[Q0:Q1] = torch.einsum('Wi, iQW->QW', xo, Uy)
            del Uc, Uy
        Gram = (xo @ xo.T) * (yv @ yv.T)
        tau = als_solve(Gram, rhs.T, reg, I).T
        if line_search:
            rho = min((_it + 1.0) ** (1.0 / 3.0), 5.0)
            xo_ext = xo_old + rho * (xo - xo_old)
            yv_ext = yv_old + rho * (yv - yv_old)
            tau_ext = tau_old + rho * (tau - tau_old)
            sse = torch.zeros((), dtype = dtype2, device = device)
            sse_ext = torch.zeros((), dtype = dtype2, device = device)
            for Q0 in range(0, naux, chunk):
                Q1 = min(Q0 + chunk, naux)
                Uc = L_cpu[Q0:Q1].permute(1, 2, 0).to(device)
                fit = torch.einsum('Wi, Wa, QW->iaQ', xo, yv, tau[Q0:Q1])
                fit_ext = torch.einsum('Wi, Wa, QW->iaQ', xo_ext, yv_ext, tau_ext[Q0:Q1])
                diff = Uc - fit
                diff_ext = Uc - fit_ext
                sse += torch.sum(diff * diff)
                sse_ext += torch.sum(diff_ext * diff_ext)
                del Uc, fit, fit_ext, diff, diff_ext
            if sse_ext < sse:
                xo, yv, tau = xo_ext, yv_ext, tau_ext
            del xo_ext, yv_ext, tau_ext, sse, sse_ext
        dx = (xo - xo_old).abs().max() / xo.abs().max()
        dy = (yv - yv_old).abs().max() / yv.abs().max()
        dt = (tau - tau_old).abs().max() / tau.abs().max()
        if diag and (_it % 100 == 0 or _it == niter - 1):
            G_amp = (xo @ xo.T) * (yv @ yv.T)
            z_tmp = tau.T @ tau
            ip = torch.sum(rhs * tau)
            fit2 = torch.sum(G_amp * z_tmp)
            rel = torch.sqrt(torch.clamp(normB2 - 2.0 * ip + fit2, min = 0.0) / normB2)
            print(" THC-ALS %4d  rel = %.3e  d(x,y,t) = %.2e %.2e %.2e" %
                  (_it, rel.item(), dx.item(), dy.item(), dt.item()), flush = True)
            del G_amp, z_tmp, ip, fit2, rel
        if max(dx, dy, dt) <= tol:
            break

    if diag:
        S = (xo @ xo.T) * (yv @ yv.T)
        ev_S = torch.linalg.eigvalsh(0.5 * (S + S.T))
        keep_S = (ev_S >= rcond_g).sum().item()
        print(" S_KL eig min/max = %.3e %.3e  kept = %d/%d" % (ev_S[0].item(), ev_S[-1].item(), keep_S, n_thc), flush = True)
        del S, ev_S

    # Use the fitted ALS coefficients directly; avoids S^-1 amplification
    z = tau.T @ tau
    z = 0.5 * (z + z.T)
    return xo, yv, z

def mp2_pair_spectrum(po, hv, metric, eo, ev, rank_limit, dtype):
    # The MP2 reference uses the original ovov THC factors and exact gaps.
    ninterp, nocc = po.shape
    nvir = hv.shape[1]
    nov = nocc * nvir
    column_on_gpu = nov > 512 and po.is_cuda
    spectrum_device = po.device if column_on_gpu else torch.device('cpu')
    if column_on_gpu:
        po_gpu, hv_gpu, metric_gpu = po, hv, metric
    po, hv, metric = po.cpu(), hv.cpu(), metric.cpu()
    gaps = (ev.cpu().double()[None, :] - eo.cpu().double()[:, None]).flatten()
    if not torch.all(gaps > 0):
        raise RuntimeError("MP2 initialization requires positive orbital-energy gaps")
    if not column_on_gpu:
        pairs = (po.T[:, None, :] * hv.T[None, :, :]).reshape(nov, ninterp)
        del po, hv
    tile_size = max(1, min(nov, (128 << 20) // (16 * max(ninterp, nov if nov <= 512 else rank_limit))))

    if nov <= 512:
        core = torch.empty((nov, nov), dtype = torch.float64)
        for p0 in range(0, nov, tile_size):
            p1 = min(p0 + tile_size, nov)
            block = (pairs[p0:p1] @ metric) @ pairs.T
            core[p0:p1] = -block.double() / (gaps[p0:p1, None] + gaps[None, :])
            del block
        values, vectors = torch.linalg.eigh(0.5 * (core + core.T))
        return values.to(dtype), vectors.to(dtype), 0.0

    metric64 = metric.double()
    diag = torch.empty(nov, dtype = torch.float64)
    for p0 in range(0, nov, tile_size):
        p1 = min(p0 + tile_size, nov)
        if column_on_gpu:
            rows = torch.arange(p0, p1, device = 'cpu')
            tile = (po.T[rows // nvir] * hv.T[rows % nvir]).double()
        else:
            tile = pairs[p0:p1].double()
        diag[p0:p1] = ((tile @ metric64) * tile).sum(1) / (2.0 * gaps[p0:p1])
        del tile
    diag.clamp_min_(0.0)
    pivot_tol = 1.0e-4 * diag.max().item()
    limit = min(nov, ninterp + rank_limit)
    capacity = min(64, limit)
    factors = torch.empty((capacity, nov), dtype = dtype)
    rank = 0
    while rank < limit:
        pivot = diag.argmax().item()
        pivot_diag = diag[pivot].item()
        if pivot_diag <= pivot_tol:
            break
        if rank == capacity:
            capacity = min(limit, 2 * capacity)
            larger = torch.empty((capacity, nov), dtype = dtype)
            larger[:rank] = factors
            factors = larger
            del larger
        if column_on_gpu:
            i, a = divmod(pivot, nvir)
            weights = metric_gpu @ (po_gpu[:, i] * hv_gpu[:, a])
            numerator = ((po_gpu.T * weights[None, :]) @ hv_gpu).reshape(-1).cpu()
            del weights
        else:
            numerator = pairs @ (metric @ pairs[pivot])
        column = numerator.double() / (gaps + gaps[pivot])
        del numerator
        if rank:
            column -= (factors[:rank].T @ factors[:rank, pivot].contiguous()).double()
        root = np.sqrt(pivot_diag)
        column /= root
        column[pivot] = root
        factors[rank] = column
        diag.sub_(column.square()).clamp_min_(0.0)
        diag[pivot] = 0.0
        rank += 1
        del column

    remainder_trace = diag.sum().item()
    if column_on_gpu:
        del po_gpu, hv_gpu, metric_gpu, po, hv
    else:
        del pairs
    del metric64, diag, gaps
    if not rank:
        return torch.zeros(1, dtype = dtype), torch.zeros((nov, 1), dtype = dtype), 0.0

    factors = factors[:rank]
    tile_size = max(1, min(nov, (128 << 20) // (16 * rank)))

    def factor_spectrum(work_device):
        gpu = work_device.type == 'cuda'
        gram = torch.zeros((rank, rank), dtype = torch.float64, device = work_device)
        for p0 in range(0, nov, tile_size):
            block = factors[:, p0:p0 + tile_size]
            if gpu:
                tile = block.contiguous().to(work_device, dtype = torch.float64)
                gram.addmm_(tile, tile.T)
            else:
                tile = block.double().contiguous()
                gram += tile @ tile.T
            del block, tile
        gram = gram.cpu()
        values, directions = torch.linalg.eigh(gram)
        del gram
        keep = values > torch.finfo(torch.float64).eps * rank * values[-1]
        values, directions = values[keep], directions[:, keep] * values[keep].rsqrt()
        del keep
        directions = directions.to(work_device)
        vectors = torch.empty((nov, values.numel()), dtype = dtype)
        for p0 in range(0, nov, tile_size):
            p1 = min(p0 + tile_size, nov)
            block = factors[:, p0:p1]
            if gpu:
                tile = block.contiguous().to(work_device, dtype = torch.float64)
                vectors[p0:p1] = (tile.T @ directions).to(dtype).cpu()
                del tile
            else:
                vectors[p0:p1] = block.T.double() @ directions
            del block
        return values, vectors

    spectrum = None
    try:
        spectrum = factor_spectrum(spectrum_device)
    except torch.cuda.OutOfMemoryError:
        if not column_on_gpu:
            raise
        warnings.warn("MP2 spectrum buffers did not fit. Computing the Gram matrix and back-projection on CPU.", RuntimeWarning)
    if spectrum is None:
        spectrum = factor_spectrum(torch.device('cpu'))
    values, vectors = spectrum
    del spectrum
    ref_bound = remainder_trace / values.norm().item()
    print(" MP2 Cholesky rank = %d  relative trace bound = %.3e" % (rank, ref_bound), flush = True)
    return (-values).to(dtype), vectors, ref_bound


def sylvester_spectrum(xo, yv, eo, ev, transform):
    xo64, yv64 = xo.double(), yv.double()
    H = (xo64 @ xo64.T) * ((yv64 * ev.double()[None, :]) @ yv64.T)
    H -= (yv64 @ yv64.T) * ((xo64 * eo.double()[None, :]) @ xo64.T)
    transform = transform.double()
    H = transform.T @ H @ transform
    gaps, rotation = torch.linalg.eigh(0.5 * (H + H.T))
    if not torch.all(gaps > 0):
        raise RuntimeError("The retained THC orbital-gap spectrum must be positive")
    return gaps, rotation


def solve_sylvester(rhs, gaps, omega = None):
    # In the orthonormal orbital-gap eigenbasis both Sylvester legs are diagonal.
    denominator = -(gaps[:, None] + gaps[None, :])
    if omega is not None:
        denominator += omega
        floor = torch.finfo(rhs.dtype).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
    return rhs / denominator

# =====================================================================
# CPU offload for the large (naux, ...) tensors
# with cpu_offload the naux-indexed tensors live in pinned CPU memory
# and each [s:e] chunk is streamed to the GPU just before use, so the GPU
# only ever holds one xchunk slice (device peak no longer grows with naux)
# =====================================================================

class AuxBuffer:
    __slots__ = 'data', 'device', 'pinned'

    def __init__(self, shape, dtype, device, pin = True):
        try:
            self.data = torch.empty(shape, dtype = dtype, pin_memory = pin)
            self.pinned = pin
        except Exception:
            self.data = torch.empty(shape, dtype = dtype)
            self.pinned = False
        self.device = device

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    def permute(self, *dims):
        out = AuxBuffer.__new__(AuxBuffer)
        out.data = self.data.permute(*dims)
        out.device = self.device
        out.pinned = self.pinned
        return out

    def to(self, dtype = None):
        if dtype is None or dtype == self.data.dtype:
            return self
        out = AuxBuffer.__new__(AuxBuffer)
        out.data = self.data.to(dtype) # full conversion happens on CPU
        out.device = self.device
        out.pinned = False
        return out

    def __getitem__(self, key):
        x = self.data[key]
        if isinstance(x, torch.Tensor) and not x.is_cuda:
            x = x.to(self.device, non_blocking = self.pinned)
        return x

    def __setitem__(self, key, value):
        if value.is_cuda:
            self.data[key].copy_(value.detach(), non_blocking = False)
        else:
            self.data[key].copy_(value)

def aux_zeros(shape, dtype, device, offload):
    if offload:
        b = AuxBuffer(shape, dtype, device, pin = True)
        b.data.zero_()
        return b
    return torch.zeros(shape, dtype = dtype, device = device)

def aux_empty(shape, dtype, device, offload):
    if offload:
        return AuxBuffer(shape, dtype, device, pin = True)
    return torch.empty(shape, dtype = dtype, device = device)

# prefetch the next chunk on a separate CUDA stream; reuse per-device streams and events
_PREFETCH_POOLS = {}

class _PrefetchPool:
    __slots__ = 'stream', 'events'

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device = device)
        self.events = [torch.cuda.Event() for _ in range(2)]

def _prefetch_pool(device):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    pool = _PREFETCH_POOLS.get(index)
    if pool is None:
        pool = _PrefetchPool(index)
        _PREFETCH_POOLS[index] = pool
    return pool

class Prefetch:
    __slots__ = 'bufs', 'naux', 'xchunk', 'cs', 'evs', 'offload'

    def __init__(self, bufs, naux, xchunk):
        self.bufs = bufs
        self.naux = naux
        self.xchunk = max(1, xchunk)
        self.offload = (torch.cuda.is_available()
                        and any(isinstance(b, AuxBuffer) and b.pinned for b in bufs))
        if self.offload:
            pool = _prefetch_pool(torch.cuda.current_device())
            self.cs = pool.stream
            self.evs = pool.events
        else:
            self.cs = None
            self.evs = None

    def _fetch(self, s, e, i):
        if self.offload:
            with torch.cuda.stream(self.cs):
                chunk = tuple(b[s:e] for b in self.bufs)
            self.evs[i].record(self.cs)
            return chunk
        return tuple(b[s:e] for b in self.bufs)

    def __iter__(self):
        n = self.naux
        x = self.xchunk
        s, e = 0, min(x, n)
        cur = self._fetch(s, e, 0)
        while s < n:
            s2, e2 = e, min(e + x, n)
            nxt = self._fetch(s2, e2, 1) if s2 < n else None
            if self.offload:
                torch.cuda.current_stream().wait_event(self.evs[0])
            yield s, e, *cur
            if self.offload:
                # prevent buffer reuse while the main stream still reads cur
                main = torch.cuda.current_stream()
                for t in cur:
                    t.record_stream(main)
            s, e, cur = s2, e2, nxt
            if s >= n:
                break
            if self.offload:
                self.evs[0], self.evs[1] = self.evs[1], self.evs[0]

class _CPTargetPrefetch:
    # Keep two target tiles in VRAM and reuse a slot only after its contractions finish.
    def __init__(self, host, block, device):
        self.host = host
        self.total, nocc, nvir = host.shape
        self.block = block
        self.compute = torch.cuda.current_stream(device)
        self.copy = torch.cuda.Stream(device = device)
        self.buffers = [torch.empty((block, nocc, nvir), dtype = host.dtype, device = device) for _ in range(2)]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.consumed = [torch.cuda.Event() for _ in range(2)]
        self.used = [False, False]
        for buffer in self.buffers:
            buffer.record_stream(self.copy)

    def _schedule(self, start, index):
        end = min(start + self.block, self.total)
        with torch.cuda.stream(self.copy):
            if self.used[index]:
                self.copy.wait_event(self.consumed[index])
            self.buffers[index][:end - start].copy_(self.host[start:end], non_blocking = True)
            self.ready[index].record(self.copy)

    def __iter__(self):
        self._schedule(0, 0)
        for step, start in enumerate(range(0, self.total, self.block)):
            index = step % 2
            end = min(start + self.block, self.total)
            self.compute.wait_event(self.ready[index])
            if end < self.total:
                self._schedule(end, 1 - index)
            yield start, end, self.buffers[index][:end - start].permute(1, 2, 0)
            self.consumed[index].record(self.compute)
            self.used[index] = True


# =====================================================================
# frozen-core helpers: number of core electrons per element (by period),
# used to derive the frozen core orbitals automatically for molecules
# containing atoms from different periods
# =====================================================================

_CORE_ELECTRONS_BY_Z = {}
for _z in range(1, 119):
    if _z <= 2:
        _n = 0
    elif _z <= 10:
        _n = 2
    elif _z <= 18:
        _n = 10
    elif _z <= 36:
        _n = 18
    elif _z <= 54:
        _n = 36
    elif _z <= 86:
        _n = 54
    else:
        _n = 86
    _CORE_ELECTRONS_BY_Z[_z] = _n

def configure_blocks(inp, norb, naux, nocc, nvir):
    given = (inp.vir_block, inp.occ_block, inp.aux_block)
    vals = [v if v is not None and v > 0 else 16 for v in given]
    vals[0] = min(nvir, vals[0])
    if inp.device.type != "cuda":
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    # Limit auxiliary blocks using the RI transform's temporary storage.
    elem = torch.empty((), dtype = inp.dtype).element_size()
    b = torch.empty((), dtype = inp.dtype2).element_size()
    ao_bytes = elem + (b if inp.dtype != inp.dtype2 else 0)
    bytes_per_aux = norb * norb * ao_bytes + nocc * (norb + nvir) * b
    aux_limit = max(1, min(naux, (4 << 30) // bytes_per_aux))
    vals[2] = min(vals[2], aux_limit)
    if all(v is not None and v > 0 for v in given):
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    free, _ = torch.cuda.mem_get_info(inp.device)
    budget = max(16.0e6, 0.10 * free)

    def choose(dim, row, square = 0):
        block = 1
        while block * 2 <= dim:
            trial = block * 2
            need = (2.0 * trial * row + trial * trial * square) * b
            if need > budget:
                break
            block = trial
        return block

    if inp.vir_block is None or inp.vir_block <= 0:
        vals[0] = choose(nvir, nocc * norb, nocc)
    if inp.occ_block is None or inp.occ_block <= 0:
        vals[1] = choose(nocc, naux * nvir, nvir * nvir)
    if inp.aux_block is None or inp.aux_block <= 0:
        vals[2] = min(choose(naux, max(norb * nocc, nocc * nvir)), aux_limit)
    inp.vir_block, inp.occ_block, inp.aux_block = vals
    print(" auto blocks: vir = %d occ = %d aux = %d (free GPU memory %.2f GB)" % (*vals, free / 1e9), flush = True)

    inp.vir_block = max(1, min(nvir, inp.vir_block))
    inp.occ_block = max(1, min(nocc, inp.occ_block))
    inp.aux_block = max(1, min(naux, inp.aux_block))

def auto_xchunk(inp, ninterp):
    if inp.xchunk > 0:
        return inp.xchunk
    elem = float(torch.empty(0, dtype = inp.dtype2).element_size())
    if inp.device.type == 'cuda':
        try:
            free, _ = torch.cuda.mem_get_info(inp.device)
            budget = max(16.0e6, inp.xchunk_mem_frac * free)
            n_conc = 8.0 # concurrent chains + staging
            xc = int(budget / (ninterp * ninterp * elem * n_conc))
            return max(1, min(1024, xc))
        except Exception:
            pass
    budget = max(8.0, inp.xchunk_mb) * 1.0e6
    return max(1, min(1024, int(budget / (ninterp * ninterp * elem))))


# =====================================================================
# ground-state solver: CCSDInput -> (partial CCSDOutput, internal state)
# =====================================================================

def half_transform_ao_ri(ao_integrals, weights, Cocc, Cvir, occupied, virtual, ao_block):
    """Contract CPU AO integrals into occupied and virtual half-transforms."""
    norb, _, naux = ao_integrals.shape
    nrows = weights.shape[0]
    tile_width = ao_block * norb
    elem, elem2 = weights.element_size(), Cocc.element_size()
    aux_block = max(1, min(naux, (128 << 20) // (tile_width * elem)))
    row_block = max(1, min(nrows, (512 << 20) // (tile_width * (elem + 3 * elem2))))
    ao_dtype = np.float32 if weights.dtype == torch.float32 else np.float64
    for a0 in range(0, norb, ao_block):
        a1 = min(a0 + ao_block, norb)
        for r0 in range(0, nrows, row_block):
            r1 = min(r0 + row_block, nrows)
            result = weights.new_zeros((r1 - r0, (a1 - a0) * norb))
            for p0 in range(0, naux, aux_block):
                p1 = min(p0 + aux_block, naux)
                tile = np.ascontiguousarray(
                    ao_integrals[a0:a1, :, p0:p1].transpose(2, 0, 1), dtype = ao_dtype)
                tile_device = torch.from_numpy(tile.reshape(p1 - p0, -1)).to(weights.device)
                result += weights[r0:r1, p0:p1] @ tile_device
                del tile, tile_device
            block = result.reshape(r1 - r0, a1 - a0, norb).to(Cocc.dtype)
            # AO integrals are symmetric in the two AO indices, so the same
            # row tile supplies the occupied half-transform's column tile.
            occupied[r0:r1, :, a0:a1] = Cocc.T @ block.transpose(1, 2).contiguous()
            if virtual is not None:
                virtual[r0:r1, a0:a1, :] = block @ Cvir
            del block, result


def project_offloaded_eri(eri_amp, xo, yv, po, hv, amplitude_pairs, n_amp, ninterp, nocc, nvir, ninterp_block, dtype, device):
    # Read disjoint ERI slabs and project each slab before accumulating the result.
    budget = 200_000_000 // xo.element_size()
    z_block = max(1, min(n_amp, budget // (ninterp * n_amp)))
    result = torch.zeros((n_amp, nocc, nvir), dtype = dtype, device = device)
    for Z0 in range(0, n_amp, z_block):
        Z1 = min(Z0 + z_block, n_amp)
        eri = eri_amp[:, :, Z0:Z1]
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            i_block = max(1, min(ninterp, budget // ((X1 - X0) * n_amp * (Z1 - Z0 + 2))))
            tmp24 = torch.zeros((X1 - X0, n_amp, Z1 - Z0), dtype = dtype, device = device)
            for left, right in amplitude_pairs:
                tmp22 = torch.einsum('Xa, Yia->XYi', yv[X0:X1], left)
                tmp23 = torch.einsum('Xi, Yia->XYa', xo[X0:X1], right)
                for I0 in range(0, ninterp, i_block):
                    I1 = min(I0 + i_block, ninterp)
                    tmp25 = torch.einsum('XYi, Ii->IXY', tmp22, po[I0:I1])
                    tmp26 = torch.einsum('XYa, Ia->IXY', tmp23, hv[I0:I1])
                    tmp28 = tmp25[:, :, :, None] * tmp26[:, :, None, Z0:Z1]
                    tmp28.addcmul_(tmp26[:, :, :, None], tmp25[:, :, None, Z0:Z1])
                    del tmp25, tmp26
                    tmp28.mul_(eri[I0:I1, None, :, :])
                    tmp24 += tmp28.sum(0)
                    del tmp28
                del tmp22, tmp23
            tmp29 = torch.einsum('Zi, XYZ->XYi', xo[Z0:Z1], tmp24)
            del tmp24
            result[X0:X1] += torch.einsum('Ya, XYi->Xia', yv, tmp29)
            del tmp29
        del eri
    return result


def solve_ground_state(inp):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print
    m_debug = inp.m_debug

    compile_enabled = device.type == "cuda"
    aux_zeros_fn = aux_zeros
    aux_empty_fn = aux_empty
    if compile_enabled:
        logging.getLogger("torch.utils._sympy.interp").setLevel(logging.ERROR)
        aux_zeros_fn = torch.compiler.disable(aux_zeros_fn)
        aux_empty_fn = torch.compiler.disable(aux_empty_fn)

    # RHF calculation with density fitting
    t_ = time.time()
    mol = gto.M(
        atom = inp.atom,
        basis = inp.basis,
        symmetry = inp.symmetry,
        unit = inp.unit,
        verbose = inp.verbose,
    )
    mf = scf.RHF(mol)
    mf = df.density_fit(mf, auxbasis = inp.aux_basis)
    mf.conv_tol = inp.scf_conv_tol
    if inp.hf_threads is None:
        e_scf = mf.kernel()
    else:
        print("", flush = True)
        if isinstance(inp.hf_threads, bool) or not isinstance(inp.hf_threads, (int, np.integer)) or inp.hf_threads <= 0:
            raise ValueError("hf_threads must be a positive integer or None")
        with lib.with_omp_threads(int(inp.hf_threads)):
            print(" HF OpenMP threads:", lib.num_threads(), flush = True)
            e_scf = mf.kernel()
    print(" HF energy: %.6f a.u." % e_scf, flush = True)
    print(" HF time:   %.6f s" % (time.time() - t_), flush = True)

    # coefficient and orbital energy
    C = torch.tensor(mf.mo_coeff, dtype = dtype, device = device)
    epsilon = torch.tensor(mf.mo_energy, dtype = dtype2, device = device)
    # preserve the original MO coefficient precision for the THC fit
    C_sel = torch.tensor(mf.mo_coeff, dtype = dtype2, device = device)

    nmo = C.shape[1]
    nocc = mol.nelectron // 2
    nvir = nmo - nocc
    norb = C.shape[0]
    print("\n nmo =", nmo, "nvir =", nvir, "nocc =", nocc, flush = True)

    ncore = sum(_CORE_ELECTRONS_BY_Z[z] for z in mol.atom_charges()) // 2 if inp.auto_frozen_core else 0
    nocc_act = nocc - ncore
    if ncore:
        print(" frozen core: ncore =", ncore, " active occupied =", nocc_act, flush = True)
        if ncore > nocc:
            raise ValueError("frozen core ncore = %d exceeds occupied orbitals %d; check basis / ECP" % (ncore, nocc))

    # canonicalize MO ordering by energy
    idx = torch.cat([torch.argsort(epsilon[:nocc]), nocc + torch.argsort(epsilon[nocc:])])
    C = C[:, idx]
    epsilon = epsilon[idx]

    idx_sel = idx
    C_sel = C_sel[:, idx_sel]
    idx_np = idx.cpu().numpy()
    mf.mo_coeff = mf.mo_coeff[:, idx_np]
    mf.mo_energy = mf.mo_energy[idx_np]
    del idx, idx_np

    # slices for active occupied and virtual orbitals (frozen core excluded)
    o = slice(ncore, nocc)
    v = slice(nocc, nmo)

    Cvir = C[:, v]
    Cocc = C[:, o]
    Cvir_sel = C_sel[:, v]
    Cocc_sel = C_sel[:, o]
    del C_sel

    # orbital energy
    eo = epsilon[ncore:nocc]
    ev = epsilon[nocc:]
    del idx_sel
    #print("\n eo:\n", eo.cpu().numpy(), flush = True)
    #print("\n ev:\n", ev.cpu().numpy(), flush = True)

    # from here on, nocc denotes the number of ACTIVE occupied orbitals (frozen-core orbitals excluded)
    nocc = nocc_act

    # orbital energy difference
    # (a, i), e[i] - e[a]
    Dai = eo[None, :] - ev[:, None]

    # ---- RI ----
    t_ = time.time()

    # auxiliary basis
    aux_basis = inp.aux_basis
    auxmol = df.addons.make_auxmol(mol, auxbasis = aux_basis)
    naux = auxmol.nao_nr()
    configure_blocks(inp, norb, naux, nocc, nvir)
    aux_block = inp.aux_block
    #vir_block = inp.vir_block
    #occ_block = inp.occ_block
    print(" blocks: vir = %d occ = %d aux = %d" % (inp.vir_block, inp.occ_block, inp.aux_block), flush = True)

    # (alpha, beta | A)
    A_ab_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e')
    # Keep FP64 integrals on the host and bound the AO tile sent to the GPU.
    rank_ao_block = max(1, min(norb, (512 << 20) // (8 * naux * norb)))

    # (Q|R)
    V_np = auxmol.intor('int2c2e')
    V = torch.tensor(V_np, dtype = torch.float64, device = device)
    del V_np, auxmol
    # diagonalize
    Ve, Vu = torch.linalg.eigh(V)

    # V^-1/2
    V_inv_half = (Vu * (Ve ** -0.5)) @ Vu.T
    del V, Ve, Vu

    # full ERI rank (CD rank) in float64 before the float32 RI transform
    H = torch.zeros((naux, naux), dtype = torch.float64, device = device)
    for a0 in range(0, norb, rank_ao_block):
        tile = A_ab_np[a0:a0 + rank_ao_block]
        tile = np.ascontiguousarray(tile.transpose(2, 0, 1), dtype = np.float64)
        ao_pairs = torch.from_numpy(tile.reshape(naux, -1)).to(device)
        H += ao_pairs @ ao_pairs.T
        del ao_pairs, tile
    G = V_inv_half @ H @ V_inv_half
    del H
    ev_eri = torch.linalg.eigvalsh(G)
    lam_eri = ev_eri.abs().max()
    n_cd = (ev_eri.abs() >= 1.0e-4 * lam_eri).sum().item()
    del G, ev_eri, lam_eri
    V_inv_half = V_inv_half.to(dtype)

    # Share the occupied half-transform with the deterministic solver when the precisions match.
    BC_o_fit = aux_empty_fn((naux, nocc, norb), dtype2, device, True)
    BC_v_a = aux_empty_fn((naux, norb, nvir), dtype, device, inp.cpu_offload) if dtype == dtype2 else None
    half_transform_ao_ri(A_ab_np, V_inv_half, Cocc_sel, Cvir_sel, BC_o_fit, BC_v_a, rank_ao_block)
    B_l_Q_ov = aux_empty_fn((naux, nocc, nvir), dtype2, device, True)
    for Q0, Q1, BC_o in Prefetch((BC_o_fit,), naux, aux_block):
        B_l_Q_ov[Q0:Q1] = BC_o @ Cvir_sel
        del BC_o
    del Cocc_sel, Cvir_sel

    if dtype == dtype2:
        BC_o_a = BC_o_fit if inp.cpu_offload else BC_o_fit.data.to(device)
        del BC_o_fit
    else:
        del BC_o_fit
        BC_o_a = aux_empty_fn((naux, nocc, norb), dtype, device, inp.cpu_offload)
        BC_v_a = aux_empty_fn((naux, norb, nvir), dtype, device, inp.cpu_offload)
        half_transform_ao_ri(A_ab_np, V_inv_half, Cocc, Cvir, BC_o_a, BC_v_a, rank_ao_block)
    del A_ab_np, V_inv_half

    print("\n RI matrix time: %.6f s" % (time.time() - t_), flush = True)
    print("")

    adaptive_thc_rank = use_adaptive_thc_rank(inp, fixed_rank = inp.flag_ccsd_t)

    # ---- THC ----
    t_ = time.time()
    thc_fit_reg = 1.0e-6
    nov = nocc * nvir
    n_thc = min(nov, naux, 2 * n_cd)
    po, hv, M_KL = ls_thc_eri(B_l_Q_ov, n_thc, inp.rcond_g,
                                niter = 200, tol = 1.0e-4, reg = thc_fit_reg,
                                diag = 1, line_search = 0)
    ninterp = po.shape[0]
    print(" THC time: %.6f s" % (time.time() - t_), flush = True)

    # Choose the chunk size for the solver stages.
    n_amp = min(nov, naux, max(1, 2 * n_cd))
    xchunk = auto_xchunk(inp, max(ninterp, n_amp))
    inp.xchunk = xchunk
    print("\n naux =", naux, " n_cd =", n_cd, " ninterp =", ninterp, flush = True)
    print(" xchunk =", xchunk, "\n", flush = True)

    if device.type == "cuda" and nov > 512:
        print(" MP2 subspace: integral columns, Gram and back-projection on GPU, Cholesky correction and eigensolve on CPU", flush = True)
    elif device.type == "cuda":
        print(" MP2 subspace: direct denominators and eigendecomposition on CPU", flush = True)

    # Construct the shared factors and initialize the MP2 core.
    def compute_common_factors(B_l_Q_ov, *, adaptive, rank_limit):
        # Blocked deterministic T2 intermediates; CPU caches avoid cubic GPU storage
        itemsize = torch.empty((), dtype = dtype2).element_size()
        n_amp = rank_limit
        # Trial relative Frobenius tolerances for energy-only calculations.
        mp2_tol, ri_tol = 0.05, 0.15

        def gpu_workspace(block):
            return 9.0 * block * n_amp * n_amp * itemsize

        def pow2_below(v):
            block = 1
            while 2 * block <= v:
                block *= 2
            return block

        def complete_pairs():
            xo = torch.zeros((nov, nocc), dtype = dtype2, device = device)
            yv = torch.zeros((nov, nvir), dtype = dtype2, device = device)
            pair = torch.arange(nov, device = device)
            xo[pair, pair // nvir] = 1.0
            yv[pair, pair % nvir] = 1.0
            return xo, yv

        def overlap_eigenpairs(xo, yv):
            x, y = xo.double(), yv.double()
            overlap = (x @ x.T) * (y @ y.T)
            return torch.linalg.eigh(0.5 * (overlap + overlap.T))

        def mp2_projection(xo, yv, block):
            c_amp4 = c_amp.reshape(nocc, nvir, eps_amp.numel())
            projected = torch.empty((xo.shape[0], eps_amp.numel()), dtype = dtype2, device = device)
            mode_block = eps_amp.numel()
            if c_amp.device != projected.device:
                mode_block = max(1, min(mode_block, (512 << 20) // (nov * itemsize)))
            for p0 in range(0, eps_amp.numel(), mode_block):
                p1 = min(p0 + mode_block, eps_amp.numel())
                modes = c_amp4[:, :, p0:p1].to(device)
                for start in range(0, xo.shape[0], block):
                    stop = min(start + block, xo.shape[0])
                    projected[start:stop, p0:p1] = torch.einsum('Xi, Xa, iaP->XP',
                                                                xo[start:stop], yv[start:stop], modes)
                del modes
            return projected

        def trial_projection(xo, yv):
            values, vectors = overlap_eigenpairs(xo, yv)
            keep = values >= inp.rcond_g
            # Whiten the retained overlap modes to measure an orthogonal projection.
            whiten = (vectors[:, keep] * values[keep].rsqrt()).T
            projected = whiten @ mp2_projection(xo, yv, min(64, xo.shape[0])).double()
            orthogonal_core = (projected * eps_amp[None, :]) @ projected.T
            mp2_loss = (1.0 - orthogonal_core.square().sum(dtype = torch.float64)
                        / mp2_norm_sq.clamp_min(torch.finfo(torch.float64).tiny)).clamp_min(0).sqrt().item()
            if mp2_norm_sq.item() == 0.0:
                mp2_loss = 0.0

            ri_norm_sq = torch.zeros((), dtype = torch.float64, device = device)
            ri_projected_sq = torch.zeros((), dtype = torch.float64, device = device)
            for start in range(0, naux, aux_block):
                stop = min(start + aux_block, naux)
                ri = U_P[:, :, n_mp2 + start:n_mp2 + stop].to(device, non_blocking = True)
                ri_norm_sq += ri.square().sum(dtype = torch.float64)
                ri_projection = whiten @ torch.einsum('Xi, Xa, iaQ->XQ', xo, yv, ri).double()
                ri_projected_sq += ri_projection.square().sum(dtype = torch.float64)
                del ri, ri_projection
            ri_loss = (1.0 - ri_projected_sq / ri_norm_sq).clamp_min(0).sqrt().item() if ri_norm_sq.item() > 0 else 0.0
            return mp2_loss, ri_loss, whiten, orthogonal_core

        # initialize T_KL
        t_amp = time.time()

        eps_amp, c_amp, ref_bound = mp2_pair_spectrum(po, hv, M_KL, eo, ev, rank_limit, dtype2)
        eps_amp = eps_amp.to(device)
        mp2_modes = eps_amp.numel()
        fit_rank, fit_targets = 0, 0
        print(" initialize MP2 subspace time: %.6f s" % (time.time() - t_amp), flush = True)

        whiten = orthogonal_core = None
        if adaptive:
            magnitudes, order = torch.sort(eps_amp.abs(), descending = True)
            squared = magnitudes.to(torch.float64).square()
            tail = squared.flip(0).cumsum(0).flip(0)
            mp2_norm_sq = tail[0]
            # Keep the original MP2 target cutoff for the fixed-rank fit.
            mp2_targets = max(1, int(torch.count_nonzero(tail > (mp2_tol / 4) ** 2 * mp2_norm_sq)))
            print(" amplitude rank fit: rank %d, MP2 tol %.3g, RI tol %.3g" % (n_amp, mp2_tol, ri_tol), flush = True)

        if n_amp == nov:
            # The linear rank budget already covers every occupied-virtual pair.
            xo, yv = complete_pairs()
            print(" amplitude joint basis: complete separable pairs", flush = True)
        else:
            n_mp2 = mp2_targets if adaptive else eps_amp.numel()
            n_fit = n_mp2 + naux
            fit_rank, fit_targets = n_amp, n_fit
            fit_shape = (n_fit, nocc, nvir) if device.type == 'cuda' else (nocc, nvir, n_fit)
            try:
                U_P = torch.empty(fit_shape, dtype = dtype2, pin_memory = device.type == 'cuda')
            except Exception:
                U_P = torch.empty(fit_shape, dtype = dtype2)
            if device.type == 'cuda':
                U_P = U_P.permute(1, 2, 0)

            # Give MP2 and RI unit group weight. The adaptive fit also weights MP2 modes by |eigenvalue|.
            if adaptive:
                weights = magnitudes[:n_mp2].cpu()
                weights = weights / torch.linalg.vector_norm(weights).clamp_min(torch.finfo(dtype2).tiny)
                mode_order = order[:n_mp2].to(c_amp.device)
                U_P[:, :, :n_mp2] = c_amp[:, mode_order].reshape(nocc, nvir, n_mp2).cpu() * weights
            else:
                U_P[:, :, :n_mp2] = c_amp.reshape(nocc, nvir, n_mp2).cpu() / np.sqrt(n_mp2)
            ri_host = B_l_Q_ov if isinstance(B_l_Q_ov, torch.Tensor) else B_l_Q_ov.data
            for Q0 in range(0, naux, xchunk):
                Q1 = min(Q0 + xchunk, naux)
                U_P[:, :, n_mp2 + Q0:n_mp2 + Q1].copy_(ri_host[Q0:Q1].permute(1, 2, 0))
            del ri_host
            norm = torch.linalg.vector_norm(U_P[:, :, n_mp2:n_mp2 + naux])
            if norm > 0:
                U_P[:, :, n_mp2:n_mp2 + naux] /= norm
            del norm

            initializer = None
            if adaptive and U_P.device.type == 'cpu' and device.type == 'cuda':
                initializer = make_amplitude_cp_initializer(U_P, device)
            xo, yv = cp_projectors(U_P, n_amp, niter = 200, tol = 1.0e-4, reg = thc_fit_reg, device = device, initializer = initializer)
            xo, yv, n_amp = normalize_amplitude_factors(xo, yv, n_amp)
            if adaptive:
                mp2_loss, ri_loss, whiten, orthogonal_core = trial_projection(xo, yv)
                print(" amplitude rank trial %d: MP2 residual %.4g, RI residual %.4g" % (n_amp, mp2_loss, ri_loss), flush = True)
                if not (mp2_loss + ref_bound <= mp2_tol and ri_loss <= ri_tol):
                    print(" amplitude rank limit reached before both fit tolerances were met", flush = True)
            del initializer, U_P
            print(" amplitude joint basis: MP2 / RI = %d / %d" % (n_mp2, naux), flush = True)

        if whiten is None:
            ev_S, evec_S = overlap_eigenpairs(xo, yv)
            if inp.m_debug:
                keep_Samp = (ev_S >= inp.rcond_g).sum().item()
                print(" S_amp eig min/max = %.3e %.3e  kept = %d/%d" %
                    (ev_S[0].item(), ev_S[-1].item(), keep_Samp, n_amp), flush = True)
            keep = ev_S >= inp.rcond_g
            if not torch.any(keep):
                raise RuntimeError("Ground-state amplitude basis has no usable overlap modes")
            whiten = (evec_S[:, keep] * ev_S[keep].rsqrt()).T
            del ev_S, evec_S, keep

        O_amp = (xo @ po.T) * (yv @ hv.T)
        M_amp = O_amp @ M_KL @ O_amp.T
        del O_amp

        if inp.ninterp_block > 0:
            ninterp_block = min(inp.ninterp_block, n_amp)
        elif device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            chunk_bytes = 16.0 * xchunk * n_amp * n_amp * itemsize
            diis_bytes = 2.0 * (inp.diis_max_count + 1) * (nvir * nocc + n_amp * n_amp) * itemsize
            live_bytes = 16.0 * n_amp * n_amp * itemsize
            reserve_bytes = chunk_bytes + diis_bytes + live_bytes
            target_bytes = max(0.0, inp.ninterp_mem_frac * (free_bytes - reserve_bytes))
            block = pow2_below(n_amp)
            while block > 1 and gpu_workspace(block) > target_bytes:
                block //= 2
            ninterp_block = block
        else:
            ninterp_block = min(64, n_amp)
        ninterp_block = max(1, min(n_amp, ninterp_block))
        inp.ninterp_block = ninterp_block
        print(" THC block: KL = %d" % ninterp_block, flush = True)

        # Least-squares MP2 core and the orbital-gap spectrum on the same overlap modes.
        if orthogonal_core is None:
            projected = whiten @ mp2_projection(xo, yv, ninterp_block).double()
            orthogonal_core = (projected * eps_amp[None, :]) @ projected.T
            del projected
        T_KL = (whiten.T @ orthogonal_core @ whiten).to(dtype2)
        T_KL = 0.5 * (T_KL + T_KL.T)
        gaps, rotation = sylvester_spectrum(xo, yv, eo, ev, whiten.T)
        sylvester_vectors = (whiten.T @ rotation).to(dtype2)
        sylvester_gaps = gaps.to(dtype2)
        del eps_amp, c_amp, whiten, orthogonal_core, gaps, rotation
        print(" amplitude THC rank n_amp = %d" % n_amp, flush = True)
        print(" THC for t2 time: %.6f s" % (time.time() - t_amp), flush = True)
        return xo, yv, T_KL, M_amp, n_amp, ninterp_block, sylvester_vectors, sylvester_gaps, mp2_modes, fit_rank, fit_targets

    amp_rank_limit = n_amp
    xo, yv, T_KL, M_amp, n_amp, ninterp_block, sylvester_vectors, sylvester_gaps, mp2_modes, fit_rank, fit_targets = compute_common_factors(B_l_Q_ov, adaptive = adaptive_thc_rank, rank_limit = amp_rank_limit)

    B_l_Q_oo = aux_zeros_fn((naux, nocc, nocc), dtype, device, inp.cpu_offload)
    B_l_Q_vo = aux_zeros_fn((naux, nvir, nocc), dtype, device, inp.cpu_offload)
    B_l_Q_vv = aux_zeros_fn((naux, nvir, nvir), dtype, device, inp.cpu_offload)

    if not inp.cpu_offload:
        B_l_Q_ov = B_l_Q_ov.data.to(device = device, dtype = dtype)
    elif dtype != dtype2:
        B_ov = aux_empty_fn((naux, nocc, nvir), dtype, device, True)
        B_ov.data.copy_(B_l_Q_ov.data)
        B_l_Q_ov = B_ov
        del B_ov

    # Reserve the iteration workspace before keeping the hot integral bridge on GPU.
    workspace = ground_state_workspace(inp, ninterp, n_amp, nocc, nvir, naux)
    ninterp_block_x, bridge, core, a6, a7, chunk_work, diis_work, cache_build, a1_transfer = workspace
    a1_offload = device.type == 'cuda' and inp.cpu_offload
    eri_amp_offload = a1_offload
    if a1_offload:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        free_bytes += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        eri_cache_bytes = ninterp * n_amp * n_amp * torch.empty((), dtype = dtype2).element_size()
        iteration_bytes = bridge + core + max(a6, a7, cache_build, a1_transfer) + chunk_work + diis_work
        eri_amp_offload = eri_cache_bytes + iteration_bytes > 0.9 * free_bytes
    try:
        eri_amp = aux_empty_fn((ninterp, n_amp, n_amp), dtype2, device, eri_amp_offload)
    except torch.cuda.OutOfMemoryError:
        if not a1_offload or eri_amp_offload:
            raise
        eri_amp_offload = True
        eri_amp = aux_empty_fn((ninterp, n_amp, n_amp), dtype2, device, eri_amp_offload)

    try:
        estimate_memory_usage(inp, norb, ninterp, n_amp, nocc, nvir, naux,
                              mp2_modes = mp2_modes, amp_rank_limit = amp_rank_limit, rank_ao_block = rank_ao_block,
                              fit_rank = fit_rank, fit_targets = fit_targets, adaptive_thc_rank = adaptive_thc_rank,
                              eri_amp_offload = eri_amp_offload, ncore = ncore)
    except Exception as e:
        print(" [memory estimate skipped: %s]" % e, flush = True)

    C_KL = xo @ xo.T
    D_KL = yv @ yv.T
    WW_amp = C_KL * D_KL

    # overlap bridge (n_amp x ninterp) and T2 exchange density
    X = xo @ po.T
    Y = yv @ hv.T
    D_amp = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
    for M0 in range(0, ninterp, ninterp_block):
        M1 = min(M0 + ninterp_block, ninterp)
        C_blk = torch.einsum('MN, XN, YN->XYM', M_KL[M0:M1], Y, X)
        D_amp += torch.einsum('XM, YM, XYM->XY', X[:, M0:M1], Y[:, M0:M1], C_blk)
        del C_blk

    # Offload the exchange cache before the more frequently read integral bridge.
    A1 = aux_empty_fn((n_amp, ninterp, n_amp), dtype2, device, a1_offload)
    for P0 in range(0, n_amp, ninterp_block):
        P1 = min(P0 + ninterp_block, n_amp)
        A1[P0:P1] = torch.einsum('PS, RS, QS->PRQ', Y[P0:P1], M_KL, X)
    A1v = A1.permute(0, 2, 1)
    # O(ninterp**2 * n_amp**2); avoid repeating this work in projector blocks.
    for K0 in range(0, n_amp, ninterp_block):
        K1 = min(K0 + ninterp_block, n_amp)
        tmp0 = X[K0:K1, None, :] * Y[None, :, :]
        for I0 in range(0, ninterp, ninterp_block_x):
            I1 = min(I0 + ninterp_block_x, ninterp)
            eri_amp[I0:I1, K0:K1] = torch.einsum('IJ, YZJ->IYZ', M_KL[I0:I1], tmp0)
        del tmp0

    phi_amp = xo[:, :, None] * yv[:, None, :]

    # ---- initial amplitudes ----
    t_ = time.time()

    # t1
    t1 = torch.zeros((nvir, nocc), dtype = dtype, device = device)

    def compute_correlation_energy(t1, T_KL):
        t1 = t1.to(dtype2)
        EJ = 0.0
        EK = 0.0

        # t2_J
        EJ += torch.sum(T_KL * M_amp)
        # t2_K
        EK += torch.sum(T_KL * D_amp)

        # t1_J
        tmp0 = hv @ t1
        tmp1 = torch.sum(po * tmp0, axis = 1)
        EJ += torch.sum(tmp1 @ M_KL @ tmp1)
        # t1_K
        tmp2 = po @ tmp0.T
        EK += torch.sum(tmp2 * M_KL * tmp2.T)

        if m_debug:
            print(" EJ: %.6f a.u." % EJ.item(), flush = True)
            print(" EK: %.6f a.u." % EK.item(), flush = True)
            print("", flush = True)

        return 2.0 * EJ - EK

    def compute_F(t1, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, dtype, device):
        # initialize
        Foo_hat = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        Fov_hat = torch.zeros((nocc, nvir), dtype = dtype, device = device)
        Fvo_hat = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        Fvv_hat = torch.zeros((nvir, nvir), dtype = dtype, device = device)

        for _, _, Bov, Bvo, Boo, Bvv in Prefetch(
            (B_l_Q_ov, B_l_Q_vo, B_l_Q_oo, B_l_Q_vv), naux, xchunk):
            Bov = Bov.to(dtype)

            tmp0 = torch.einsum('Qia, ai->Q', Bov, t1)
            tmp1 = t1 @ Bov
            tmp2 = t1 @ Boo

            Foo_hat += 2.0 * torch.einsum('Q, Qij->ij', tmp0, Boo) - torch.bmm(Bov, tmp2).sum(0)
            Fov_hat += 2.0 * torch.einsum('Q, Qib->ib', tmp0, Bov) - torch.bmm(Bov, tmp1).sum(0)
            Fvo_hat += 2.0 * torch.einsum('Q, Qai->ai', tmp0, Bvo) - torch.bmm(Bvv, tmp2).sum(0)
            Fvv_hat += 2.0 * torch.einsum('Q, Qab->ab', tmp0, Bvv) - torch.bmm(Bvv, tmp1).sum(0)

        Foo_hat += torch.diag(eo)
        Fvv_hat += torch.diag(ev)
        Fvo_hat -= Dai * t1

        if m_debug:
            print("\n Foo_hat:\n", Foo_hat.cpu().numpy(), flush = True)
            print("\n Fov_hat:\n", Fov_hat.cpu().numpy(), flush = True)
            print("\n Fvo_hat:\n", Fvo_hat.cpu().numpy(), flush = True)
            print("\n Fvv_hat:\n", Fvv_hat.cpu().numpy(), flush = True)
            print("", flush = True)

        return Foo_hat, Fov_hat, Fvo_hat, Fvv_hat

    def update_t1(t1, T_KL, B_l_Q_oo, B_l_Q_vv, Fov_hat, Fvo_hat, dtype, device):
        t1 = t1.to(dtype2)
        Fov_hat = Fov_hat.to(dtype2)

        # initialize
        omega_G = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_H = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_I = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        omega_J = torch.zeros((nvir, nocc), dtype = dtype2, device = device)

        omega_J += Fvo_hat.to(dtype2)

        # J
        tmp1 = yv @ Fov_hat.T
        tmp2 = torch.sum(xo * tmp1, axis = 1)
        tmp3 = xo @ tmp1.T
        tmp_I_inter = 2.0 * torch.diag(T_KL @ tmp2) - tmp3 * T_KL.T
        omega_I += yv.T @ tmp_I_inter @ xo

        # K
        for _, _, Bov, Bvv, Boo in Prefetch((B_l_Q_ov, B_l_Q_vv, B_l_Q_oo), naux, xchunk):
            Bov, Bvv, Boo = [q.to(dtype2) for q in (Bov, Bvv, Boo)]
            Tmp0 = xo @ Bov
            Tmp1 = torch.einsum('QWa, Wa->QW', Tmp0, yv)
            Tmp2 = (Tmp0 @ yv.T).transpose(1, 2)
            Yvo_J_pre = Tmp1 @ T_KL.T
            Yvo_K_pre = (Tmp2 * T_KL[None]).transpose(1, 2) @ xo
            Yvo = 2.0 * torch.einsum('Wi, Wc, QW->Qci', xo, yv, Yvo_J_pre) - (Yvo_K_pre.transpose(1, 2) @ yv).transpose(1, 2)
            omega_G += torch.bmm(Bvv, Yvo).sum(0)
            omega_H -= torch.bmm(Yvo, Boo).sum(0)

        # sum up
        omega = omega_G + omega_H + omega_I + omega_J

        if m_debug:
            print("\n omega_G:\n", omega_G.cpu().numpy(), flush = True)
            print("\n omega_H:\n", omega_H.cpu().numpy(), flush = True)
            print("\n omega_I:\n", omega_I.cpu().numpy(), flush = True)
            print("\n omega_J:\n", omega_J.cpu().numpy(), flush = True)
            print("\n omega:\n", omega.cpu().numpy(), flush = True)
            print("\n t1_update:\n", (t1 + omega / Dai).cpu().numpy(), flush = True)
            print("", flush = True)

        return (t1 + omega / Dai).to(dtype), omega.to(dtype)

    def qchunk_body(Boo, Bov, Bvo, Bvv, xo, yv, C_KL, D_KL, T_KL, phi_amp, WT2, n_amp, n_amp_block):
        # Omega F
        tmp0 = torch.einsum('Qai, Aa->QAi', Bvo, yv)
        tmp1 = torch.einsum('QAi, Ai->QA', tmp0, xo)
        dF = tmp1.T @ tmp1
        # Omega B
        tmp2 = torch.einsum('Qki, Kk->QKi', Boo, xo)
        tmp3 = torch.einsum('QKi, Ai->QAK', tmp2, xo)
        tmp4 = tmp3 * D_KL[None, :, :]
        tmp5 = torch.einsum('QAK, KL->QAL', tmp4, T_KL)
        dA = torch.einsum('QAL, QBL->AB', tmp5, tmp4)
        # Omega A
        tmp6 = torch.einsum('Qac, Kc->QKa', Bvv, yv)
        tmp7 = torch.einsum('QKa, Aa->QAK', tmp6, yv)
        tmp8 = tmp7 * C_KL[None, :, :]
        tmp9 = torch.einsum('QAK, KL->QAL', tmp8, T_KL)
        dB = torch.einsum('QAL, QBL->AB', tmp9, tmp8)
        # Omega C ladder cross
        dC = - torch.einsum('QBL, QAL->AB', tmp4, tmp9)
        # Omega D ring + Omega C-linear
        tmp10 = torch.einsum('Qkc, Lkc->QL', Bov, phi_amp)
        dD = 2.0 * ((tmp1.T @ tmp10) @ WT2.T)
        tmp13 = torch.einsum('QAL, QAL->AL', tmp3, tmp7)
        dD = dD - tmp13 @ WT2.T
        tmp14 = torch.einsum('Qkc, Lk->QLc', Bov, xo)
        tmp15 = torch.einsum('QLc, Kc->QKL', tmp14, yv)
        tmp16 = torch.zeros((Bov.shape[0], n_amp), dtype = tmp15.dtype, device = tmp15.device)
        for K0 in range(0, n_amp, n_amp_block):
            K1 = min(K0 + n_amp_block, n_amp)
            HT1_blk = C_KL[:, K0:K1, None] * D_KL[:, None, :] * T_KL[None, K0:K1, :]
            tmp16 += torch.einsum('BKL, QKL->QB', HT1_blk, tmp15[:, K0:K1])
        dD = dD - tmp1.T @ tmp16
        return dF, dA, dB, dC, dD

    def accumulate_a6(target, occupied, virtual, eri):
        # Fuse the I reduction with the symmetrized products.
        product = occupied[:, :, :, None] * virtual[:, :, None, :]
        return target + torch.sum((product + product.transpose(-1, -2)) * eri[:, None, :, :], dim = 0)

    compiled_a6 = None

    def update_t2(T_KL, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, Foo_hat, Fvv_hat,
                  po, hv, M_KL, B_l_Q_ov, device, dtype2):

        nonlocal compiled_qchunk, compiled_a6

        Foo_hat_add, Fvv_hat_add = compute_F_add(T_KL)

        WT2 = WW_amp @ T_KL
        Tt_KL_F = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        Tt_KL_A = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        Tt_KL_B = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        Tt_KL_C = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        Tt_KL_D = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        Tt_KL_E = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)

        # linear terms via RI (Omega F / A / B / C ladder, Omega D ring, Omega C-linear)
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = [q.to(dtype2) for q in (Boo, Bov, Bvo, Bvv)]
            try:
                dF, dA, dB, dC, dD = compiled_qchunk(Boo, Bov, Bvo, Bvv, xo, yv,
                                                     C_KL, D_KL, T_KL, phi_amp, WT2, n_amp, ninterp_block)
            except Exception as e:
                print(" torch.compile failed (%s); switching qchunk to eager" % type(e).__name__, flush = True)
                compiled_qchunk = qchunk_body
                dF, dA, dB, dC, dD = compiled_qchunk(Boo, Bov, Bvo, Bvv, xo, yv,
                                                     C_KL, D_KL, T_KL, phi_amp, WT2, n_amp, ninterp_block)
            Tt_KL_F += dF
            Tt_KL_A += dA
            Tt_KL_B += dB
            Tt_KL_C += dC
            Tt_KL_D += dD
            del dF, dA, dB, dC, dD, Boo, Bov, Bvo, Bvv

        # E term (Fock)
        tmp7 = yv @ (Fvv_hat.to(dtype2) + Fvv_hat_add) @ yv.T
        tmp8 = C_KL * tmp7
        Tt_KL_E += WT2 @ tmp8.T
        del tmp7, tmp8
        tmp9 = xo @ (Foo_hat.to(dtype2) + Foo_hat_add).T @ xo.T
        tmp10 = D_KL * tmp9
        Tt_KL_E -= WT2 @ tmp10.T
        del tmp9, tmp10

        # quartic: paper Algorithm 6 (Eq 35), blocked over the projector X
        tmp11 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            tmp11[X0:X1] = torch.einsum('Yi, Ya, XY->Xia', xo, yv, T_KL[X0:X1])
        if eri_amp_offload:
            tmp30 = project_offloaded_eri(eri_amp, xo, yv, po, hv, ((tmp11, tmp11),), n_amp, ninterp, nocc, nvir, ninterp_block, dtype2, device)
            Tt_KL_D += 0.5 * torch.einsum('Xia, Zi, Za->XZ', tmp30, xo, yv)
            del tmp30
        else:
            for X0 in range(0, n_amp, ninterp_block):
                X1 = min(X0 + ninterp_block, n_amp)
                tmp22 = torch.einsum('Xa, Yia->XYi', yv[X0:X1], tmp11)
                tmp23 = torch.einsum('Xi, Yia->XYa', xo[X0:X1], tmp11)
                tmp24 = torch.zeros((X1 - X0, n_amp, n_amp), dtype = dtype2, device = device)
                for I0, I1, tmp27 in Prefetch((eri_amp,), ninterp, ninterp_block_x):
                    tmp25 = torch.einsum('XYi, Ii->IXY', tmp22, po[I0:I1])
                    tmp26 = torch.einsum('XZa, Ia->IXZ', tmp23, hv[I0:I1])
                    if compiled_a6 is not None:
                        try:
                            tmp24 = compiled_a6(tmp24, tmp25, tmp26, tmp27)
                        except Exception as e:
                            print(" torch.compile failed (%s); switching Algorithm 6 to eager" % type(e).__name__, flush = True)
                            compiled_a6 = None
                        else:
                            del tmp25, tmp26, tmp27
                            continue
                    tmp28 = torch.einsum('IXY, IXZ->IXYZ', tmp25, tmp26)
                    tmp28 = tmp28 + tmp28.permute(0, 1, 3, 2)
                    tmp24 += torch.einsum('IXYZ, IYZ->XYZ', tmp28, tmp27)
                    del tmp25, tmp26, tmp27, tmp28
                del tmp22, tmp23
                tmp29 = torch.einsum('Zi, XYZ->XYi', xo, tmp24)
                tmp30 = torch.einsum('Ya, XYi->Xia', yv, tmp29)
                del tmp29
                Tt_KL_D[X0:X1, :] += 0.5 * torch.einsum('Xia, Zi, Za->XZ', tmp30, xo, yv)
                del tmp30, tmp24
        del tmp11

        # quartic: paper Algorithm 7 (Eq 36), blocked over X (tmp13/tmp14 kept full)
        tmp17 = C_KL * D_KL
        tmp12 = tmp17 @ T_KL.T
        tmp13 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        tmp14 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            tmp19 = 2.0 * torch.einsum('Yi, Ya, XY->Xia', xo, yv, tmp12[X0:X1])
            tmp18 = D_KL[X0:X1, :, None] * C_KL[X0:X1, None, :] * T_KL[None, :, :]
            tmp20 = torch.einsum('Za, XYZ->XYa', yv, tmp18)
            tmp21 = - torch.einsum('Yi, XYa->Xia', xo, tmp20)
            del tmp18, tmp20
            tmp13[X0:X1] = tmp19 + tmp21
            tmp14[X0:X1] = tmp21
            del tmp19, tmp21
        tmp15 = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            tmp15[X0:X1] = torch.einsum('Ii, Ia, Xia->XI', po, hv, tmp13[X0:X1])
        tmp16 = tmp15 @ M_KL
        Tt_KL_D += 0.5 * (tmp15 @ tmp16.T)
        for X0 in range(0, n_amp, ninterp_block_x):
            X1 = min(X0 + ninterp_block_x, n_amp)
            tmp31 = torch.einsum('Ja, Xia->XJi', hv, tmp13[X0:X1])
            tmp32 = torch.einsum('Ii, XJi->XIJ', po, tmp31)
            del tmp31
            tmp33 = torch.einsum('Ia, XIJ->XaJ', hv, tmp32 * M_KL[None, :, :])
            tmp34 = torch.einsum('Ji, XaJ->Xia', po, tmp33)
            del tmp32, tmp33
            tmp35 = torch.einsum('Ja, Xia->XJi', hv, tmp14[X0:X1])
            tmp36 = torch.einsum('Ii, XJi->XIJ', po, tmp35)
            del tmp35
            tmp37 = torch.einsum('Ia, XIJ->XaJ', hv, tmp36 * M_KL[None, :, :])
            tmp38 = torch.einsum('Ji, XaJ->Xia', po, tmp37)
            del tmp36, tmp37
            Tt_KL_D[X0:X1, :] += 0.25 * (- torch.einsum('Xia, Yia->XY', tmp34, tmp13) + torch.einsum('Xia, Yia->XY', tmp38, tmp14))
            del tmp34, tmp38
        del tmp17, tmp12, tmp13, tmp14, tmp15, tmp16

        Tt_KL_CDE = Tt_KL_C + Tt_KL_D + Tt_KL_E
        residual = Tt_KL_A + Tt_KL_B + Tt_KL_F + Tt_KL_CDE + Tt_KL_CDE.T
        del Tt_KL_A, Tt_KL_B, Tt_KL_C, Tt_KL_D, Tt_KL_E, Tt_KL_F, Tt_KL_CDE, WT2
        rhs = sylvester_vectors.T @ (0.5 * (residual + residual.T)) @ sylvester_vectors
        dT_KL = sylvester_vectors @ solve_sylvester(rhs, sylvester_gaps) @ sylvester_vectors.T
        del rhs, residual

        dt2_sq = torch.sum(dT_KL * (WW_amp @ dT_KL @ WW_amp.T)) / (nocc * nvir) ** 2
        dt2 = torch.sqrt(torch.clamp(dt2_sq, min = 0.0))
        T_KL = T_KL + dT_KL
        del dT_KL
        return T_KL, dt2

    def compute_F_add(T_KL):
        Foo_add = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        Fvv_add = torch.zeros((nvir, nvir), dtype = dtype2, device = device)

        tmp_A = hv @ yv.T
        tmp_C = po @ xo.T
        tmp_E = tmp_A * tmp_C
        tmp0 = (M_KL @ tmp_E) @ T_KL
        Foo_add += 2.0 * po.T @ ((tmp_A * tmp0) @ xo)
        tmp1 = (M_KL @ (tmp_E @ T_KL)) * tmp_C
        Fvv_add -= 2.0 * yv.T @ tmp1.T @ hv
        del tmp_A, tmp_C, tmp_E, tmp0, tmp1

        tmp2 = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        tmp3 = torch.zeros((n_amp, ninterp), dtype = dtype2, device = device)
        for P0, P1, A1_blk in Prefetch((A1,), n_amp, ninterp_block):
            tmp2[P0:P1] = torch.einsum('PQ, PRQ, QR->PR', T_KL[P0:P1], A1_blk, Y)
            tmp3 += torch.einsum('PQ, PQS, PS->QS', T_KL[P0:P1], A1_blk.transpose(1, 2), X[P0:P1])
            del A1_blk
        Foo_add -= (tmp2 @ po).T @ xo
        Fvv_add += yv.T @ (tmp3 @ hv)
        del tmp2, tmp3
        return Foo_add, Fvv_add

    compiled_qchunk = qchunk_body
    if inp.use_compile and compile_enabled and n_amp >= inp.compile_min_ninterp:
        try:
            compiled_a6 = torch.compile(accumulate_a6, fullgraph = True)
            compiled_qchunk = torch.compile(qchunk_body)
        except Exception as e:
            print(" torch.compile unavailable (%s); using eager kernels" % type(e).__name__, flush = True)
            compiled_a6 = None

    # ---- MP2 ----
    t_ = time.time()
    ec = compute_correlation_energy(t1, T_KL)
    ec_ccsd = ec
    print(" ec: %.6f a.u." % ec.item(), flush = True)
    print(" MP2 time:  %.6f s" % (time.time() - t_), flush = True)

    # ---- THC-CCSD iterations ----
    t_ = time.time()

    t_all = torch.empty((0, nvir * nocc + n_amp * n_amp), dtype = dtype2, device = device)
    e_all = torch.empty((0, nvir * nocc + n_amp * n_amp), dtype = dtype2, device = device)

    converged = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    e_convergence = inp.e_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting THC-CCSD iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    print(f" ninterp: {ninterp:4d}  ", f"naux: {naux:9d}", flush = True)
    title = "  iter       E           dE          dt1           dt2  "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    # optional short profiler window for locating expensive CUDA operators
    # keep it off for normal runs because profiler overhead is substantial
    profile_enabled = os.environ.get("THC_PROFILE", "0") == "1"
    profile_start = int(os.environ.get("THC_PROFILE_START", "2"))
    profile_steps = int(os.environ.get("THC_PROFILE_STEPS", "2"))
    profile_ctx = None
    profile = None
    if profile_enabled and device.type == "cuda":
        try:
            profile_ctx = torch.profiler.profile(
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes = True,
                with_stack = True,
                profile_memory = False,
            )
        except Exception as e:
            print(" [profiler unavailable: %s]" % e, flush = True)

    for i in range(1, maxiter + 1):
        if profile_ctx is not None and i == profile_start:
            profile = profile_ctx.__enter__()
        diis_active = flag_diis and i >= 4
        ec_old = ec
        t1_old = t1.clone()
        T_KL_old = T_KL.clone()

        # integral transform
        Lam_p = Cvir - Cocc @ t1.T
        Lam_h = Cocc + Cvir @ t1

        # refresh B_l_Q_oo/B_l_Q_vv/B_l_Q_vo
        for s, e, BC_o, BC_v in Prefetch((BC_o_a, BC_v_a), naux, xchunk):
            B_l_Q_oo[s:e] = BC_o @ Lam_h
            B_l_Q_vv[s:e] = Lam_p.T @ BC_v
            B_l_Q_vo[s:e] = Lam_p.T @ (BC_o.transpose(1, 2) + BC_v @ t1)

        # Fock
        Foo_hat, Fov_hat, Fvo_hat, Fvv_hat = compute_F(t1, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, dtype, device)

        # update singles amplitudes
        t1, dt1 = update_t1(t1, T_KL, B_l_Q_oo, B_l_Q_vv, Fov_hat, Fvo_hat, dtype, device)
        dt1 = torch.sqrt(torch.mean(((t1 - t1_old).to(dtype2)) ** 2))

        # update doubles amplitudes
        T_KL, dt2 = update_t2(T_KL, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, Foo_hat, Fvv_hat,
                               po, hv, M_KL, B_l_Q_ov, device, dtype2)

        if not torch.isfinite(t1).all() or not torch.isfinite(T_KL).all() or not torch.isfinite(dt2):
            raise FloatingPointError("Non-finite amplitudes at CCSD iteration %d" % i)
        if diis_active:
            if i == 4:
                print("  start joint t1/T_KL DIIS", flush = True)
            t_add = torch.cat((t1.reshape(-1).to(dtype2), T_KL.reshape(-1)))
            e_add = torch.cat(((t1 - t1_old).reshape(-1).to(dtype2), (T_KL - T_KL_old).reshape(-1)))
            t_all = torch.cat((t_all, t_add[None]), dim = 0)
            e_all = torch.cat((e_all, e_add[None]), dim = 0)
            t_all, e_all, t_new = diis_cal(t_all, e_all, diis_max_count, dtype2, device, dtype2)
            t1 = (diis_factor * t1 + (1.0 - diis_factor) * t_new[:nvir * nocc].reshape(nvir, nocc)).to(dtype)
            T_KL = diis_factor * T_KL + (1.0 - diis_factor) * t_new[nvir * nocc:].reshape(n_amp, n_amp)
            del t_add, e_add, t_new
        del t1_old, T_KL_old

        ec_ccsd = compute_correlation_energy(t1, T_KL)
        if not torch.isfinite(ec_ccsd):
            raise FloatingPointError("Non-finite energy at CCSD iteration %d" % i)
        dE = ec_ccsd - ec_old
        ec = ec_ccsd
        print("%4d  %11.6f %13.4e %12.4e %12.4e" % (i, ec.item(), dE.item(), dt1.item(), dt2.item()), flush = True)
        if abs(dE) < e_convergence and dt1 < r_convergence and dt2 < r_convergence:
            converged = True
            break

        if profile is not None and i >= profile_start + profile_steps - 1:
            profile.step()
            profile_ctx.__exit__(None, None, None)
            profile = None
            print("\n [profiler] CUDA operations for iterations %d-%d:" %
                  (profile_start, i), flush = True)
            events = profile_ctx  # retained only to keep the profiler result alive
            try:
                print(events.key_averages(group_by_stack_n = 5).table(
                    sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
            except Exception as e:
                print(" [profiler report unavailable: %s]" % e, flush = True)

    if profile is not None:
        profile_ctx.__exit__(None, None, None)
        print("\n [profiler] CUDA operations:" , flush = True)
        try:
            print(profile_ctx.key_averages(group_by_stack_n = 5).table(
                sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
        except Exception as e:
            print(" [profiler report unavailable: %s]" % e, flush = True)

    print(separator, flush = True)
    del t_all, e_all, eri_amp

    if converged:
        print(" THC-CCSD equations converged in", i, "iterations!", flush = True)
    else:
        print(" THC-CCSD equations failed to converge within", maxiter, "iterations!", flush = True)

    e_ccsd = ec_ccsd + e_scf
    print("\n THC-CCSD correlation energy: %.6f a.u." % ec_ccsd.item(), flush = True)
    print(" total THC-CCSD energy:       %.6f a.u." % e_ccsd.item(), flush = True)
    print(" THC-CCSD equation time:      %.6f s" % (time.time() - t_), flush = True)

    print("", flush = True)
    print_amplitudes_t1(t1, name = "T")
    if m_print:
        print("\n t1:\n", t1.cpu().numpy(), flush = True)

    # CCSD(T) test
    ec_ccsd_t = None
    if inp.flag_ccsd_t:
        raise NotImplementedError("THC-CCSD does not yet implement CCSD(T); the perturbative triples correction cannot be calculated")

    # Refresh transformed integrals for the converged amplitudes. The final
    # update otherwise leaves the Lambda solver with integrals from old t1.
    Lam_p = Cvir - Cocc @ t1.T
    Lam_h = Cocc + Cvir @ t1
    for s, e, BC_o, BC_v in Prefetch((BC_o_a, BC_v_a), naux, xchunk):
        B_l_Q_oo[s:e] = BC_o @ Lam_h
        B_l_Q_vv[s:e] = Lam_p.T @ BC_v
        B_l_Q_vo[s:e] = Lam_p.T @ (BC_o.transpose(1, 2) + BC_v @ t1)
    Foo_hat, Fov_hat, Fvo_hat, Fvv_hat = compute_F(t1, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, dtype, device)
    Foo_hat_add, Fvv_hat_add = compute_F_add(T_KL)
    del Lam_p, Lam_h
    keep_exchange = (inp.nroot or 0) > 0 and inp.singlet and n_amp == nov

    # ---- outputs (dataclass) ----
    out = CCSDOutput(
        e_scf = e_scf,
        t1 = t1,
        T_KL = T_KL,
        e_ccsd = e_ccsd.item(),
        ec_ccsd_t = ec_ccsd_t,
        e_ccsd_t = None if ec_ccsd_t is None else e_ccsd.item() + ec_ccsd_t,
    )

    # ---- workspace for the multiplier/gradient ----
    state = dict(
        mol = mol, mf = mf, norb = norb, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore, naux = naux,
        n_amp = n_amp, ninterp = ninterp, ninterp_block = ninterp_block, ninterp_block_x = ninterp_block_x,
        C = C, Cocc = Cocc, Cvir = Cvir, Dai = Dai, eo = eo, ev = ev, epsilon = epsilon,
        sylvester_vectors = sylvester_vectors, sylvester_gaps = sylvester_gaps,
        t1 = t1, T_KL = T_KL, po = po, hv = hv, M_KL = M_KL, xo = xo, yv = yv, 
        A1 = A1 if keep_exchange else None, A1v = A1v if keep_exchange else None, X = X, Y = Y, WW_amp = WW_amp,
        M_amp = M_amp, D_amp = D_amp,
        B_l_Q_oo = B_l_Q_oo, B_l_Q_ov = B_l_Q_ov, B_l_Q_vo = B_l_Q_vo, B_l_Q_vv = B_l_Q_vv,
        BC_o_a = BC_o_a, BC_v_a = BC_v_a,
        Foo_hat = Foo_hat, Fov_hat = Fov_hat, Fvo_hat = Fvo_hat, Fvv_hat = Fvv_hat,
        Foo_hat_add = Foo_hat_add, Fvv_hat_add = Fvv_hat_add,
        aux_block = aux_block, xchunk = xchunk,
    )

    return out, state


# ==============================================================================
# Singlet excited-state solver: CCSDInput->(partial CCSDOutput, internal state).
# ==============================================================================

def mix_cis_guesses(guesses, nroot):
    if len(guesses) <= nroot:
        return guesses
    # Reproducible mixing gives each trial overlap with multiple CIS sectors.
    coefficients, _ = np.linalg.qr(np.random.default_rng(0).normal(size = (len(guesses), nroot)))
    mixed = []
    for root in range(nroot):
        vector = coefficients[0, root] * guesses[0]
        for index in range(1, len(guesses)):
            vector += coefficients[index, root] * guesses[index]
        mixed.append(vector)
    return mixed

def eom_cis_guesses(inp, state, singlet):
    target = state.get('singlet_target' if singlet else 'triplet_target')
    mf = state['mf']
    dtype = inp.dtype2
    device = inp.device
    nocc, nvir = state['nocc'], state['nvir']
    ncore = state['ncore']
    nov = nocc * nvir
    nguess = min(inp.nroot + (3 if inp.flag_davidson else 0), nov)
    if inp.flag_cis not in ('pyscf', 'self'):
        raise ValueError("flag_cis must be 'pyscf' or 'self'")
    use_tda = inp.flag_cis == 'pyscf' and state['nmo'] <= inp.cis_self_nmo
    use_pair_guesses = not use_tda and inp.flag_davidson and nguess == nov
    energies = np.empty(0)
    if use_tda:
        cis = tdscf.TDA(mf)
        cis.singlet = singlet
        cis.frozen = ncore
        cis.nstates = nguess
        energies, _ = cis.kernel()
        guesses = [x.T.reshape(-1).copy() for x, _ in cis.xy]
        del cis
    elif use_pair_guesses:
        gaps = (-state['Dai']).cpu().numpy().reshape(-1)
        order = np.argsort(gaps)
        energies = gaps[order]
        guesses = list(np.eye(nov, dtype = torch.empty((), dtype = dtype).numpy().dtype)[order])
    else:
        guesses = []

    use_internal_cis = not use_tda and not use_pair_guesses and nov > 1
    if use_internal_cis:
        # Store RI blocks for the matrix-free CIS solve.
        naux = mf.with_df.get_naoaux()
        B_oo = aux_empty((naux, nocc, nocc), dtype, device, inp.cpu_offload)
        B_vv = aux_empty((naux, nvir, nvir), dtype, device, inp.cpu_offload)
        B_ov = aux_empty((naux, nocc, nvir), dtype, device, inp.cpu_offload) if singlet else None
        C = torch.as_tensor(mf.mo_coeff, dtype = dtype, device = device)
        Cocc, Cvir = C[:, ncore:ncore + nocc], C[:, ncore + nocc:]
        norb = Cocc.size(0)
        block = max(1, min(inp.aux_block or 16, (128 << 20) // (8 * norb ** 2)))
        Q0 = 0
        for packed in mf.with_df.loop(blksize = block):
            B = torch.as_tensor(lib.unpack_tril(packed), dtype = dtype, device = device)
            Q1 = Q0 + len(packed)
            BCvir = B @ Cvir
            Cocc_B = Cocc.T @ B
            B_oo[Q0:Q1] = Cocc_B @ Cocc
            B_vv[Q0:Q1] = Cvir.T @ BCvir
            if B_ov is not None:
                B_ov[Q0:Q1] = Cocc_B @ Cvir
            Q0 = Q1
            del B, BCvir, Cocc_B
        if Q0 != naux:
            raise RuntimeError("Incomplete CIS RI auxiliary factors")
        del C, Cocc, Cvir

        def cis_matvec(vector):
            r1 = torch.as_tensor(vector.copy(), dtype = dtype, device = device).reshape(nvir, nocc)
            result = -state['Dai'] * r1
            buffers = (B_oo, B_vv, B_ov) if singlet else (B_oo, B_vv)
            for _, _, *factors in Prefetch(buffers, naux, block):
                Boo, Bvv = factors[:2]
                if singlet:
                    Bov = factors[2]
                    q = torch.einsum('Qia, ai->Q', Bov, r1)
                    result += 2.0 * torch.einsum('Q, Qia->ai', q, Bov)
                    result -= (Bvv @ r1 @ Boo.transpose(1, 2)).sum(0)
                else:
                    result -= 0.5 * (Bvv @ r1 @ Boo.transpose(1, 2) + Bvv.transpose(1, 2) @ r1 @ Boo).sum(0)
            return result.cpu().numpy().reshape(-1)

        np_dtype = torch.empty((), dtype = dtype).numpy().dtype
        operator = LinearOperator((nov, nov), matvec = cis_matvec, dtype = np_dtype)
        start = np.random.default_rng(0).normal(size = nov).astype(np_dtype) if inp.flag_davidson else np.ones(nov, dtype = np_dtype)
        energies, vectors = eigsh(operator, k = min(nguess, nov - 1), which = 'SA', v0 = start,
                           tol = inp.r_convergence, maxiter = 200)
        guesses = [column.copy() for column in vectors.T]
        del operator, vectors
        del B_oo, B_vv, B_ov

    if target is None:
        return guesses, energies, None, None
    if not inp.flag_davidson:
        raise ValueError("CIS targets require flag_davidson=True")
    requests = (target,) * inp.nroot if isinstance(target, str) else target
    if not isinstance(requests, (list, tuple)):
        requests = (requests,)
    if len(requests) != inp.nroot or not guesses:
        raise ValueError("Provide one target per requested root in the available CIS guesses")
    pool = np.asarray(guesses)
    power = np.abs(pool) ** 2
    norms = power.sum(axis = 1)
    excluded = {index - 1 for index in requests if isinstance(index, (int, np.integer))}
    if any(isinstance(request, str) for request in requests):
        mol = mf.mol
        if not mol.symmetry:
            raise ValueError("CIS irrep targets require molecular symmetry")
        irreps = {name.casefold(): (name, code) for name, code in zip(mol.irrep_name, mol.irrep_id)}
        mo_labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
        occupied = ncore + nocc
        pairs = symm.direct_prod(mo_labels[occupied:], mo_labels[ncore:occupied], groupname = mol.groupname).reshape(nov)
    references, masks, labels, selected = [], [], [], []
    for request in requests:
        if isinstance(request, str):
            name, code = irreps.get(request.strip().casefold(), (None, None))
            if name is None:
                raise ValueError(f"Unknown CIS target irrep {request!r}")
            mask = pairs == code
            eligible = np.flatnonzero((norms > 0.0) & (power[:, mask].sum(axis = 1) >= 0.5 * norms))
            index = next((i for i in eligible if i not in excluded and i not in selected), -1)
        elif isinstance(request, (int, np.integer)) and not isinstance(request, bool):
            index = request - 1
            mask, name = np.ones(nov, dtype = bool), None
        else:
            raise ValueError("CIS targets must be one-based root indices or irrep names")
        if not 0 <= index < len(pool) or index in selected or not np.isfinite(norms[index]) or norms[index] <= 0.0:
            raise ValueError(f"No distinct CIS target {request!r} among the {len(pool)} available guesses")
        selected.append(index)
        references.append(pool[index] / norms[index] ** 0.5)
        masks.append(mask)
        labels.append(f"CIS {index + 1} ({name})" if name else f"CIS {index + 1}")
    return guesses, energies, (np.stack(references), np.stack(masks), labels), selected

def davidson_root_selection(energies, coefficients, nroot, previous_energies, cross, *, debug, label, iteration,
                            target = None, singles_basis = None):
    # Coefficients and cross are in the orthonormalized Davidson space.
    normalized = coefficients.copy()
    norms = np.linalg.norm(normalized, axis = 0)
    finite = np.isfinite(energies) & np.isfinite(norms) & (norms > 0)
    normalized[:, finite] /= norms[finite]
    real = finite & (np.abs(energies.imag) < 1.0e-7 + 1.0e-5 * np.abs(energies.real))
    real_indices = np.flatnonzero(real)
    real_indices = real_indices[np.argsort(energies.real[real_indices])]
    matched = np.ones(nroot, dtype = bool)
    recovery = []

    if previous_energies is None and target is None:
        if len(real_indices) < nroot:
            raise RuntimeError(f"{label} Davidson subspace has too few real roots")
        selected = real_indices[:nroot]
        root_energies = energies.real[selected].copy()
    else:
        candidates = np.flatnonzero(finite)
        candidate_vectors = normalized[:, candidates]
        if target is None:
            overlap = cross @ candidate_vectors
            scores = np.abs(overlap)
            min_overlap = 0.5
            root_energies = previous_energies.copy()
        else:
            if not len(candidates):
                raise RuntimeError(f"{label} Davidson subspace has no finite Ritz candidates")
            singles = singles_basis @ candidate_vectors
            anchors = target[0] @ singles
            power = np.abs(singles) ** 2
            norm_sq = power.sum(axis = 0).clip(min = np.finfo(power.dtype).tiny)
            character = np.abs(anchors) / np.sqrt(norm_sq)
            irrep_weights = (target[1] @ power) / norm_sq
            strengths = np.abs(anchors)
            if cross is None:
                cross = target[0] @ singles_basis
                root_energies = energies.real[candidates[strengths.argmax(axis = 1)]].copy()
            else:
                root_energies = previous_energies.copy()
            overlap = cross @ candidate_vectors
            min_overlap = 10.0 * np.finfo(energies.real.dtype).eps
            overlap = np.where(np.abs(overlap) > min_overlap, overlap, anchors)
            eligible = (character >= 0.5) & (irrep_weights >= 0.5)
            continuity = np.abs(overlap)
            ranking = strengths
            if previous_energies is not None:
                # Continue a matched state, or reacquire it from the fixed CIS reference.
                continuing = continuity > 0.5
                previous_strength = np.abs(np.einsum('ij, ij->i', target[0] @ singles_basis, cross))
                eligible &= continuing | (strengths >= 0.5 * previous_strength[:, None])
                ranking = np.where(continuing, 1.0 + continuity, strengths)
            scores = np.where(eligible & real[candidates], ranking, -1.0)
            complex_scores = np.where(eligible & ~real[candidates], strengths, -1.0)
        # Unmatched slots let weak candidates lose to retaining the previous root.
        unmatched = np.full((nroot, nroot), min_overlap, dtype = scores.dtype)
        rows, columns = linear_sum_assignment(-np.concatenate((scores, unmatched), axis = 1))
        selected = np.full(nroot, -1, dtype = int)
        matched.fill(False)
        for root, column in zip(rows, columns):
            if column < len(candidates):
                index = candidates[column]
                if scores[root, column] > min_overlap:
                    phase = overlap[root, column]
                    length = scores[root, column] if target is None else np.abs(phase)
                    normalized[:, index] *= phase.conjugate() / length
                    if real[index]:
                        selected[root] = index
                        root_energies[root] = energies[index].real
                        matched[root] = True
                    else:
                        recovery.append((normalized[:, index].copy(), energies[index]))

            if target is not None:
                complex_column = int(np.argmax(complex_scores[root]))
                real_score = strengths[root, column] if matched[root] else min_overlap
                if complex_scores[root, complex_column] > real_score:
                    index = candidates[complex_column]
                    recovery.append((normalized[:, index].copy(), energies[index]))

            if debug and len(candidates):
                diagnostic = column if column < len(candidates) else int(np.argmax(scores[root]))
                value = energies[candidates[diagnostic]]
                target_note = ''
                if target is not None:
                    target_note = f" CIS overlap = {strengths[root, diagnostic]:.4f}  singles character = {character[root, diagnostic]:.4f}"
                    target_note += f"  {target[2][root]} singles weight = {irrep_weights[root, diagnostic]:.4f}"
                print(f" {label} Davidson tracking {iteration} root {root + 1}: "
                      f"overlap = {abs(overlap[root, diagnostic]):.4f}  E = {value.real:.8f}  Im = {value.imag:.3e}  "
                      f"{'matched' if matched[root] else 'held'}{target_note}", flush = True)

    # Hold unresolved roots by projecting the previous vector into the current basis.
    targets = np.empty((coefficients.shape[0], nroot), dtype = coefficients.real.dtype)
    for root, index in enumerate(selected):
        targets[:, root] = normalized[:, index].real if matched[root] else cross[root]
    extras = np.setdiff1d(real_indices, selected, assume_unique = False)
    if target is None:
        extras = extras[np.argsort(energies.real[extras])][:nroot]
    else:
        anchor_strength = strengths.max(axis = 0)
        extras = extras[np.argsort(-anchor_strength[np.searchsorted(candidates, extras)], kind = 'stable')][:nroot]
    directions = np.concatenate((targets, normalized[:, extras].real), axis = 1)
    lengths = np.linalg.norm(directions, axis = 0)
    if np.any(lengths[:nroot] <= np.finfo(directions.dtype).eps):
        raise RuntimeError(f"{label} Davidson subspace lost a tracked physical direction")
    valid = lengths > np.finfo(directions.dtype).eps
    return root_energies, directions[:, valid] / lengths[valid], matched, recovery

def eom_response_pairs(inp, state, guesses, energies, *, singlet, fit_indices = None):
    dtype = inp.dtype2
    device = inp.device
    nocc, nvir = state['nocc'], state['nvir']
    nov = nocc * nvir
    gaps = state['Dai'].reshape(nov).to(dtype)
    Cocc, Cvir = state['Cocc'].to(dtype), state['Cvir'].to(dtype)
    norb = Cocc.size(0)
    ri = state['mf'].with_df
    ri_block = max(1, min(inp.aux_block or 16, (128 << 20) // (8 * norb ** 2)))
    modes_per_root = min(8, nov)
    width, max_shifts = min(32, nov), 16
    check_width = min(8, nov)
    nprobe = width + check_width
    channels = 1 if singlet else 2

    if not guesses:
        guess = np.zeros(nov)
        index = int(gaps.argmax())
        guess[index] = 1.0
        guesses, energies = [guess], [-gaps[index].item()]

    def bare_response(r1):
        response_ao = Cvir @ r1
        for packed in ri.loop(blksize = ri_block):
            size = len(packed)
            # Apply r1 before forming the virtual RI leg.
            block = torch.as_tensor(lib.unpack_tril(packed), dtype = dtype, device = device).reshape(-1, norb)
            virtual = block @ response_ao
            occupied = block @ Cocc
            del block
            virtual = virtual.reshape(size, norb, nocc).transpose(1, 2).reshape(-1, norb) @ Cvir
            occupied = occupied.reshape(size, norb, nocc).transpose(1, 2).reshape(-1, norb)
            bare = (occupied @ Cvir).reshape(size, nocc, nvir).transpose(1, 2).reshape(size, nov)
            occupied = occupied @ Cocc
            occupied = occupied.reshape(size, nocc, nocc).transpose(1, 2).reshape(-1, nocc) @ r1.T
            virtual -= occupied
            del occupied
            bar = virtual.reshape(size, nocc, nvir).transpose(1, 2).reshape(size, nov)
            del virtual
            yield bare, bar
            del bare, bar

    def damped_columns(r1, omega):
        # Retain the damped column fit when the denominator approaches a pole.
        norms = torch.zeros((2, nov), dtype = dtype, device = device)
        for bare, bar in bare_response(r1):
            norms[0] += bare.square().sum(0)
            norms[1] += bar.square().sum(0)
            del bare, bar
        norms /= norms.amax(dim = 1, keepdim = True).clamp_min(torch.finfo(dtype).tiny)
        anchors = r1.reshape(nov).square()
        anchors /= anchors.max().clamp_min(torch.finfo(dtype).tiny)
        score = norms.sum(0) + anchors
        pivots = torch.argsort(score, descending = True, stable = True)[:modes_per_root]
        del norms, anchors, score

        rows = torch.zeros((modes_per_root, nov), dtype = dtype, device = device)
        split = modes_per_root - modes_per_root // 2
        nminus = modes_per_root - split if not singlet else 0
        if nminus:
            minus = torch.zeros((nminus, nov), dtype = dtype, device = device)
        for bare, bar in bare_response(r1):
            rows.addmm_(bar[:, pivots].T, bare)
            rows.addmm_(bare[:, pivots].T, bar)
            if nminus:
                minus.addmm_(bare[:, pivots[:nminus]].T, bar)
                minus.addmm_(bar[:, pivots[:nminus]].T, bare, alpha = -1.0)
            del bare, bar
        if nminus:
            rows[split:] = minus
            pivots[split:] = pivots[:nminus]
            del minus
        denominator = gaps[pivots, None] + gaps[None, :] + omega
        floor = torch.finfo(dtype).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        rows /= denominator
        return rows

    def generator_action(r1, factors, vectors):
        result = torch.zeros((channels, nov, nprobe), dtype = dtype, device = device)
        tile = max(1, min(4, (32 << 20) // (nov * nprobe * vectors.element_size())))
        for bare, bar in bare_response(r1):
            for step in range(0, max_shifts, tile):
                weights = factors[step:step + tile].T.contiguous()
                weighted = (weights[:, :, None] * vectors[:, None, :]).reshape(nov, -1)
                direct = (bare.T @ (bar @ weighted)).reshape(nov, -1, nprobe)
                direct = torch.einsum('Ps, PsK->PK', weights, direct)
                reverse = (bar.T @ (bare @ weighted)).reshape(nov, -1, nprobe)
                reverse = torch.einsum('Ps, PsK->PK', weights, reverse)
                # The positive channel is antisymmetrized in the triplet solver.
                result[0] -= direct + reverse
                if not singlet:
                    result[1] -= direct - reverse
                del weighted, weights, direct, reverse
            del bare, bar
        return result

    candidate_roots = len(guesses) if inp.flag_davidson else min(inp.nroot, len(guesses))
    if fit_indices is None:
        fit_indices = range(candidate_roots)
    fit_roots = len(fit_indices)
    xo_modes, yv_modes, snapshots = [], [], []
    label = 'Singlet' if singlet else 'Triplet'
    probe_rng = torch.Generator(device = device).manual_seed(0)
    check_rng = torch.Generator(device = device).manual_seed(1)
    pair_budget = modes_per_root * min(nocc, nvir)
    for index in fit_indices:
        r1 = torch.as_tensor(guesses[index], dtype = dtype, device = device).reshape(nvir, nocc)
        omega = float(energies[index])
        # Factor the gap denominator with a bounded Cauchy expansion.
        positive_gaps = -gaps.double() - 0.5 * omega
        tolerance = torch.finfo(dtype).eps ** 0.5
        if positive_gaps.amin() > tolerance * positive_gaps.amax().clamp_min(0.5):
            product = torch.ones(nov, dtype = torch.float64, device = device)
            factors = torch.empty((max_shifts, nov), dtype = dtype, device = device)
            for step in range(max_shifts):
                index = product.abs().argmax().reshape(1)
                shift = positive_gaps.index_select(0, index)
                denom = positive_gaps + shift
                factors[step] = (2.0 * shift).sqrt() * product / denom
                product *= (positive_gaps - shift) / denom
            # The omitted relative term is product_p * product_q.
            fits_gap = product.abs().amax().square() <= tolerance
            del product, denom, shift
            if fits_gap:
                trial = torch.randn((nov, width), dtype = dtype, device = device, generator = probe_rng)
                check = torch.randn((nov, check_width), dtype = dtype, device = device, generator = check_rng)
                trial = torch.cat((trial, check), dim = 1)
                del check
                actions = generator_action(r1, factors, trial).transpose(1, 2).double()
                del trial
                norm = torch.linalg.vector_norm(actions[:, :width], dim = (1, 2), keepdim = True)
                actions[:, :width] /= norm.clamp_min(torch.finfo(torch.float64).tiny)
                actions = actions.reshape(channels, nprobe, nvir, nocc)
                snapshots.append(actions.cpu() if inp.cpu_offload and device.type == 'cuda' else actions)
                del norm, actions, r1, factors, positive_gaps
                continue
            del factors
        del positive_gaps
        modes = damped_columns(r1, omega)
        del r1
        left, singular, right = torch.linalg.svd(modes.reshape(modes_per_root, nvir, nocc).double(), full_matrices = False)
        keep = singular > max(inp.rcond_g, 10.0 * torch.finfo(dtype).eps) * singular.amax()
        xo_modes.append(right[keep])
        yv_modes.append(left.transpose(1, 2)[keep])
        del modes, left, singular, right, keep

    fitted_roots = len(snapshots)
    if snapshots:
        # Fit occupied and virtual bases jointly to the sampled generator range.
        occupied_density = torch.zeros((nocc, nocc), dtype = torch.float64, device = device)
        virtual_density = torch.zeros((nvir, nvir), dtype = torch.float64, device = device)
        for action in snapshots:
            action = action[:, :width].to(device)
            flat = action.reshape(-1, nocc)
            occupied_density.addmm_(flat.T, flat)
            del flat
            flat = action.transpose(-1, -2).reshape(-1, nvir)
            virtual_density.addmm_(flat.T, flat)
            del flat, action
        _, occupied = torch.linalg.eigh(occupied_density)
        _, virtual = torch.linalg.eigh(virtual_density)
        del occupied_density, virtual_density
        scores = torch.zeros((nvir, nocc), dtype = torch.float64, device = device)
        check_scores = []
        for action in snapshots:
            action = action.to(device)
            projected = (action.transpose(-1, -2) @ virtual).transpose(-1, -2) @ occupied
            projected.square_()
            scores += projected[:, :width].sum(dim = (0, 1))
            check_scores.append(projected[:, width:].sum(dim = 1).flatten(1))
            del projected, action
        del snapshots
        baseline_rank = min(nov, fitted_roots * pair_budget)
        rank_cap = min(nov, 2 * candidate_roots * pair_budget - sum(len(modes) for modes in xo_modes))
        values, indices = scores.flatten().topk(rank_cap)
        indices = indices[values > torch.finfo(dtype).eps * values[0]]
        if len(indices):
            # Check every root and channel on probes excluded from the fit.
            holdout_tol = inp.holdout_tol
            check = torch.stack(check_scores)
            total = check.sum(dim = -1, keepdim = True)
            missing = (total - check[..., indices].cumsum(dim = -1)).clamp_min_(0)
            missing /= total.clamp_min(torch.finfo(torch.float64).tiny)
            worst = missing.amax(dim = 0)
            required = int((worst.amax(dim = 0) > holdout_tol ** 2).sum().item()) + 1
            rank = min(len(indices), max(baseline_rank, required))
            residuals = ", ".join(f"{value:.3f}" for value in worst[:, rank - 1].sqrt().tolist())
            print(f" {label} RI response rank: {rank}/{len(indices)}, held-out residual [{residuals}] (target {holdout_tol:.2f})", flush = True)
            indices = indices[:rank]
            del check, total, missing, worst
        xo_modes.append(occupied[:, indices % nocc].T)
        yv_modes.append(virtual[:, indices // nocc].T)
        del scores, check_scores, values, indices, occupied, virtual

    xo = torch.cat(xo_modes)
    yv = torch.cat(yv_modes)
    del xo_modes, yv_modes
    orthonormal = len(xo) and fitted_roots == fit_roots and inp.rcond_g <= 1.0
    if not len(xo):
        # A symmetry-forbidden singles-to-doubles coupling can give zero columns.
        singles = torch.stack([torch.as_tensor(guesses[index], dtype = torch.float64, device = device) for index in fit_indices])
        left, singular, right = torch.linalg.svd(singles.reshape(-1, nvir, nocc), full_matrices = False)
        keep = singular > max(inp.rcond_g, 10.0 * torch.finfo(dtype).eps) * singular.amax()
        xo, yv = right[keep], left.transpose(1, 2)[keep]
        del singles, left, singular, right, keep
        print(f" {label} CIS doubles response is zero; using separable CIS directions", flush = True)
    if orthonormal:
        # Distinct products of the same two orthonormal bases have unit overlap.
        gram = transform = torch.eye(len(xo), dtype = dtype, device = device)
    else:
        gram = (xo @ xo.T) * (yv @ yv.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (gram + gram.T))
        keep = eigenvalues >= inp.rcond_g
        if not torch.any(keep):
            raise RuntimeError("Singlet doubles response has no usable overlap modes")
        transform = eigenvectors[:, keep] * eigenvalues[keep].rsqrt()[None, :]
    print(f" {label} CIS doubles response (RI): roots {[index + 1 for index in fit_indices]} of {candidate_roots} CIS candidates, "
          f"{fitted_roots} matrix-free, {width} operator probes per root, "
          f"{len(xo)} product factors, pair rank {transform.shape[1]}", flush = True)
    return xo.to(dtype), yv.to(dtype), transform.to(dtype), gram.to(dtype)

def assemble_eom_pairs(state, xo_r, yv_r, response_to_amp):
    # Express independent ground and response cores on the deterministic kernel's pair list.
    xo, yv, T_KL = state['xo'], state['yv'], state['T_KL']
    n_amp_g = state['n_amp']
    nov = state['nocc'] * state['nvir']
    n_amp_r = len(xo_r)
    if n_amp_g == nov:
        # The ground-state list already contains the complete canonical pair basis.
        pairs = torch.einsum('Ki, Ka->iaK', xo_r, yv_r).reshape(nov, n_amp_r)
        core_to_amp = pairs @ response_to_amp
        n_amp = n_amp_g
        del pairs
    else:
        xo = torch.cat((xo, xo_r))
        yv = torch.cat((yv, yv_r))
        T_KL = torch.nn.functional.pad(T_KL, (0, n_amp_r, 0, n_amp_r))
        core_to_amp = torch.nn.functional.pad(response_to_amp, (0, 0, n_amp_g, 0))
        n_amp = n_amp_g + n_amp_r

    ratio = (n_amp_g / n_amp) ** 2
    elem2 = xo.element_size()
    ninterp = state['ninterp']
    amp_block = max(1, min(n_amp, int(state['ninterp_block'] * ratio)))
    interp_block = max(1, min(ninterp, amp_block, int(2.0e8 / (amp_block * n_amp * n_amp * elem2)), int(2.0e8 / (ninterp * ninterp * elem2))))
    xchunk = max(1, int(state['xchunk'] * ratio))
    return xo, yv, T_KL, core_to_amp, amp_block, interp_block, xchunk


def solve_eom_states(inp, out, state, *, singlet):
    label, spin = ('singlet', 's') if singlet else ('triplet', 't')
    solver = solve_singlet_excited_states if singlet else solve_triplet_excited_states
    guesses, energies, target, indices = eom_cis_guesses(inp, state, singlet)
    nroot = inp.nroot
    if not 1 <= nroot <= len(guesses):
        raise ValueError(f'{label.capitalize()} Davidson needs {nroot} CIS guesses; found {len(guesses)}')
    pool = np.asarray(guesses)
    power = np.abs(pool) ** 2
    norms = power.sum(axis = 1)
    if target is None:
        mf = state['mf']
        mol = mf.mol
        masks = np.ones((len(pool), pool.shape[1]), dtype = bool)
        labels = [f'CIS {i + 1}' for i in range(len(pool))]
        if mol.symmetry:
            orbitals = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff)
            start = state['ncore']
            stop = start + state['nocc']
            pairs = symm.direct_prod(orbitals[stop:], orbitals[start:stop], groupname = mol.groupname).reshape(-1)
            irreps = np.asarray(mol.irrep_id)[:, None] == pairs
            weights = power @ irreps.T
            for index, irrep in enumerate(weights.argmax(axis = 1)):
                if weights[index, irrep] >= 0.5 * norms[index]:
                    masks[index] = irreps[irrep]
                    labels[index] += f' ({mol.irrep_name[irrep]})'
        indices = range(nroot)
    else:
        references, masks, labels = target

    previous, results = [], []
    single_input = replace(inp, nroot = 1)
    for slot, index in enumerate(indices):
        mask = masks[index if target is None else slot]
        anchor = pool[index] / np.sqrt(norms[index]) if target is None else references[slot]
        name = labels[index if target is None else slot]
        starts = [guess for guess, norm, weight in zip(guesses, norms, power[:, mask].sum(axis = 1)) if weight >= 0.5 * norm]
        print(f'\n {label.capitalize()} state {slot + 1}: {name}', flush = True)
        root_state = state.copy()
        root_state['eom_root'] = (guesses, energies, (anchor[None, :], mask[None, :], [name]), [index], starts, previous)
        start_time = time.time()
        result = solver(single_input, out, root_state)
        energy, r1, core, xo, yv = (getattr(result, key + spin) for key in ('e_exc_', 'r1_', 'R_KL_', 'xo_', 'yv_'))
        converged = root_state.pop('eom_converged')
        if converged:
            previous.append((r1[0], core[0], xo, yv))
        results.append((energy, r1, core, xo, yv, converged))
        print(f'\n {label.capitalize()} state {slot + 1}: {energy[0].item():.8f} Eh, n_amp = {len(xo)}, time = {time.time() - start_time:.6f} s, converged = {converged}', flush = True)
        del root_state, result
    if target is None:
        results.sort(key = lambda item: (not item[-1], item[0].item()))
    if not all(item[-1] for item in results):
        warnings.warn(f'Some {label} candidates did not converge; the lowest roots are unverified.', RuntimeWarning)
    energies, r1, cores, xo, yv, converged = zip(*results)
    if nroot == 1:
        cores, xo, yv = cores[0], xo[0], yv[0]
    else:
        # Keep one pair basis per root, padded only in the returned tensors.
        rank = max(len(x) for x in xo)
        cores = torch.cat([torch.nn.functional.pad(c, (0, rank - c.size(-1), 0, rank - c.size(-1))) for c in cores])
        xo = torch.stack([torch.nn.functional.pad(x, (0, 0, 0, rank - len(x))) for x in xo])
        yv = torch.stack([torch.nn.functional.pad(y, (0, 0, 0, rank - len(y))) for y in yv])
    print()
    for root, (energy, status) in enumerate(zip(energies, converged), 1):
        print(f' {label.capitalize()} result {root}: {energy[0].item():.8f} Eh, converged = {status}', flush = True)
    state['eom_converged_' + spin] = all(converged)
    return replace(out, **{'e_exc_' + spin: torch.cat(energies), 'r1_' + spin: torch.cat(r1),
                           'R_KL_' + spin: cores, 'xo_' + spin: xo, 'yv_' + spin: yv})

def eom_deflation(previous, xo, yv, transform, inp, *, singlet):
    vectors = []
    rank = len(xo)
    for r1, core, old_xo, old_yv in previous:
        O, V = xo @ old_xo.to(xo).T, yv @ old_yv.to(yv).T
        S = O * V
        if singlet:
            overlap = transform.T @ S
            projected = (overlap @ core.to(xo) @ overlap.T).reshape(-1)
        else:
            rp, rm = core.to(xo)
            positive = S @ rp @ S.T
            block = max(1, min(rank, 100_000_000 // (len(old_xo) ** 2 * xo.element_size())))
            for K0 in range(0, rank, block):
                K1 = min(K0 + block, rank)
                tile = rp[None, :, :] * V[K0:K1, :, None] * O[K0:K1, None, :]
                positive[K0:K1] -= ((O @ tile) * V).sum(2)
                del tile
            negative = S @ rm @ S.T
            projected = torch.cat(((0.5 * (transform.T @ positive @ transform)).reshape(-1),
                                   (transform.T @ negative @ transform).reshape(-1)))
            del rp, rm, positive, negative
        vectors.append(torch.cat((r1.reshape(-1), projected.cpu())))
        del O, V, S, projected
    if not vectors:
        return None
    # These are covectors of the physical overlap in the new coordinates.
    cross = torch.stack(vectors)
    del vectors
    values, modes = torch.linalg.eigh((cross @ cross.T).double())
    keep = values > max(inp.rcond_g, 100.0 * torch.finfo(xo.dtype).eps) * values.max().clamp_min(1.0)
    if not torch.any(keep):
        return None
    excluded = (modes[:, keep] / values[keep].sqrt()).T.to(cross) @ cross
    print(f' Cross-basis deflation: {len(excluded)} of {len(previous)} previous states', flush = True)
    return excluded


def solve_singlet_excited_states(inp, out, state):
    root_data = state.pop('eom_root', None)
    if inp.flag_davidson and root_data is None:
        return solve_eom_states(inp, out, state, singlet = True)
    dtype = inp.dtype
    dtype2 = inp.dtype2
    np_dtype = torch.empty((), dtype = dtype2).numpy().dtype
    device = inp.device
    m_print = inp.m_print
    compile_enabled = device.type == "cuda"

    # Unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    naux = state['naux']
    ninterp = state['ninterp']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    po, hv, M_KL = state['po'], state['hv'], state['M_KL']
    if root_data is None:
        cis_guesses, cis_energies, target, fit_indices = eom_cis_guesses(inp, state, singlet = True)
        starts, previous = cis_guesses, ()
    else:
        cis_guesses, cis_energies, target, fit_indices, starts, previous = root_data
    xo_r, yv_r, response_to_amp, gram = eom_response_pairs(inp, state, cis_guesses, cis_energies, singlet = True, fit_indices = fit_indices)
    del gram, cis_energies
    sylvester_gaps, rotation = sylvester_spectrum(xo_r, yv_r, eo, ev, response_to_amp)
    response_to_amp = (response_to_amp.double() @ rotation).to(dtype2)
    sylvester_gaps = sylvester_gaps.to(dtype2)
    del rotation
    excluded = eom_deflation(previous, xo_r, yv_r, response_to_amp, inp, singlet = True)
    xo, yv, T_KL, core_to_amp, ninterp_block, ninterp_block_x, xchunk = assemble_eom_pairs(state, xo_r, yv_r, response_to_amp)
    n_amp = len(xo)
    t1 = state['t1'].to(dtype2)
    if state['A1'] is None:
        X, Y = xo @ po.T, yv @ hv.T
        A1 = aux_empty((n_amp, ninterp, n_amp), dtype2, device, inp.cpu_offload)
        for P0 in range(0, n_amp, ninterp_block):
            P1 = min(P0 + ninterp_block, n_amp)
            A1[P0:P1] = torch.einsum('PS, RS, QS->PRQ', Y[P0:P1], M_KL, X)
        A1v = A1.permute(0, 2, 1)
    else:
        X, Y = state['X'], state['Y']
        A1, A1v = state['A1'], state['A1v']
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    Foo_hat = state['Foo_hat'].to(dtype2)
    Fov_hat = state['Fov_hat'].to(dtype2)
    Fvv_hat = state['Fvv_hat'].to(dtype2)
    Foo_hat_add = state['Foo_hat_add']
    Fvv_hat_add = state['Fvv_hat_add']
    state.clear()

    nov = nvir * nocc
    n_core = sylvester_gaps.numel()
    n_dim = nov + n_core * n_core
    phi_amp = xo[:, :, None] * yv[:, None, :]
    Sx = xo @ xo.T
    Sy = yv @ yv.T
    WW_amp = Sx * Sy
    M_XY = M_KL @ (X * Y).T

    # O(ninterp**2 * n_amp**2); cache once outside the response iterations.
    eri_amp = aux_empty((ninterp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
    for K0 in range(0, n_amp, ninterp_block):
        K1 = min(K0 + ninterp_block, n_amp)
        tmp0 = X[K0:K1, None, :] * Y[None, :, :]
        for I0 in range(0, ninterp, ninterp_block_x):
            I1 = min(I0 + ninterp_block_x, ninterp)
            eri_amp[I0:I1, K0:K1] = torch.einsum('IJ, YZJ->IYZ', M_KL[I0:I1], tmp0)
        del tmp0

    phi_core = core_to_amp.T @ phi_amp.reshape(n_amp, nov)

    def vector_to_amplitudes(vector, transform = core_to_amp):
        r1 = torch.as_tensor(vector[:nov].copy(), dtype = dtype2, device = device).reshape(nvir, nocc)
        R_KL = torch.as_tensor(vector[nov:].copy(), dtype = dtype2, device = device).reshape(n_core, n_core)
        R_KL = transform @ R_KL @ transform.T
        return r1, 0.5 * (R_KL + R_KL.T)

    def compute_F_bar(r1):
        Foo_bar = Fov_hat @ r1
        Fov_bar = torch.zeros((nocc, nvir), dtype = dtype2, device = device)
        Fvo_bar = Fvv_hat @ r1 - r1 @ Foo_hat
        Fvv_bar = - r1 @ Fov_hat

        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = [b.to(dtype2) for b in (Boo, Bov, Bvo, Bvv)]
            tmp_q = torch.einsum('Qkc, ck->Q', Bov, r1)
            tmp_oo = Bov @ r1
            tmp_vo = Bvv @ r1
            Foo_bar += 2.0 * torch.einsum('Qij, Q->ij', Boo, tmp_q) - (tmp_oo @ Boo).sum(0)
            Fov_bar += 2.0 * torch.einsum('Qia, Q->ia', Bov, tmp_q) - (tmp_oo @ Bov).sum(0)
            Fvo_bar += 2.0 * torch.einsum('Qai, Q->ai', Bvo, tmp_q) - (tmp_vo @ Boo).sum(0)
            Fvv_bar += 2.0 * torch.einsum('Qab, Q->ab', Bvv, tmp_q) - (tmp_vo @ Bov).sum(0)
            del Boo, Bov, Bvo, Bvv, tmp_q, tmp_oo, tmp_vo

        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def compute_B_bar(r1, Boo, Bov, Bvv):
        Boo_bar = Bov @ r1
        Bvo_bar = Bvv @ r1 - r1 @ Boo
        Bvv_bar = - r1 @ Bov
        return Boo_bar, Bvo_bar, Bvv_bar

    def update_r1(r1, R_KL, Fov_bar, Fvo_bar):
        rho1 = Fvo_bar.clone()

        # I: T2-Fov response and R2-Fov coupling.
        for core, Fov in ((T_KL, Fov_bar), (R_KL, Fov_hat)):
            tmp0 = yv @ Fov.T
            tmp1 = torch.sum(xo * tmp0, dim = 1)
            tmp2 = xo @ tmp0.T
            tmp3 = 2.0 * torch.diag(core @ tmp1) - tmp2 * core.T
            rho1 += yv.T @ tmp3 @ xo
            del tmp0, tmp1, tmp2, tmp3

        # G/H: Share the spin-adapted RI-amplitude contractions.
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvv.to(dtype2)
            Boo_bar = Bov @ r1
            Bvv_bar = - r1 @ Bov
            tmp0 = xo @ Bov
            tmp1 = torch.einsum('QKa, Ka->QK', tmp0, yv)
            tmp2 = (tmp0 @ yv.T).transpose(1, 2)
            del tmp0
            tmp3 = tmp1 @ T_KL.T
            tmp4 = (tmp2 * T_KL[None, :, :]).transpose(1, 2) @ xo
            T_A = 2.0 * torch.einsum('QK, Kic->Qci', tmp3, phi_amp) - (tmp4.transpose(1, 2) @ yv).transpose(1, 2)
            del tmp3, tmp4
            tmp3 = tmp1 @ R_KL.T
            tmp4 = (tmp2 * R_KL[None, :, :]).transpose(1, 2) @ xo
            R_A = 2.0 * torch.einsum('QK, Kic->Qci', tmp3, phi_amp) - (tmp4.transpose(1, 2) @ yv).transpose(1, 2)
            del tmp1, tmp2, tmp3, tmp4
            rho1 += (Bvv_bar @ T_A).sum(0) + (Bvv @ R_A).sum(0)
            rho1 -= (T_A @ Boo_bar).sum(0) + (R_A @ Boo).sum(0)
            del T_A, R_A, Boo, Bov, Bvv, Boo_bar, Bvv_bar

        return rho1

    def compute_F_add(R_KL):
        Foo_bar_add = torch.zeros((nocc, nocc), dtype = dtype2, device = device)
        Fvv_bar_add = torch.zeros((nvir, nvir), dtype = dtype2, device = device)
        tmp0 = M_XY @ R_KL
        Foo_bar_add += 2.0 * po.T @ ((Y.T * tmp0) @ xo)
        Fvv_bar_add -= 2.0 * yv.T @ (tmp0 * X.T).T @ hv
        del tmp0

        tmp0 = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            tmp1 = R_KL[K0:K1, None, :] * Y.T[None, :, :]
            tmp0[K0:K1] = torch.einsum('KAL, KAL->KA', tmp1, A1[K0:K1].to(dtype2))
            del tmp1
        Foo_bar_add -= (tmp0 @ po).T @ xo
        del tmp0

        tmp0 = torch.zeros((n_amp, ninterp), dtype = dtype2, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            tmp1 = R_KL[K0:K1, :, None] * X[K0:K1, None, :]
            tmp0 += torch.einsum('KLA, KLA->LA', tmp1, A1v[K0:K1].to(dtype2))
            del tmp1
        Fvv_bar_add += yv.T @ (tmp0 @ hv)
        del tmp0

        return Foo_bar_add, Fvv_bar_add

    def update_r2_body(r1, R_KL, Boo, Bov, Bvo, Bvv, WT2, WR2):
        # RI terms: O(naux*n_amp**3 + naux*n_amp**2*(nocc + nvir)).
        Boo_bar, Bvo_bar, Bvv_bar = compute_B_bar(r1, Boo, Bov, Bvv)
        tmp1 = torch.einsum('Qai, Aia->QA', Bvo, phi_amp)

        tmp1_bar = torch.einsum('Qai, Aia->QA', Bvo_bar, phi_amp)
        del Bvo_bar
        tmp1_core = (core_to_amp.T @ tmp1.T).T
        tmp1_bar_core = (core_to_amp.T @ tmp1_bar.T).T
        dF = tmp1_bar_core.T @ tmp1_core + tmp1_core.T @ tmp1_bar_core

        # A/B: Differentiate both RI legs and the amplitude core.
        tmp_o = (xo @ Boo.transpose(1, 2)) @ xo.T
        tmp_o_bar = (xo @ Boo_bar.transpose(1, 2)) @ xo.T
        tmp_v = (yv @ Bvv) @ yv.T
        tmp_v_bar = (yv @ Bvv_bar) @ yv.T
        del Boo_bar, Bvv_bar

        tmp2 = tmp_o * Sy[None, :, :]
        tmp2_bar = tmp_o_bar * Sy[None, :, :]
        tmp3 = tmp2 @ T_KL
        tmp3_bar = tmp2_bar @ T_KL + tmp2 @ R_KL
        tmp3 = core_to_amp.T @ tmp3
        tmp3_bar = core_to_amp.T @ tmp3_bar
        tmp2_core = core_to_amp.T @ tmp2
        tmp2_bar_core = core_to_amp.T @ tmp2_bar
        dA = (tmp3_bar @ tmp2_core.transpose(1, 2) + tmp3 @ tmp2_bar_core.transpose(1, 2)).sum(0)
        del tmp3, tmp3_bar

        tmp4 = tmp_v * Sx[None, :, :]
        tmp4_bar = tmp_v_bar * Sx[None, :, :]
        tmp5 = tmp4 @ T_KL
        tmp5_bar = tmp4_bar @ T_KL + tmp4 @ R_KL
        tmp5 = core_to_amp.T @ tmp5
        tmp5_bar = core_to_amp.T @ tmp5_bar
        tmp4_core = core_to_amp.T @ tmp4
        tmp4_bar_core = core_to_amp.T @ tmp4_bar
        dB = (tmp5_bar @ tmp4_core.transpose(1, 2) + tmp5 @ tmp4_bar_core.transpose(1, 2)).sum(0)
        dC = - (tmp5_bar @ tmp2_core.transpose(1, 2) + tmp5 @ tmp2_bar_core.transpose(1, 2)).sum(0)
        del tmp2_core, tmp2_bar_core, tmp4_core, tmp4_bar_core
        del tmp2, tmp2_bar, tmp4, tmp4_bar, tmp5, tmp5_bar

        # C/D: Keep occupied exchanges explicit before the final pair transpose.
        tmp6 = torch.einsum('Qkc, Lkc->QL', Bov, phi_amp)
        dD = 2.0 * ((tmp1_bar_core.T @ tmp6) @ WT2.T + (tmp1_core.T @ tmp6) @ WR2.T)
        del tmp6
        tmp7 = torch.einsum('QAL, QAL->AL', tmp_o, tmp_v)
        tmp7_bar = torch.einsum('QAL, QAL->AL', tmp_o_bar, tmp_v) + torch.einsum('QAL, QAL->AL', tmp_o, tmp_v_bar)
        dD -= (core_to_amp.T @ tmp7_bar) @ WT2.T + (core_to_amp.T @ tmp7) @ WR2.T
        del tmp7, tmp7_bar, tmp_o, tmp_o_bar, tmp_v, tmp_v_bar

        tmp8 = torch.einsum('Qkc, Lk->QLc', Bov, xo)
        tmp9 = torch.einsum('QLc, Kc->QKL', tmp8, yv)
        del tmp8
        tmp10 = torch.zeros((len(Bov), n_amp), dtype = dtype2, device = device)
        tmp10_bar = torch.zeros((len(Bov), n_amp), dtype = dtype2, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            tmp11 = Sx[:, K0:K1, None] * Sy[:, None, :] * T_KL[None, K0:K1, :]
            tmp11_bar = Sx[:, K0:K1, None] * Sy[:, None, :] * R_KL[None, K0:K1, :]
            tmp10 += torch.einsum('BKL, QKL->QB', tmp11, tmp9[:, K0:K1])
            tmp10_bar += torch.einsum('BKL, QKL->QB', tmp11_bar, tmp9[:, K0:K1])
            del tmp11, tmp11_bar
        dD -= tmp1_bar_core.T @ ((core_to_amp.T @ tmp10.T).T) + tmp1_core.T @ ((core_to_amp.T @ tmp10_bar.T).T)
        del tmp1_core, tmp1_bar_core
        del tmp1, tmp1_bar, tmp9, tmp10, tmp10_bar

        return dF, dA, dB, dC, dD

    compiled_r2_body = update_r2_body
    if inp.use_compile and compile_enabled and n_amp >= inp.compile_min_ninterp:
        try:
            compiled_r2_body = torch.compile(update_r2_body)
        except Exception as e:
            print(" torch.compile failed (%s); keeping update_r2_body eager" % type(e).__name__, flush = True)

    def update_r2(r1, R_KL, Foo_bar, Fvv_bar, has_response_core):
        nonlocal compiled_r2_body
        WT2 = core_to_amp.T @ (WW_amp @ T_KL)
        WR2 = core_to_amp.T @ (WW_amp @ R_KL)
        rho2 = torch.zeros((n_core, n_core), dtype = dtype2, device = device)
        rho2_CDE = torch.zeros((n_core, n_core), dtype = dtype2, device = device)
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = [q.to(dtype2) for q in (Boo, Bov, Bvo, Bvv)]
            try:
                dF, dA, dB, dC, dD = compiled_r2_body(r1, R_KL, Boo, Bov, Bvo, Bvv, WT2, WR2)
            except Exception as e:
                if compiled_r2_body is update_r2_body:
                    raise
                print(" torch.compile failed (%s); switching update_r2_body to eager" % type(e).__name__, flush = True)
                compiled_r2_body = update_r2_body
                dF, dA, dB, dC, dD = compiled_r2_body(r1, R_KL, Boo, Bov, Bvo, Bvv, WT2, WR2)
            rho2 += dF + dA + dB
            rho2_CDE += dC + dD
            del dF, dA, dB, dC, dD, Boo, Bov, Bvo, Bvv

        # E: R2-Fock coupling and T2-Fock response.
        tmp_v = Sx * (yv @ (Fvv_hat + Fvv_hat_add) @ yv.T)
        tmp_o = Sy * (xo @ (Foo_hat + Foo_hat_add).T @ xo.T)
        tmp_v_bar = Sx * (yv @ Fvv_bar @ yv.T)
        tmp_o_bar = Sy * (xo @ Foo_bar.T @ xo.T)
        rho2_CDE += WR2 @ (core_to_amp.T @ (tmp_v - tmp_o)).T + WT2 @ (core_to_amp.T @ (tmp_v_bar - tmp_o_bar)).T
        del tmp_v, tmp_o, tmp_v_bar, tmp_o_bar, WT2, WR2

        if has_response_core:
            rho2_CDE += update_r2_quadratic(R_KL)
        rho2 += rho2_CDE + rho2_CDE.T
        del rho2_CDE

        rho2 = 0.5 * (rho2 + rho2.T)
        return 0.5 * (rho2 + rho2.T)

    def update_r2_quadratic(R_KL):
        rho2_D = torch.zeros((n_core, n_core), dtype = dtype2, device = device)

        # A/C quadratic terms: O(n_amp**2*nocc*nvir + ninterp*n_amp**3 + (ninterp*n_amp**2 + n_amp**3)*(nocc + nvir)).

        # Both amplitude occurrences have independent T2-R2 and R2-T2 contributions.
        tmp11_bar = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        tmp11 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            tmp11_bar[X0:X1] = torch.einsum('XY, Yia->Xia', R_KL[X0:X1], phi_amp)
            tmp11[X0:X1] = torch.einsum('XY, Yia->Xia', T_KL[X0:X1], phi_amp)

        if isinstance(eri_amp, AuxBuffer):
            tmp30_bar = project_offloaded_eri(eri_amp, xo, yv, po, hv, ((tmp11_bar, tmp11), (tmp11, tmp11_bar)), n_amp, ninterp, nocc, nvir, ninterp_block, dtype2, device)
            rho2_D += 0.5 * ((core_to_amp.T @ tmp30_bar.reshape(n_amp, nov)) @ phi_core.T)
            del tmp30_bar
        else:
            for X0 in range(0, n_amp, ninterp_block):
                X1 = min(X0 + ninterp_block, n_amp)
                tmp22_bar = torch.einsum('Xa, Yia->XYi', yv[X0:X1], tmp11_bar)
                tmp22 = torch.einsum('Xa, Yia->XYi', yv[X0:X1], tmp11)
                tmp23_bar = torch.einsum('Xi, Yia->XYa', xo[X0:X1], tmp11_bar)
                tmp23 = torch.einsum('Xi, Yia->XYa', xo[X0:X1], tmp11)
                tmp24_bar = torch.zeros((X1 - X0, n_amp, n_amp), dtype = dtype2, device = device)

                for I0 in range(0, ninterp, ninterp_block_x):
                    I1 = min(I0 + ninterp_block_x, ninterp)
                    tmp25_bar = torch.einsum('XYi, Ii->IXY', tmp22_bar, po[I0:I1])
                    tmp25 = torch.einsum('XYi, Ii->IXY', tmp22, po[I0:I1])
                    tmp26_bar = torch.einsum('XZa, Ia->IXZ', tmp23_bar, hv[I0:I1])
                    tmp26 = torch.einsum('XZa, Ia->IXZ', tmp23, hv[I0:I1])
                    tmp27 = eri_amp[I0:I1]
                    tmp28_bar = torch.einsum('IXY, IXZ->IXYZ', tmp25_bar, tmp26)
                    tmp24_bar += torch.einsum('IXYZ, IYZ->XYZ', tmp28_bar, tmp27)
                    tmp24_bar += torch.einsum('IXYZ, IYZ->XYZ', tmp28_bar.permute(0, 1, 3, 2), tmp27)
                    del tmp28_bar

                    tmp28_bar = torch.einsum('IXY, IXZ->IXYZ', tmp25, tmp26_bar)
                    tmp24_bar += torch.einsum('IXYZ, IYZ->XYZ', tmp28_bar, tmp27)
                    tmp24_bar += torch.einsum('IXYZ, IYZ->XYZ', tmp28_bar.permute(0, 1, 3, 2), tmp27)
                    del tmp25, tmp25_bar, tmp26, tmp26_bar, tmp27, tmp28_bar

                del tmp22, tmp22_bar, tmp23, tmp23_bar

                tmp29_bar = torch.einsum('Zi, XYZ->XYi', xo, tmp24_bar)
                tmp30_bar = torch.einsum('Ya, XYi->Xia', yv, tmp29_bar)
                del tmp29_bar
                rho2_D += 0.5 * ((core_to_amp[X0:X1].T @ tmp30_bar.reshape(X1 - X0, nov))) @ phi_core.T
                del tmp30_bar, tmp24_bar

        del tmp11, tmp11_bar

        # D quadratic terms: O(n_amp**3*nvir + n_amp**2*nocc*nvir + n_amp*ninterp*(nocc*nvir + ninterp*(nocc + nvir))).
        tmp12_bar = WW_amp @ R_KL.T
        tmp12 = WW_amp @ T_KL.T
        tmp13_bar = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        tmp13 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        tmp14_bar = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        tmp14 = torch.empty((n_amp, nocc, nvir), dtype = dtype2, device = device)
        for X0 in range(0, n_amp, ninterp_block):
            X1 = min(X0 + ninterp_block, n_amp)
            tmp19_bar = 2.0 * torch.einsum('XY, Yia->Xia', tmp12_bar[X0:X1], phi_amp)
            tmp19 = 2.0 * torch.einsum('XY, Yia->Xia', tmp12[X0:X1], phi_amp)
            tmp18_bar = Sy[X0:X1, :, None] * Sx[X0:X1, None, :] * R_KL[None, :, :]
            tmp18 = Sy[X0:X1, :, None] * Sx[X0:X1, None, :] * T_KL[None, :, :]
            tmp20_bar = torch.einsum('Za, XYZ->XYa', yv, tmp18_bar)
            tmp20 = torch.einsum('Za, XYZ->XYa', yv, tmp18)
            tmp21_bar = - torch.einsum('Yi, XYa->Xia', xo, tmp20_bar)
            tmp21 = - torch.einsum('Yi, XYa->Xia', xo, tmp20)
            del tmp18, tmp18_bar, tmp20, tmp20_bar
            tmp13_bar[X0:X1] = tmp19_bar + tmp21_bar
            tmp13[X0:X1] = tmp19 + tmp21
            tmp14_bar[X0:X1] = tmp21_bar
            tmp14[X0:X1] = tmp21
            del tmp19, tmp19_bar, tmp21, tmp21_bar

        tmp13_core = core_to_amp.T @ tmp13.reshape(n_amp, nov)
        tmp13_bar_core = core_to_amp.T @ tmp13_bar.reshape(n_amp, nov)
        tmp14_core = core_to_amp.T @ tmp14.reshape(n_amp, nov)
        tmp14_bar_core = core_to_amp.T @ tmp14_bar.reshape(n_amp, nov)

        tmp15_bar = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        tmp15 = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        for I0 in range(0, ninterp, ninterp_block_x):
            I1 = min(I0 + ninterp_block_x, ninterp)
            phi_eri = po[I0:I1, :, None] * hv[I0:I1, None, :]
            for X0 in range(0, n_amp, ninterp_block):
                X1 = min(X0 + ninterp_block, n_amp)
                tmp15_bar[X0:X1, I0:I1] = torch.einsum('Xia, Iia->XI', tmp13_bar[X0:X1], phi_eri)
                tmp15[X0:X1, I0:I1] = torch.einsum('Xia, Iia->XI', tmp13[X0:X1], phi_eri)
            del phi_eri
        tmp16_bar = tmp15_bar @ M_KL
        tmp16 = tmp15 @ M_KL
        rho2_D += 0.5 * (((core_to_amp.T @ tmp15_bar)) @ ((core_to_amp.T @ tmp16)).T + ((core_to_amp.T @ tmp15)) @ ((core_to_amp.T @ tmp16_bar)).T)
        del tmp15, tmp15_bar, tmp16, tmp16_bar

        for X0 in range(0, n_amp, ninterp_block_x):
            X1 = min(X0 + ninterp_block_x, n_amp)
            tmp31_bar = torch.einsum('Ja, Xia->XJi', hv, tmp13_bar[X0:X1])
            tmp31 = torch.einsum('Ja, Xia->XJi', hv, tmp13[X0:X1])
            tmp32_bar = torch.einsum('Ii, XJi->XIJ', po, tmp31_bar)
            tmp32 = torch.einsum('Ii, XJi->XIJ', po, tmp31)
            del tmp31, tmp31_bar
            tmp33_bar = torch.einsum('Ia, XIJ->XaJ', hv, tmp32_bar * M_KL[None, :, :])
            tmp33 = torch.einsum('Ia, XIJ->XaJ', hv, tmp32 * M_KL[None, :, :])
            tmp34_bar = torch.einsum('Ji, XaJ->Xia', po, tmp33_bar)
            tmp34 = torch.einsum('Ji, XaJ->Xia', po, tmp33)
            del tmp32, tmp32_bar, tmp33, tmp33_bar

            tmp35_bar = torch.einsum('Ja, Xia->XJi', hv, tmp14_bar[X0:X1])
            tmp35 = torch.einsum('Ja, Xia->XJi', hv, tmp14[X0:X1])
            tmp36_bar = torch.einsum('Ii, XJi->XIJ', po, tmp35_bar)
            tmp36 = torch.einsum('Ii, XJi->XIJ', po, tmp35)
            del tmp35, tmp35_bar
            tmp37_bar = torch.einsum('Ia, XIJ->XaJ', hv, tmp36_bar * M_KL[None, :, :])
            tmp37 = torch.einsum('Ia, XIJ->XaJ', hv, tmp36 * M_KL[None, :, :])
            tmp38_bar = torch.einsum('Ji, XaJ->Xia', po, tmp37_bar)
            tmp38 = torch.einsum('Ji, XaJ->Xia', po, tmp37)
            del tmp36, tmp36_bar, tmp37, tmp37_bar

            rho2_D -= 0.25 * ((core_to_amp[X0:X1].T @ tmp34_bar.reshape(X1 - X0, nov))) @ tmp13_core.T
            rho2_D -= 0.25 * ((core_to_amp[X0:X1].T @ tmp34.reshape(X1 - X0, nov))) @ tmp13_bar_core.T
            rho2_D += 0.25 * ((core_to_amp[X0:X1].T @ tmp38_bar.reshape(X1 - X0, nov))) @ tmp14_core.T
            rho2_D += 0.25 * ((core_to_amp[X0:X1].T @ tmp38.reshape(X1 - X0, nov))) @ tmp14_bar_core.T
            del tmp34, tmp34_bar, tmp38, tmp38_bar

        del tmp12, tmp12_bar, tmp13, tmp13_bar, tmp14, tmp14_bar, tmp13_core, tmp13_bar_core, tmp14_core, tmp14_bar_core

        return rho2_D

    def matvec(vector):
        r1, R_KL = vector_to_amplitudes(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1 = update_r1(r1, R_KL, Fov_bar, Fvo_bar)
        Foo_bar_add, Fvv_bar_add = compute_F_add(R_KL)
        has_response_core = np.any(vector[nov:])
        rho2 = update_r2(r1, R_KL, Foo_bar + Foo_bar_add, Fvv_bar + Fvv_bar_add, has_response_core)
        vector = torch.cat((rho1.reshape(-1), rho2.reshape(-1))).detach().cpu().numpy()
        del r1, R_KL, rho1, rho2, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Foo_bar_add, Fvv_bar_add
        if excluded is not None:
            rows = excluded.numpy()
            vector -= rows.T @ (rows @ vector)
        return vector

    # The diagonal orbital-gap model also supplies fallback guesses.
    nroot = min(inp.nroot, nov + n_core * (n_core + 1) // 2)
    if target is not None and len(target[0]) != nroot:
        raise ValueError("CIS target count exceeds the retained excitation space")
    pair_gaps = sylvester_gaps[:, None] + sylvester_gaps[None, :]
    diagonal = torch.cat((-Dai.reshape(-1), pair_gaps.reshape(-1))).cpu().numpy()
    del pair_gaps

    def precondition(residual, omega):
        r1 = torch.as_tensor(residual[:nov].copy(), dtype = dtype2, device = device).reshape(nvir, nocc)
        rhs = torch.as_tensor(residual[nov:].copy(), dtype = dtype2, device = device).reshape(n_core, n_core)
        dR_KL = solve_sylvester(0.5 * (rhs + rhs.T), sylvester_gaps, omega)
        denominator = Dai + omega
        floor = torch.finfo(dtype2).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        return torch.cat(((r1 / denominator).reshape(-1), dR_KL.reshape(-1))).detach().cpu().numpy()

    # ---- singlet CIS initial guesses ----
    guesses = []
    for column in starts:
        vector = np.zeros(n_dim, dtype = np_dtype)
        vector[:nov] = column
        guesses.append(vector / np.linalg.norm(vector))
    if not inp.flag_davidson:
        guesses = mix_cis_guesses(guesses, nroot)
    for index in np.argsort(diagonal):
        if len(guesses) >= nroot:
            break
        vector = np.zeros(n_dim, dtype = diagonal.dtype)
        vector[index] = 1.0
        if index >= nov:
            R_KL = vector[nov:].reshape(n_core, n_core)
            R_KL[:] = 0.5 * (R_KL + R_KL.T)
        for _ in range(2):
            for guess in guesses:
                vector -= np.dot(guess, vector) * guess
        norm = np.linalg.norm(vector)
        if norm > 1.0e-10:
            guesses.append(vector / norm)

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    e_convergence = inp.e_convergence
    r_convergence = inp.r_convergence

    def metric_vector(vector):
        vector = vector.to(dtype2)
        core = vector[nov:].reshape(n_core, n_core)
        core = 0.5 * (core + core.T)
        vector = torch.cat((vector[:nov], core.reshape(-1)))
        if excluded is not None:
            vector -= excluded.T @ (excluded @ vector)
        return vector

    def metric_norm(vector):
        return torch.linalg.vector_norm(metric_vector(vector))

    def metric_dot(vector, other):
        return np.dot(vector, metric_vector(torch.as_tensor(other)).numpy())

    if inp.flag_davidson:
        print("\n starting THC-CCSD singlet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"  conv: {r_convergence:9.2e}", flush = True)
        lindep = max(10.0 * torch.finfo(dtype2).eps, 1.0e-12)
        basis = []

        def orthogonalize(vector, basis_vectors):
            vector = metric_vector(vector)
            norm = metric_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            vector = vector / norm

            # Two passes keep the trial space orthogonal near convergence.
            for _ in range(2):
                for previous in basis_vectors:
                    vector -= torch.dot(previous, metric_vector(vector)) * previous
            norm = metric_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            return vector / norm

        for guess in guesses:
            vector = orthogonalize(torch.as_tensor(guess, dtype = dtype2).clone(), basis)
            if vector is not None:
                basis.append(vector)
        if len(basis) < nroot:
            raise RuntimeError("Davidson initial vectors are linearly dependent")

        print(f" Davidson roots: {nroot} tracked, {nroot} requested", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += f" {'max_dE':^11}   {'ave_res':^10}"
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        sigma_basis = [torch.as_tensor(matvec(vector.numpy()), dtype = dtype2) for vector in basis]
        max_space = max(40, 20 * nroot)
        previous_e_exc = None
        previous_matched = np.zeros(nroot, dtype = bool)
        for davidson_i in range(1, maxiter + 1):
            V = torch.stack(basis, dim = 1)
            AV = torch.stack(sigma_basis, dim = 1)
            GV = torch.stack([metric_vector(vector) for vector in basis], dim = 1)
            h_sub = GV.T @ AV
            g_sub = V.T @ GV
            g_sub = 0.5 * (g_sub + g_sub.T)
            overlap_values, overlap_vectors = torch.linalg.eigh(g_sub)
            overlap_cutoff = max(inp.rcond_g, 100.0 * torch.finfo(dtype2).eps) * torch.max(torch.abs(overlap_values))
            if overlap_values[0] < -overlap_cutoff:
                raise RuntimeError("Davidson subspace overlap has negative eigenvalues")
            retained = overlap_values > overlap_cutoff
            if torch.count_nonzero(retained) < nroot:
                raise RuntimeError("Davidson subspace has too few independent physical directions")
            transform = overlap_vectors[:, retained] / torch.sqrt(overlap_values[retained])[None, :]
            eigenvalues, coefficients = torch.linalg.eig(transform.T @ h_sub @ transform)
            cross = None if previous_e_exc is None else (np.stack(vectors) @ GV.numpy()) @ transform.numpy()
            singles_basis = None if target is None else (V[:nov] @ transform).numpy()
            e_exc, selected, matched, recovery = davidson_root_selection(
                eigenvalues.numpy(), coefficients.numpy(), nroot, previous_e_exc, cross,
                debug = inp.m_debug, label = "Singlet", iteration = davidson_i, target = target, singles_basis = singles_basis)
            ritz_weights = transform @ torch.as_tensor(selected, dtype = dtype2)
            ritz_vectors = V @ ritz_weights
            ritz_sigma = AV @ ritz_weights
            omega = torch.as_tensor(e_exc, dtype = dtype2)
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = np.all(matched & previous_matched) and max_dE < e_convergence
            residual = ritz_sigma[:, :nroot] - ritz_vectors[:, :nroot] * omega
            residual_norm = torch.stack([metric_norm(vector) for vector in residual.T])

            refresh_sigma = False
            cached_converged = residual_norm < r_convergence
            if torch.any(cached_converged) or energy_converged or davidson_i == maxiter:
                for root in range(nroot):
                    sigma = torch.as_tensor(matvec(ritz_vectors[:, root].numpy()), dtype = dtype2)
                    residual[:, root] = sigma - omega[root] * ritz_vectors[:, root]
                    residual_norm[root] = metric_norm(residual[:, root])
                    ritz_sigma[:, root] = sigma
                    del sigma
                refresh_sigma = torch.any(cached_converged & (residual_norm >= r_convergence)).item()
            converged = matched & ((residual_norm < r_convergence).numpy() | energy_converged)
            vectors = [ritz_vectors[:, root].numpy().copy() for root in range(nroot)]
            print(f"{davidson_i:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print(f"  {max_dE:11.4e}", end = "")
            previous_e_exc = e_exc.copy()
            previous_matched = matched
            print(f"   {residual_norm.mean().item():10.4e}", flush = True)
            if np.all(converged) or davidson_i == maxiter:
                break

            corrections = []
            for root in range(nroot):
                if converged[root]:
                    continue
                correction = torch.as_tensor(precondition(residual[:, root].numpy(), omega[root].item()), dtype = dtype2)
                vector = orthogonalize(correction, basis + corrections)
                if vector is not None:
                    corrections.append(vector)
                del correction
            for mode, value in recovery:
                weight = transform.numpy() @ mode
                shift = value * weight
                for right, left in ((weight.real, shift.real), (weight.imag, shift.imag)):
                    outside = AV.numpy() @ right - GV.numpy() @ left
                    step = precondition(outside, value.real)
                    vector = orthogonalize(torch.as_tensor(step, dtype = dtype2), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
            if not corrections:
                warnings.warn("Davidson subspace cannot be expanded further.", RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis, sigma_basis = [], []
                for root in range(ritz_vectors.shape[1]):
                    vector = ritz_vectors[:, root].clone()
                    sigma = ritz_sigma[:, root].clone()

                    # Apply every basis transformation to its cached sigma partner.
                    for _ in range(2):
                        for previous, previous_sigma in zip(basis, sigma_basis):
                            coefficient = torch.dot(previous, metric_vector(vector))
                            vector -= coefficient * previous
                            sigma -= coefficient * previous_sigma
                    norm = metric_norm(vector)
                    if torch.isfinite(norm) and norm >= lindep:
                        basis.append(vector / norm)
                        sigma_basis.append(torch.as_tensor(matvec(basis[-1].numpy()), dtype = dtype2) if refresh_sigma else sigma / norm)
                    del vector, sigma, norm
                restart_corrections = corrections
                corrections = []
                for correction in restart_corrections:
                    vector = orthogonalize(correction.clone(), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
                del restart_corrections
            for vector in corrections:
                basis.append(vector)
                sigma_basis.append(torch.as_tensor(matvec(vector.numpy()), dtype = dtype2))
            del V, AV, GV, h_sub, g_sub, overlap_values, overlap_vectors, retained, transform
            del eigenvalues, coefficients, cross, selected, ritz_weights, ritz_vectors, ritz_sigma, residual, corrections
        all_converged = np.all(converged)
        order = np.arange(nroot) if target is not None else np.argsort(e_exc, kind = 'stable')[:nroot]
        e_exc, converged = e_exc[order], converged[order]
        vectors = [vectors[root] for root in order]
        print(separator, flush = True)
        if all_converged:
            print(" THC-CCSD Davidson solver converged in", davidson_i, "iterations!", flush = True)
        else:
            print(" THC-CCSD Davidson solver did not converge after", davidson_i, "iterations!", flush = True)

    else:
        flag_diis = inp.flag_diis
        diis_max_count = inp.diis_max_count
        diis_factor = inp.diis_factor
        diis_device = torch.device('cpu')

        # ---- fixed-point iterations with DIIS ----
        vectors = [guess.astype(np_dtype, copy = False) / metric_norm(torch.as_tensor(guess)).item() for guess in guesses]
        e_exc = torch.empty(nroot, dtype = dtype2).numpy()
        dr_tot = torch.empty(nroot, dtype = dtype2).numpy()
        residual_tot = torch.empty(nroot, dtype = dtype2).numpy()
        converged = np.zeros(nroot, dtype = bool)
        r_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        e_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        print("\n starting THC-CCSD singlet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        previous_e_exc = None
        for i in range(1, maxiter + 1):
            updated = vectors.copy()
            use_diis = flag_diis and 4 <= i <= maxiter
            if use_diis and i == 4:
                print("  start DIIS", flush = True)
            for root in range(nroot):
                if converged[root]:
                    continue
                vector = vectors[root]
                sigma = matvec(vector)
                energy = metric_dot(vector, sigma) / metric_dot(vector, vector)
                error = sigma - energy * vector
                residual = metric_norm(torch.as_tensor(error)).item()
                correction = precondition(error, energy)
                correction -= vector * metric_dot(vector, correction) / metric_dot(vector, vector)
                dr = metric_norm(torch.as_tensor(correction)).item()
                e_exc[root] = energy
                dr_tot[root] = dr
                residual_tot[root] = residual
                converged[root] = residual < r_convergence
                if not converged[root]:
                    trial = vector + correction
                    if use_diis:
                        r_add = torch.as_tensor(trial, dtype = dtype, device = diis_device)
                        e_add = torch.as_tensor(correction, dtype = dtype, device = diis_device)
                        r_all[root] = torch.cat([r_all[root], r_add.unsqueeze(0)], dim = 0)
                        e_all[root] = torch.cat([e_all[root], e_add.unsqueeze(0)], dim = 0)
                        r_all[root], e_all[root], r_new = diis_cal(r_all[root], e_all[root], diis_max_count, dtype, diis_device, dtype2)
                        trial = diis_factor * trial + (1.0 - diis_factor) * r_new.cpu().numpy()
                        del r_add, e_add, r_new
                    updated[root] = trial / metric_norm(torch.as_tensor(trial)).item()
                del sigma, error, correction
            print("%4d" % i, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = max_dE < e_convergence
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print("  %11.4e" % max_dE, end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_tot)), flush = True)
            if np.all(converged) or energy_converged:
                break
            previous_e_exc = e_exc.copy()
            vectors = updated
        print(separator, flush = True)
        for root, vector in enumerate(vectors):
            sigma = matvec(vector)
            e_exc[root] = metric_dot(vector, sigma) / metric_dot(vector, vector)
            residual = metric_norm(torch.as_tensor(sigma - e_exc[root] * vector)).item()
            converged[root] = residual < r_convergence or energy_converged
        for root in range(1, nroot):
            for previous in range(root):
                overlap = abs(metric_dot(vectors[previous], vectors[root]))
                overlap /= np.sqrt(metric_dot(vectors[previous], vectors[previous]) * metric_dot(vectors[root], vectors[root]))
                if abs(e_exc[root] - e_exc[previous]) < 10.0 * r_convergence and overlap > 1.0 - 10.0 * r_convergence:
                    converged[root] = False
                    warnings.warn("Fixed-point roots %d and %d collapsed to the same state; use Davidson for distinct roots." % (previous + 1, root + 1), RuntimeWarning)
        del r_all, e_all, sigma, dr_tot, residual_tot
        if np.all(converged):
            print(" THC-CCSD right-hand excitation equations converged in", i, "iterations!", flush = True)
        else:
            print(" THC-CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" THC-CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)
    amplitudes = [vector_to_amplitudes(vector, response_to_amp) for vector in vectors]

    print("\n exci_r: ", np.array2string(np.asarray(e_exc), formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(np.asarray(e_exc) * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s" % (root + 1, converged[root]), flush = True)
        print_amplitudes_t1(amplitudes[root][0], name = "R")
    if not np.all(converged):
        warnings.warn("Some EE-EOM-THC-CCSD roots did not converge.", RuntimeWarning)

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_s = torch.as_tensor(np.asarray(e_exc), dtype = dtype2),
        r1_s = torch.stack([r1.cpu() for r1, _ in amplitudes]),
        R_KL_s = torch.stack([r2.cpu() for _, r2 in amplitudes]),
        xo_s = xo_r.cpu(), yv_s = yv_r.cpu(),
    )
    if root_data is not None:
        state['eom_converged'] = bool(np.all(converged))
    return out


# ==============================================================================
# Triplet excited-state solver: CCSDInput->(partial CCSDOutput, internal state).
# ==============================================================================

def solve_triplet_excited_states(inp, out, state):
    root_data = state.pop('eom_root', None)
    if inp.flag_davidson and root_data is None:
        return solve_eom_states(inp, out, state, singlet = False)
    dtype2 = inp.dtype2
    np_dtype = torch.empty((), dtype = dtype2).numpy().dtype
    device = inp.device

    # Unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    naux = state['naux']
    ninterp = state['ninterp']
    n_amp_g = state['n_amp']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    po, hv, M_KL = state['po'], state['hv'], state['M_KL']
    if root_data is None:
        cis_guesses, cis_energies, target, fit_indices = eom_cis_guesses(inp, state, singlet = False)
        starts, previous = cis_guesses, ()
    else:
        cis_guesses, cis_energies, target, fit_indices, starts, previous = root_data
    xo_r, yv_r, response_to_amp, gram = eom_response_pairs(inp, state, cis_guesses, cis_energies, singlet = False, fit_indices = fit_indices)
    del gram, cis_energies
    sylvester_gaps, rotation = sylvester_spectrum(xo_r, yv_r, eo, ev, response_to_amp)
    response_to_amp = (response_to_amp.double() @ rotation).to(dtype2)
    sylvester_gaps = sylvester_gaps.to(dtype2)
    del rotation
    excluded = eom_deflation(previous, xo_r, yv_r, response_to_amp, inp, singlet = False)
    if excluded is not None:
        excluded = excluded.numpy()
    xo, yv, T, core_to_amp, ninterp_block, ninterp_block_x, xchunk = assemble_eom_pairs(state, xo_r, yv_r, response_to_amp)
    n_amp = len(xo)
    g_pairs = slice(0, n_amp_g)
    r_pairs = slice(n_amp_g if n_amp_g < n_amp else 0, n_amp)
    n_response = r_pairs.stop - r_pairs.start
    Foo = state['Foo_hat'].to(dtype2)
    Fov = state['Fov_hat'].to(dtype2)
    Fvv = state['Fvv_hat'].to(dtype2)
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    state.clear()

    nov = nocc * nvir
    n_core = sylvester_gaps.numel()
    ncore2 = n_core * n_core
    n_dim = nov + 2 * ncore2
    phi_amp = yv[:, :, None] * xo[:, None, :]
    X = xo @ po.T
    Y = yv @ hv.T
    XY = X * Y
    XYM = XY @ M_KL.T

    # eri_amp[A,M,N] = sum_B M[A,B] X[M,B] Y[N,B]; O(ninterp^2*n_amp^2).
    eri_amp = torch.empty((ninterp, n_amp, n_amp), dtype = dtype2, device = device)
    for M0 in range(0, n_amp, ninterp_block):
        M1 = min(M0 + ninterp_block, n_amp)
        for N0 in range(0, n_amp, ninterp_block):
            N1 = min(N0 + ninterp_block, n_amp)
            tmp0 = X[M0:M1, None, :] * Y[None, N0:N1, :]
            for A0 in range(0, ninterp, ninterp_block_x):
                A1 = min(A0 + ninterp_block_x, ninterp)
                eri_amp[A0:A1, M0:M1, N0:N1] = torch.einsum('AB, MNB->AMN', M_KL[A0:A1], tmp0)
            del tmp0

    # Cubic kernels use the existing offload policy; construction work is blocked.
    # H_C[U,N,V] = sum_A X[U,A] Y[N,A] eri_amp[A,N,V].
    H_C = aux_empty((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
    H_D = aux_empty((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
    H_DT = aux_empty((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
    for N in range(n_amp):
        for U0 in range(0, n_amp, ninterp_block):
            U1 = min(U0 + ninterp_block, n_amp)
            H_C[U0:U1, N, :] = X[U0:U1] @ (Y[N, :, None] * eri_amp[:, N, :])
    for M0 in range(0, n_amp, ninterp_block):
        M1 = min(M0 + ninterp_block, n_amp)
        tmp0 = torch.empty((M1 - M0, n_amp, n_amp), dtype = dtype2, device = device)
        tmp1 = torch.empty((M1 - M0, n_amp, n_amp), dtype = dtype2, device = device)
        for N in range(n_amp):
            tmp0[:, :, N] = (X[M0:M1] * XYM[N, None, :]) @ Y.T
            tmp1[:, :, N] = (eri_amp[:, M0:M1, N] * X[N, :, None]).T @ Y.T
        H_DT[M0:M1] = T.T[M0:M1, :, None] * tmp0
        tmp1.neg_().add_(tmp0, alpha = 2.0)
        del tmp0
        for U0 in range(0, n_amp, ninterp_block):
            U1 = min(U0 + ninterp_block, n_amp)
            H_D[U0:U1, M0:M1] = torch.einsum('UV, MNV->UMN', T[U0:U1], tmp1)
        del tmp1
    W_D = 2.0 * (XY @ M_KL @ XY.T)
    for N0 in range(0, n_amp, ninterp_block):
        N1 = min(N0 + ninterp_block, n_amp)
        for V0 in range(0, n_amp, ninterp_block):
            V1 = min(V0 + ninterp_block, n_amp)
            W_D[N0:N1, V0:V1] -= torch.einsum('NA, VA, AVN->NV', X[N0:N1], Y[V0:V1], eri_amp[:, V0:V1, N0:N1])
    del XY

    def compute_E_exchange(core):
        # E exchange densities: (n_amp,ninterp); block both THC spaces.
        vv_exchange = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        oo_exchange = torch.empty((n_amp, ninterp), dtype = dtype2, device = device)
        for A0 in range(0, ninterp, ninterp_block_x):
            A1 = min(A0 + ninterp_block_x, ninterp)
            for N0 in range(0, n_amp, ninterp_block):
                N1 = min(N0 + ninterp_block, n_amp)
                vv_exchange[N0:N1, A0:A1] = torch.einsum('MN, MA, ANM->NA', core[:, N0:N1], X[:, A0:A1], eri_amp[A0:A1, N0:N1, :])
                oo_exchange[N0:N1, A0:A1] = torch.einsum('MN, MA, AMN->NA', core[:, N0:N1], Y[:, A0:A1], eri_amp[A0:A1, :, N0:N1])
        return vv_exchange, oo_exchange

    # Ground-state E: hat L(lc,kd) = 2 g(lc,kd) - g(ld,kc).
    tmp0, tmp1 = compute_E_exchange(T)
    Fve = Fvv + yv.T @ (tmp0 - 2.0 * X * (T.T @ XYM)) @ hv
    Foe = Foo + po.T @ (2.0 * Y * (T.T @ XYM) - tmp1).T @ xo
    del tmp0, tmp1

    def compute_F_bar(r1):
        Foo_bar = Fov @ r1
        Fov_bar = -po.T @ (M_KL * (hv @ r1 @ po.T)) @ hv
        Fvo_bar = Fvv @ r1 - r1 @ Foo
        Fvv_bar = -r1 @ Fov
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvv.to(dtype2)
            tmp0 = Bov @ r1
            Foo_bar -= (tmp0 @ Boo).sum(0)
            del tmp0
            tmp0 = Bvv @ r1
            Fvo_bar -= (tmp0 @ Boo).sum(0)
            Fvv_bar -= (tmp0 @ Bov).sum(0)
            del Boo, Bov, Bvv, tmp0
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def update_r1(r1, Rp, Rm, Fov_bar, Fvo_bar):
        # RI cost: O(naux*(n_amp^2*(nocc+nvir)+nocc*nvir*(n_amp+nocc+nvir))).
        # I/J: Physical r+ = (U+ - Pij U+)/2, physical r- = U-.
        tmp0 = xo @ Fov_bar @ yv.T
        rho_I1 = -yv.T @ ((tmp0 * T.T) @ xo)
        del tmp0
        tmp0 = xo @ Fov @ yv.T
        tmp1 = (0.5 * Rp + Rm) @ tmp0.diag()
        rho_I2 = 2.0 * yv.T @ (tmp1[:, None] * xo - 0.5 * (tmp0 * Rp.T) @ xo)
        del tmp0, tmp1
        rho_G1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rho_H1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rho_G2 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        rho_H2 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvv.to(dtype2)
            Boo_bar = Bov @ r1
            Bvv_bar = -r1 @ Bov
            tmp0 = xo @ Bov
            tmp1 = torch.einsum('QMa, Ma->QM', tmp0, yv)
            tmp2 = tmp0 @ yv.T
            del tmp0
            T_A = 2.0 * torch.einsum('QM, Mai->Qai', tmp1 @ T.T, phi_amp) - yv.T @ ((tmp2 * T.T) @ xo)
            R_A = torch.einsum('QM, Mai->Qai', tmp1 @ (0.5 * Rp + Rm).T, phi_amp) - 0.5 * yv.T @ ((tmp2 * Rp.T) @ xo)
            del tmp1, tmp2
            # G1/H1: Only the allowed barred RI legs remain in bar L.
            rho_G1 += (Bvv_bar @ T_A).sum(0)
            rho_H1 -= (T_A @ Boo_bar).sum(0)
            rho_G2 += 2.0 * (Bvv @ R_A).sum(0)
            rho_H2 -= 2.0 * (R_A @ Boo).sum(0)
            del Boo, Bov, Bvv, Boo_bar, Bvv_bar, T_A, R_A
        return rho_G1 + rho_H1 + rho_I1 + rho_G2 + rho_H2 + rho_I2 + Fvo_bar

    def compute_A_quadratic(core_left, core_right, left_pairs, right_pairs, O, V, occupied_exchange):
        # A = sum_klcd U(left)_kl^ab U(right)_ij^cd (kc|ld).
        # The projected result only needs the response rows and columns.
        n_left = left_pairs.stop - left_pairs.start
        n_right = right_pairs.stop - right_pairs.start
        core_left = core_left[left_pairs, left_pairs].T
        core_right = core_right[right_pairs, right_pairs].T
        V = V[r_pairs, left_pairs]
        O = O[r_pairs, right_pairs]
        elem = xo.element_size()
        direct = torch.empty((n_response, n_response), dtype = dtype2, device = device)
        l_block = max(1, min(n_response, ninterp_block, 200_000_000 // ((n_left + n_response) * n_right * elem)))
        for L0 in range(0, n_response, l_block):
            L1 = min(L0 + l_block, n_response)
            block = max(1, min(ninterp, xchunk, 200_000_000 // ((L1 - L0) * (n_left * n_right + n_left + n_right) * elem)))
            tmp0 = torch.zeros((L1 - L0, n_left, n_right), dtype = dtype2, device = device)
            for B0 in range(0, ninterp, block):
                B1 = min(B0 + block, ninterp)
                left = (V[None, L0:L1, :] * X[left_pairs, B0:B1].T[:, None, :]) @ core_left
                right = (O[None, L0:L1, :] * Y[right_pairs, B0:B1].T[:, None, :]) @ core_right
                tmp1 = left[:, :, :, None] * right[:, :, None, :]
                del left, right
                tmp1.mul_(eri_amp[B0:B1, left_pairs, right_pairs][:, None, :, :])
                tmp0 += tmp1.sum(0)
                del tmp1
            tmp1 = V @ tmp0
            del tmp0
            tmp1.mul_(O)
            direct[:, L0:L1] = tmp1.sum(2).T
            del tmp1
        if not occupied_exchange:
            return direct, None

        # Batch the exchange over B and K without caching cubic factors on the host.
        pair_size = n_response * (n_left + n_right)
        block = max(1, min(ninterp, xchunk, 200_000_000 // ((2 * pair_size + n_left * n_right) * elem)))
        exchange = torch.zeros((n_response, n_response), dtype = dtype2, device = device)
        for B0 in range(0, ninterp, block):
            B1 = min(B0 + block, ninterp)
            left = ((V[None, :, :] * X[left_pairs, B0:B1].T[:, None, :]) @ core_left).transpose(1, 2)
            right = ((O[None, :, :] * Y[right_pairs, B0:B1].T[:, None, :]) @ core_right).transpose(1, 2)
            eri = eri_amp[B0:B1, left_pairs, right_pairs].contiguous()
            k_block = max(1, min(n_response, 200_000_000 // ((B1 - B0) * pair_size * elem)))
            for K0 in range(0, n_response, k_block):
                K1 = min(K0 + k_block, n_response)
                tmp0 = torch.empty((B1 - B0, n_right, K1 - K0, n_response), dtype = dtype2, device = device)
                torch.mul(right[:, :, K0:K1, None], O.T[None, :, None, :], out = tmp0)
                tmp1 = torch.bmm(eri, tmp0.flatten(2)).reshape(B1 - B0, n_left, K1 - K0, n_response)
                del tmp0
                tmp1.mul_(left[:, :, None, :])
                tmp1.mul_(V[K0:K1].T[None, :, :, None])
                exchange[K0:K1] += tmp1.sum((0, 1))
                del tmp1
            del left, right, eri
        return direct, exchange

    def compute_C_quadratic(R, O, V, S, positive):
        # C0 uses U_jk^bc t_li^ad (lc|kd); C1 swaps input j,k.
        # C2 and C3 also exchange the external occupied legs.
        C0 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        C3 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        C1 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device) if positive else None
        C2 = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device) if positive else None
        SR = S @ R
        elem = xo.element_size()
        block = max(1, min(ninterp_block, 200_000_000 // (n_amp ** 2 * elem)))
        k_work = 4 * n_amp ** 2 + 3 * n_amp * ninterp + 2 * ninterp ** 2 + block ** 2 * ninterp
        k_block = max(1, min(n_amp, 200_000_000 // (k_work * elem)))
        if positive:
            # Read each output tile of H_C once and use it for all K blocks.
            h_k_block = max(1, min(n_amp, 200_000_000 // (3 * block * n_amp * elem)))
            for V0 in range(0, n_amp, block):
                V1 = min(V0 + block, n_amp)
                tmp_core = R @ H_C[:, :, V0:V1]
                tmp_core.mul_(T[:, None, V0:V1])
                tmp_core = tmp_core.flatten(1)
                for K0 in range(0, n_amp, h_k_block):
                    K1 = min(K0 + h_k_block, n_amp)
                    tmp0 = (V[K0:K1] @ tmp_core).reshape(K1 - K0, n_amp, V1 - V0)
                    tmp0.mul_(O[K0:K1, :, None])
                    tmp1 = V @ tmp0
                    tmp1.mul_(O[:, V0:V1])
                    C2[K0:K1] += tmp1.sum(2)
                    del tmp0, tmp1
                del tmp_core
        for K0 in range(0, n_amp, k_block):
            K1 = min(K0 + k_block, n_amp)
            tmp0 = X.T @ (T * V[K0:K1, :, None] * O[K0:K1, None, :]) @ Y
            tmp1 = X @ (M_KL * tmp0).transpose(1, 2) @ Y.T
            C0[K0:K1] = tmp1.diagonal(dim1 = 1, dim2 = 2) @ SR.T
            if positive:
                C1[K0:K1] = ((V @ (R * tmp1)) * O).sum(2)
            del tmp0, tmp1
            tmp0 = T.T @ (V[K0:K1, :, None] * X)
            tmp1 = R @ (O[K0:K1, :, None] * Y)
            tmp2 = torch.empty((K1 - K0, n_amp, n_amp), dtype = dtype2, device = device)
            for M0 in range(0, n_amp, block):
                M1 = min(M0 + block, n_amp)
                for V0 in range(0, n_amp, block):
                    V1 = min(V0 + block, n_amp)
                    tmp2[:, M0:M1, V0:V1] = torch.einsum('KMA, KVA, AMV->KMV', tmp1[:, M0:M1], tmp0[:, V0:V1], eri_amp[:, M0:M1, V0:V1])
            del tmp0, tmp1
            tmp0 = V @ tmp2
            del tmp2
            tmp0.mul_(O)
            C3[K0:K1] = tmp0.sum(2)
            del tmp0
        return C0, C1, C2, C3

    def compute_D_quadratic(R, O, V, S, positive):
        # D1 swaps input j,k; D2 and D3 also exchange the external occupied legs.
        tmp_core = T @ W_D.T @ R.T
        D0 = S @ tmp_core @ S.T
        D2 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        D1 = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device) if positive else None
        D3 = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device) if positive else None
        SR = S @ R
        elem = xo.element_size()
        block = max(1, min(ninterp_block, 200_000_000 // (n_amp ** 2 * elem)))
        k_work = 5 * n_amp ** 2 + 4 * n_amp * ninterp
        k_block = max(1, min(n_amp, 200_000_000 // (k_work * elem)))
        for K0 in range(0, n_amp, k_block):
            K1 = min(K0 + k_block, n_amp)
            tmp0 = O @ (tmp_core * V[K0:K1, :, None] * O[K0:K1, None, :])
            tmp0.mul_(V)
            D2[K0:K1] = tmp0.sum(2)
            del tmp0
        del tmp_core

        # Stream disjoint H_DT tiles and finish their contributions before eviction.
        h_k_block = max(1, min(n_amp, 200_000_000 // (3 * block * n_amp * elem)))
        for U0 in range(0, n_amp, block):
            U1 = min(U0 + block, n_amp)
            H_block = H_DT[:, U0:U1, :].flatten(1)
            for K0 in range(0, n_amp, h_k_block):
                K1 = min(K0 + h_k_block, n_amp)
                tmp0 = (V[K0:K1] @ H_block).reshape(K1 - K0, U1 - U0, n_amp)
                D0[K0:K1] -= torch.einsum('KU, KUN->KN', O[K0:K1, U0:U1], tmp0) @ SR.T
                tmp1 = R @ tmp0.transpose(1, 2)
                del tmp0
                tmp1.mul_(O[K0:K1, :, None])
                tmp0 = V @ tmp1
                del tmp1
                tmp0.mul_(O[:, U0:U1])
                D2[K0:K1] -= tmp0.sum(2)
                del tmp0
            del H_block
        del SR
        if not positive:
            return D0, D1, D2, D3

        # Share each H_D tile between the two exchanges and across all K blocks.
        for M0 in range(0, n_amp, block):
            M1 = min(M0 + block, n_amp)
            H_block = H_D[:, M0:M1, :].contiguous()
            H_weighted = (H_block * R[M0:M1]).flatten(0, 1)
            for K0 in range(0, n_amp, h_k_block):
                K1 = min(K0 + h_k_block, n_amp)
                tmp0 = (S[K0:K1] @ H_block.flatten(1)).reshape(K1 - K0, M1 - M0, n_amp)
                tmp0.mul_(R[M0:M1])
                tmp1 = V[:, M0:M1] @ tmp0
                del tmp0
                tmp1.mul_(O)
                D1[K0:K1] += tmp1.sum(2)
                del tmp1
                tmp0 = (O[K0:K1] @ H_weighted.T).reshape(K1 - K0, n_amp, M1 - M0)
                tmp0.mul_(V[K0:K1, :, None])
                tmp1 = O @ tmp0
                del tmp0
                tmp1.mul_(V[:, M0:M1])
                D3[K0:K1] += tmp1.sum(2)
                del tmp1
            del H_block, H_weighted

        a_block = max(1, min(ninterp, xchunk, 200_000_000 // (block * n_amp * elem)))
        for K0 in range(0, n_amp, k_block):
            K1 = min(K0 + k_block, n_amp)
            tmp_y = O[K0:K1, :, None] * Y
            tmp_x = T @ (V[K0:K1, :, None] * X)
            tmp0 = torch.einsum('KUA, KUA->KA', tmp_x, tmp_y)
            del tmp_y
            tmp1 = (tmp0 @ eri_amp.flatten(1)).reshape(K1 - K0, n_amp, n_amp)
            del tmp0
            tmp1.mul_(R)
            tmp0 = V @ tmp1
            del tmp1
            tmp0.mul_(O)
            D1[K0:K1] -= tmp0.sum(2)
            del tmp0
            tmp_x.mul_(Y)
            for M0 in range(0, n_amp, block):
                M1 = min(M0 + block, n_amp)
                tmp2 = torch.zeros((K1 - K0, M1 - M0, n_amp), dtype = dtype2, device = device)
                for A0 in range(0, ninterp, a_block):
                    A1 = min(A0 + a_block, ninterp)
                    tmp0 = (eri_amp[A0:A1, M0:M1] * R[M0:M1]).flatten(0, 1)
                    tmp1 = (O[K0:K1] @ tmp0.T).reshape(K1 - K0, A1 - A0, M1 - M0).transpose(1, 2)
                    del tmp0
                    tmp2.baddbmm_(tmp1, tmp_x[:, :, A0:A1].transpose(1, 2))
                    del tmp1
                tmp1 = V[:, M0:M1] @ tmp2
                del tmp2
                tmp1.mul_(O)
                D3[K0:K1] -= tmp1.sum(2)
                del tmp1
            del tmp_x
        return D0, D1, D2, D3

    a_exchange_block = max(1, min(ninterp_block, 200_000_000 // (n_amp * nocc ** 2 * xo.element_size())))

    cd_exchange_block = max(1, min(ninterp_block, 200_000_000 // (n_amp ** 2 * xo.element_size())))

    def update_r2(r1, Rp, Rm, Foo_bar, Fvv_bar, has_positive_core, has_response_core):
        # O/V map weighted outer legs to unweighted internal amplitude legs.
        O, V = S_occ, S_vir
        S = O * V
        rho_A_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_A_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_B_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_B_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_C_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_C_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_F_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_F_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comB_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comB_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comD_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comD_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comF_p = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        rho_comF_m = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        # Sum Q before the dense C/common-D exchange actions: O(naux*n_amp^3+n_amp^4).
        C_cross = aux_zeros((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
        C_ij = aux_zeros((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload) if has_positive_core else None
        D_ij = aux_zeros((n_amp, n_amp, n_amp), dtype2, device, inp.cpu_offload)
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = [factor.to(dtype2) for factor in (Boo, Bov, Bvo, Bvv)]
            Boo_bar = Bov @ r1
            Bvv_bar = -r1 @ Bov
            Bvo_h = Bvv @ r1
            Bvo_p = -r1 @ Boo
            # RI transforms o/v/ob/vb carry (Q,K,M); no four-orbital tensor is formed.
            o = (xo @ Boo.transpose(1, 2)) @ xo.T
            v = (yv @ Bvv) @ yv.T
            ob = (xo @ Boo_bar.transpose(1, 2)) @ xo.T
            vb = (yv @ Bvv_bar) @ yv.T
            z = torch.einsum('Qai, Kai->QK', Bvo, phi_amp)
            h = torch.einsum('Qai, Kai->QK', Bvo_h, phi_amp)
            p = torch.einsum('Qai, Kai->QK', Bvo_p, phi_amp)
            z_cross = yv @ Bvo @ xo.T
            h_cross = yv @ Bvo_h @ xo.T
            p_cross = yv @ Bvo_p @ xo.T
            del Bvv_bar

            # A/B direct RI actions; the physical positive channel contributes half.
            tmp0 = V * o
            tmp1 = V * ob
            rho_A_p += 0.5 * ((tmp0 @ Rp @ tmp0.transpose(1, 2)) + tmp0 @ T @ tmp1.transpose(1, 2) + tmp1 @ T @ tmp0.transpose(1, 2)).sum(0)
            rho_A_m += (0.5 * (tmp0 @ T @ tmp1.transpose(1, 2) - tmp1 @ T @ tmp0.transpose(1, 2)) - tmp0 @ Rm @ tmp0.transpose(1, 2)).sum(0)
            del tmp0, tmp1
            tmp0 = O * v
            rho_B_p += 0.5 * (tmp0 @ Rp @ tmp0.transpose(1, 2)).sum(0)
            rho_B_m -= (tmp0 @ Rm @ tmp0.transpose(1, 2)).sum(0)
            del tmp0

            # C: Barred T2 response and the direct/exchanged physical R2 action.
            tmp0 = ((O * vb) @ T @ (V * o).transpose(1, 2)).sum(0)
            tmp1 = ((O * v) @ T @ (V * ob).transpose(1, 2)).sum(0)
            rho_C_p -= 0.5 * (tmp0 + tmp1)
            rho_C_m += 0.5 * (tmp0 - tmp1)
            del tmp0, tmp1
            C0p = ((o * v) @ Rp.T @ S.T).sum(0)
            C0m = ((o * v) @ Rm.T @ S.T).sum(0)
            C3p = ((v * O) @ Rp.T @ (o * V).transpose(1, 2)).sum(0)
            C3m = ((v * O) @ Rm.T @ (o * V).transpose(1, 2)).sum(0)
            rho_C_p -= 0.5 * (C0p + C3p)
            rho_C_m -= C0m + C3m
            del C0p, C0m, C3p, C3m

            # F: Hole-barred legs; common F uses the particle-barred leg separately.
            rho_F_p += 0.5 * (z.T @ h + h.T @ z - (z_cross * h_cross.transpose(1, 2) + h_cross * z_cross.transpose(1, 2)).sum(0))
            rho_F_m += 0.5 * (z.T @ h - h.T @ z)
            tmp0 = 0.5 * z.T @ p
            tmp1 = 0.5 * (z_cross * p_cross.transpose(1, 2)).sum(0)
            rho_comF_p += tmp0 - tmp1
            rho_comF_m += tmp0
            del tmp0, tmp1, z, h, p, h_cross, p_cross

            # Common B: t_ij^dc (ad|bar b c)/2.
            tmp0 = 0.5 * ((O * v) @ T @ (O * vb).transpose(1, 2)).sum(0)
            rho_comB_p += tmp0
            rho_comB_m += tmp0
            del tmp0

            # Common D: (2 t_ik^ac - t_ik^ca) J_bj (kc)/2 and R2-Bvo.
            tmp0 = xo @ Bov
            tmp1 = torch.einsum('QMa, Ma->QM', tmp0, yv)
            tmp2 = tmp0 @ yv.T
            del tmp0
            T_A = 2.0 * torch.einsum('QM, Mai->Qai', tmp1 @ T.T, phi_amp) - yv.T @ ((tmp2 * T.T) @ xo)
            R_A = torch.einsum('QM, Mai->Qai', tmp1 @ (0.5 * Rp + Rm).T, phi_amp) - 0.5 * yv.T @ ((tmp2 * Rp.T) @ xo)
            del tmp1, tmp2
            tmp0 = torch.einsum('Qai, Kai->QK', T_A, phi_amp)
            tmp1 = torch.einsum('Qai, Kai->QK', Bvo_p + Bvo_h, phi_amp)
            tmp2 = 0.5 * tmp0.T @ tmp1
            tmp3 = 0.5 * ((yv @ T_A @ xo.T) * (yv @ (Bvo_p + Bvo_h) @ xo.T).transpose(1, 2)).sum(0)
            rho_comD_p += tmp2 - tmp3
            rho_comD_m += tmp2
            del T_A, tmp0, tmp1, tmp2, tmp3
            tmp0 = torch.einsum('Qai, Kai->QK', Bvo, phi_amp)
            tmp1 = torch.einsum('Qai, Kai->QK', R_A, phi_amp)
            tmp2 = tmp0.T @ tmp1
            tmp3 = (z_cross * (yv @ R_A @ xo.T).transpose(1, 2)).sum(0)
            rho_comD_p += tmp2 - tmp3
            rho_comD_m += tmp2
            del R_A, tmp0, tmp1, tmp2, tmp3, Bvo_p, Bvo_h, z_cross
            tmp0 = -0.5 * (S @ T @ (vb * o + v * ob).transpose(1, 2)).sum(0)
            rho_comD_p += tmp0
            rho_comD_m += tmp0
            del tmp0

            # Sum Q in the occupied basis before projecting the A exchange.
            Boo_t = Boo.transpose(1, 2).flatten(1)
            Boo_bar_t = Boo_bar.transpose(1, 2).flatten(1)
            del Boo_bar
            for K0 in range(0, n_amp, a_exchange_block):
                K1 = min(K0 + a_exchange_block, n_amp)
                nblock = K1 - K0
                weighted_xo = xo.T[None, :, :] * V[K0:K1, None, :]
                o_block = o[:, K0:K1].flatten(1)
                ob_block = ob[:, K0:K1].flatten(1)
                tmp0 = ob_block.T @ Boo_t
                tmp0.addmm_(o_block.T, Boo_bar_t)
                tmp1 = torch.einsum('KNij, KjN->KiN', tmp0.view(nblock, n_amp, nocc, nocc), weighted_xo @ T)
                del tmp0, ob_block
                if has_response_core:
                    tmp0 = o_block.T @ Boo_t
                    tmp1 += torch.einsum('KNij, KjN->KiN', tmp0.view(nblock, n_amp, nocc, nocc), weighted_xo @ Rp)
                    del tmp0
                rho_A_p[K0:K1] -= 0.5 * ((xo @ tmp1) * V).sum(2)
                del tmp1, weighted_xo, o_block
            del Boo_t, Boo_bar_t

            # B and common B retain the crossed RI projections.
            for K in range(n_amp):
                if has_positive_core:
                    tmp0 = (O @ (Rp * v[:, K, :, None] * O[K, None, :])) * v
                    rho_B_p[K] -= 0.5 * tmp0.sum((0, 2))
                    del tmp0
                tmp0 = (O @ (T * v[:, K, :, None] * O[K, None, :])) * vb
                rho_comB_p[K] -= 0.5 * tmp0.sum((0, 2))
                del tmp0

            # Batch the C_cross projection over K.
            for K0 in range(0, n_amp, cd_exchange_block):
                K1 = min(K0 + cd_exchange_block, n_amp)
                o_block = o[:, K0:K1].permute(1, 2, 0)
                ob_block = ob[:, K0:K1].permute(1, 2, 0)
                v_block = v[:, K0:K1].transpose(0, 1)
                vb_block = vb[:, K0:K1].transpose(0, 1)
                tmp0 = torch.bmm(o_block, vb_block)
                tmp0.baddbmm_(ob_block, v_block).mul_(T.T)
                if has_positive_core:
                    tmp0.addcmul_(Rp, torch.bmm(o_block, v_block))
                C_cross[K0:K1] += tmp0
                del tmp0, o_block, ob_block, v_block, vb_block

            # Batch the C_ij and D_ij projections over N.
            for N0 in range(0, n_amp, cd_exchange_block):
                N1 = min(N0 + cd_exchange_block, n_amp)
                o_block = o[:, :, N0:N1].permute(2, 1, 0)
                ob_block = ob[:, :, N0:N1].permute(2, 1, 0)
                v_block = v[:, :, N0:N1].permute(2, 0, 1)
                vb_block = vb[:, :, N0:N1].permute(2, 0, 1)
                tmp0 = torch.bmm(o_block, vb_block)
                tmp0.baddbmm_(ob_block, v_block)
                D_ij[:, :, N0:N1] += tmp0.permute(1, 2, 0)
                del tmp0
                if has_positive_core:
                    tmp0 = torch.bmm(v_block.transpose(1, 2), o_block.transpose(1, 2))
                    C_ij[:, :, N0:N1] += tmp0.permute(1, 2, 0)
                    del tmp0
                del o_block, ob_block, v_block, vb_block
            del Boo, Bov, Bvo, Bvv, o, v, ob, vb

        # These dense actions occur once after all RI chunks, not once per chunk.
        for K0 in range(0, n_amp, cd_exchange_block):
            K1 = min(K0 + cd_exchange_block, n_amp)
            tmp0 = V @ C_cross[K0:K1]
            tmp0.mul_(O)
            rho_C_p[K0:K1] += 0.5 * tmp0.sum(2)
            del tmp0
            if has_positive_core:
                tmp0 = V @ (Rp * O[K0:K1, :, None])
                tmp0.mul_(C_ij[K0:K1])
                rho_C_p[K0:K1] += 0.5 * tmp0.sum(2)
                del tmp0
            tmp0 = O @ (T * V[K0:K1, :, None])
            tmp0.mul_(D_ij[K0:K1])
            rho_comD_p[K0:K1] += 0.5 * tmp0.sum(2)
            del tmp0
        del C_cross, C_ij, D_ij

        if has_response_core:
            # A: The padded ground and response cores occupy separate pair ranges.
            tmp0, tmp1 = compute_A_quadratic(Rp, T, r_pairs, g_pairs, O, V, True)
            rho_A_p[r_pairs, r_pairs] += 0.5 * (tmp0 - tmp1)
            del tmp0, tmp1
            tmp0, tmp1 = compute_A_quadratic(T, Rp, g_pairs, r_pairs, O, V, True)
            rho_A_p[r_pairs, r_pairs] += 0.5 * (tmp0 - tmp1)
            del tmp0, tmp1
            tmp0, _ = compute_A_quadratic(Rm, T, r_pairs, g_pairs, O, V, False)
            rho_A_m[r_pairs, r_pairs] -= tmp0
            del tmp0
            tmp0, _ = compute_A_quadratic(T, Rm, g_pairs, r_pairs, O, V, False)
            rho_A_m[r_pairs, r_pairs] -= tmp0
            del tmp0

            # C: (1-Pij) on the external legs is distinct from input r+ antisymmetry.
            C0, C1, C2, C3 = compute_C_quadratic(Rp, O, V, S, True)
            rho_C_p += 0.5 * (C0 - C1 - C2 + C3)
            del C0, C1, C2, C3
            C0, _, _, C3 = compute_C_quadratic(Rm, O, V, S, False)
            rho_C_m += C0 + C3
            del C0, C3
        rho_C_p = rho_C_p + rho_C_p.T
        rho_C_m = rho_C_m - rho_C_m.T

        # E: R2-Fock coupling, retaining the occupied exchange in the positive input.
        ve = yv @ Fve @ yv.T
        oe = xo @ Foe.T @ xo.T
        rho_E_p = 0.5 * (S @ Rp) @ (O * ve - V * oe).T
        rho_E_m = -(S @ Rm) @ (O * ve - V * oe).T
        for K in range(n_amp):
            tmp0 = Rp * V[K, :, None] * O[K, None, :]
            rho_E_p[K] -= 0.5 * (((O @ tmp0) * ve).sum(1) - ((oe @ tmp0) * V).sum(1))
            del tmp0
        rho_E_p = rho_E_p + rho_E_p.T
        rho_E_m = rho_E_m - rho_E_m.T
        del ve, oe

        # Common E: Explicit virtual/occupied response contractions in THC space.
        tmp0, tmp1 = compute_E_exchange(Rp)
        Fvv_response = Fvv_bar + yv.T @ (2.0 * X * (Rm.T @ XYM) + tmp0 - X * (Rp.T @ XYM)) @ hv
        Foo_response = Foo_bar + po.T @ (2.0 * Y * (Rm @ XYM) + Y * (Rp @ XYM) - tmp1).T @ xo
        del tmp0, tmp1
        ve = yv @ Fvv_response @ yv.T
        oe = xo @ Foo_response.T @ xo.T
        rho_comE_m = 0.5 * (S @ T) @ (O * ve - V * oe).T
        rho_comE_p = rho_comE_m.clone()
        for K in range(n_amp):
            tmp0 = (O @ (T * V[K, :, None] * O[K, None, :])) * ve
            tmp1 = (O @ (T * V[K, :, None] * oe[K, None, :])) * V
            rho_comE_p[K] -= 0.5 * (tmp0 - tmp1).sum(1)
            del tmp0, tmp1
        rho_comE_p = rho_comE_p + rho_comE_p.T
        rho_comE_m = rho_comE_m - rho_comE_m.T
        del ve, oe, Fvv_response, Foo_response

        if has_response_core:
            # Common D: All direct/input/external exchanges are quartic THC paths.
            D0, D1, D2, D3 = compute_D_quadratic(Rp, O, V, S, True)
            rho_comD_p += 0.5 * (D0 - D1 - D2 + D3)
            rho_comD_m += 0.5 * (D0 - D1)
            del D0, D1, D2, D3
            D0, _, D2, _ = compute_D_quadratic(Rm, O, V, S, False)
            rho_comD_p += D0 - D2
            rho_comD_m += D0
            del D0, D2
        rho_comD_p = rho_comD_p + rho_comD_p.T
        rho_comD_m = rho_comD_m - rho_comD_m.T
        rho_comB_p = rho_comB_p + rho_comB_p.T
        rho_comB_m = rho_comB_m - rho_comB_m.T
        rho_comF_p = rho_comF_p + rho_comF_p.T
        rho_comF_m = rho_comF_m - rho_comF_m.T
        rhop = rho_A_p + rho_B_p + rho_C_p + rho_E_p + rho_F_p + rho_comB_p + rho_comD_p + rho_comE_p + rho_comF_p
        rhom = rho_A_m + rho_B_m + rho_C_m + rho_E_m + rho_F_m + rho_comB_m + rho_comD_m + rho_comE_m + rho_comF_m
        return rhop, rhom

    def unpack(vector, transform = core_to_amp):
        tensor = torch.as_tensor(np.array(vector, copy = True), dtype = dtype2, device = device)
        r1 = tensor[:nov].reshape(nvir, nocc)
        rp = tensor[nov:nov + ncore2].reshape(n_core, n_core)
        rm = tensor[nov + ncore2:].reshape(n_core, n_core)
        rp = transform @ rp @ transform.T
        rm = transform @ rm @ transform.T
        return r1, 0.5 * (rp + rp.T), 0.5 * (rm - rm.T)

    def pack(r1, rp, rm):
        rp = core_to_amp.T @ rp @ core_to_amp
        rm = core_to_amp.T @ rm @ core_to_amp
        return torch.cat((r1.reshape(-1), rp.reshape(-1), rm.reshape(-1))).detach().cpu().numpy()

    S_occ = xo @ xo.T
    S_vir = yv @ yv.T
    S_pair = S_occ * S_vir

    def physical_projection(rp, rm):
        O, V, S = S_occ, S_vir, S_pair
        direct = S @ rp @ S.T
        exchange = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            tmp0 = rp[None, :, :] * V[K0:K1, :, None] * O[K0:K1, None, :]
            exchange[K0:K1] = ((O @ tmp0) * V).sum(2)
            del tmp0
        return 0.5 * (direct - exchange), S @ rm @ S.T

    def metric(vector):
        if not np.any(vector[nov:]):
            result = vector.astype(np_dtype, copy = True)
        else:
            r1, rp, rm = unpack(vector)
            gp, gm = physical_projection(rp, rm)
            result = pack(r1, gp, gm)
        if excluded is not None:
            result -= excluded.T @ (excluded @ result)
        return result

    def dot(first, second):
        return float(np.dot(first, metric(second)))

    def norm(vector):
        return np.sqrt(max(dot(vector, vector), 0.0))

    def matvec(vector):
        r1, Rp, Rm = unpack(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1 = update_r1(r1, Rp, Rm, Fov_bar, Fvo_bar)
        has_positive_core = np.any(vector[nov:nov + ncore2])
        has_response_core = has_positive_core or np.any(vector[nov + ncore2:])
        rhop, rhom = update_r2(r1, Rp, Rm, Foo_bar, Fvv_bar, has_positive_core, has_response_core)
        result = pack(rho1, 0.5 * (rhop + rhop.T), -0.5 * (rhom - rhom.T))
        if excluded is not None:
            result -= excluded.T @ (excluded @ result)
        return result

    def correction(residual, omega):
        tensor = torch.as_tensor(residual.copy(), dtype = dtype2, device = device)
        r1 = tensor[:nov].reshape(nvir, nocc)
        Rp = tensor[nov:nov + ncore2].reshape(n_core, n_core)
        Rm = tensor[nov + ncore2:].reshape(n_core, n_core)
        # The positive-channel preconditioner omits exchange; its metric and action retain it.
        dp = solve_sylvester(Rp + Rp.T, sylvester_gaps, omega)
        dm = solve_sylvester(0.5 * (Rm - Rm.T), sylvester_gaps, omega)
        denominator = Dai + omega
        floor = torch.finfo(dtype2).eps ** 0.5 * denominator.abs().amax().clamp_min(1.0)
        denominator = torch.copysign(denominator.abs().clamp_min(floor), denominator)
        return torch.cat(((r1 / denominator).reshape(-1), dp.reshape(-1), dm.reshape(-1))).detach().cpu().numpy()

    nphysical = nov + nocc * (nocc - 1) * nvir * (nvir - 1) // 4 + nov * (nov - 1) // 2
    nroot = min(inp.nroot, nphysical, nov + n_core * (n_core - 1))
    if target is not None and len(target[0]) != nroot:
        raise ValueError("CIS target count exceeds the retained excitation space")
    if nroot < 1:
        raise ValueError('Triplet calculation requires at least one root and a nonempty excitation space')
    lindep = max(100.0 * np.finfo(np_dtype).eps, 1.0e-12)

    def orthogonalize(vector, basis):
        vector = vector.copy()
        if excluded is not None:
            vector -= excluded.T @ (excluded @ vector)
        if basis:
            V = np.stack(basis, axis = 1)
            for _ in range(2):
                vector -= V @ (V.T @ metric(vector))
        length = norm(vector)
        return vector / length if np.isfinite(length) and length > lindep else None

    # ---- triplet CIS initial guesses ----
    guesses = [np.concatenate((column.astype(np_dtype, copy = False), np.zeros(2 * ncore2, dtype = np_dtype))) for column in starts]
    if not inp.flag_davidson:
        guesses = mix_cis_guesses(guesses, nroot)
    basis = []
    for guess in guesses:
        vector = orthogonalize(guess, basis)
        if vector is not None:
            basis.append(vector)
        if not inp.flag_davidson and len(basis) == nroot:
            break
    for index in np.argsort((-Dai).cpu().numpy().reshape(-1)):
        if len(basis) >= nroot:
            break
        vector = np.zeros(n_dim, dtype = np_dtype)
        vector[index] = 1.0
        vector = orthogonalize(vector, basis)
        if vector is not None:
            basis.append(vector)
    for channel in range(2):
        if len(basis) >= nroot:
            break
        for K in range(n_core):
            if len(basis) >= nroot:
                break
            for L in range(K + 1, n_core):
                vector = np.zeros(n_dim, dtype = np_dtype)
                core = vector[nov + channel * ncore2:nov + (channel + 1) * ncore2].reshape(n_core, n_core)
                core[K, L], core[L, K] = 1.0, 1.0 if channel == 0 else -1.0
                vector = orthogonalize(vector, basis)
                if vector is not None:
                    basis.append(vector)
                if len(basis) >= nroot:
                    break
    if len(basis) < nroot:
        raise RuntimeError('The retained THC triplet space has fewer independent vectors than requested roots')

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    e_convergence = inp.e_convergence
    r_convergence = inp.r_convergence

    if inp.flag_davidson:
        print("\n starting THC-CCSD triplet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"  conv: {r_convergence:9.2e}", flush = True)
        print(f" Davidson roots: {nroot} tracked, {nroot} requested", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += f" {'max_dE':^11}   {'ave_res':^10}"
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        sigma_basis = [matvec(vector) for vector in basis]
        metric_basis = [metric(vector) for vector in basis]
        max_space = max(40, 20 * nroot)
        previous_e_exc = None
        previous_matched = np.zeros(nroot, dtype = bool)
        for iteration in range(1, maxiter + 1):
            V, AV = np.stack(basis, axis = 1), np.stack(sigma_basis, axis = 1)
            GV = np.stack(metric_basis, axis = 1)
            # Remove unresolved physical directions in the small projected overlap.
            G_sub = V.T @ GV
            G_sub = 0.5 * (G_sub + G_sub.T)
            overlap_values, overlap_vectors = np.linalg.eigh(G_sub)
            overlap_cutoff = max(inp.rcond_g, 100.0 * np.finfo(np_dtype).eps) * np.max(np.abs(overlap_values))
            if overlap_values[0] < -overlap_cutoff:
                raise RuntimeError('Triplet Davidson subspace overlap has negative eigenvalues')
            retained = overlap_values > overlap_cutoff
            if np.count_nonzero(retained) < nroot:
                raise RuntimeError('Triplet Davidson subspace has too few independent physical directions')
            transform = overlap_vectors[:, retained] / np.sqrt(overlap_values[retained])[None, :]
            energies, coefficients = eig(transform.T @ (V.T @ AV) @ transform)
            cross = None if previous_e_exc is None else (np.stack(vectors) @ GV) @ transform
            singles_basis = None if target is None else V[:nov] @ transform
            e_exc, selected, matched, recovery = davidson_root_selection(
                energies, coefficients, nroot, previous_e_exc, cross,
                debug = inp.m_debug, label = "Triplet", iteration = iteration, target = target, singles_basis = singles_basis)
            ritz_weights = transform @ selected
            ritz = V @ ritz_weights
            ritz_sigma = AV @ ritz_weights
            ritz_metric = GV @ ritz_weights[:, :nroot]
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = np.all(matched & previous_matched) and max_dE < e_convergence
            vectors = [ritz[:, root].copy() for root in range(nroot)]
            residuals = [ritz_sigma[:, root] - e_exc[root] * ritz_metric[:, root] for root in range(nroot)]
            residual_norms = np.array([np.linalg.norm(residual) for residual in residuals])
            refresh_sigma = False
            cached_converged = residual_norms < r_convergence
            if np.any(cached_converged) or energy_converged or iteration == maxiter:
                for root in range(nroot):
                    residuals[root] = matvec(vectors[root]) - e_exc[root] * metric(vectors[root])
                    residual_norms[root] = np.linalg.norm(residuals[root])
                refresh_sigma = np.any(cached_converged & (residual_norms >= r_convergence))
            converged = matched & ((residual_norms < r_convergence) | energy_converged)
            print(f"{iteration:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print(f"  {max_dE:11.4e}", end = "")
            previous_e_exc = e_exc.copy()
            previous_matched = matched
            print(f"   {residual_norms.mean():10.4e}", flush = True)
            if np.all(converged) or iteration == maxiter:
                break
            corrections = []
            for root in range(nroot):
                if not converged[root]:
                    vector = orthogonalize(correction(residuals[root], e_exc[root]), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
            for mode, value in recovery:
                weight = transform @ mode
                shift = value * weight
                for right, left in ((weight.real, shift.real), (weight.imag, shift.imag)):
                    outside = AV @ right - GV @ left
                    vector = orthogonalize(correction(outside, value.real), basis + corrections)
                    if vector is not None:
                        corrections.append(vector)
            if not corrections:
                warnings.warn('Triplet Davidson subspace cannot be expanded further.', RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis = []
                for vector in ritz.T:
                    candidate = orthogonalize(vector, basis)
                    if candidate is not None:
                        basis.append(candidate)
                sigma_basis = [matvec(vector) for vector in basis]
                metric_basis = [metric(vector) for vector in basis]
                previous_corrections, corrections = corrections, []
                for vector in previous_corrections:
                    candidate = orthogonalize(vector, basis + corrections)
                    if candidate is not None:
                        corrections.append(candidate)
            for vector in corrections:
                basis.append(vector)
                sigma_basis.append(matvec(vector))
                metric_basis.append(metric(vector))
    else:
        vectors = basis
        history = [[] for _ in range(nroot)]
        errors = [[] for _ in range(nroot)]
        previous_e_exc = None
        dr_tot = np.empty(nroot)
        print("\n starting THC-CCSD triplet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        for iteration in range(1, maxiter + 1):
            if inp.flag_diis and iteration == 1:
                print("  start DIIS", flush = True)
            e_exc = np.empty(nroot, dtype = np_dtype)
            updated = []
            residual_norms = np.empty(nroot)
            for root, vector in enumerate(vectors):
                sigma = matvec(vector)
                e_exc[root] = np.dot(vector, sigma) / dot(vector, vector)
                residual_norms[root] = np.linalg.norm(sigma - e_exc[root] * metric(vector))
                if residual_norms[root] < r_convergence:
                    trial = vector
                    dr_tot[root] = 0.0
                else:
                    step = correction(sigma - e_exc[root] * metric(vector), e_exc[root])
                    trial = vector + step
                    dr_tot[root] = norm(step)
                    del step
                if inp.flag_diis and residual_norms[root] >= r_convergence:
                    history[root].append(trial.copy())
                    errors[root].append(sigma - e_exc[root] * metric(vector))
                    history[root] = history[root][-inp.diis_max_count:]
                    errors[root] = errors[root][-inp.diis_max_count:]
                    states = torch.as_tensor(np.stack(history[root]), dtype = dtype2)
                    residual_history = torch.as_tensor(np.stack(errors[root]), dtype = dtype2)
                    states, residual_history, extrapolated = diis_cal(states, residual_history, inp.diis_max_count, dtype2, torch.device('cpu'), dtype2)
                    history[root] = list(states.numpy().copy())
                    errors[root] = list(residual_history.numpy().copy())
                    trial = inp.diis_factor * trial + (1.0 - inp.diis_factor) * extrapolated.numpy()
                length = norm(trial)
                if not np.isfinite(length) or length <= lindep:
                    raise RuntimeError('Triplet fixed-point update has a zero or nonfinite physical norm')
                updated.append(trial / length)
            converged = residual_norms < r_convergence
            print("%4d" % iteration, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            max_dE = np.inf if previous_e_exc is None else np.abs(e_exc - previous_e_exc).max()
            energy_converged = max_dE < e_convergence
            if previous_e_exc is None:
                print("  " + "-".center(11), end = "")
            else:
                print("  %11.4e" % max_dE, end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_norms)), flush = True)
            previous_e_exc = e_exc.copy()
            if np.all(converged) or energy_converged or iteration == maxiter:
                break
            vectors = updated
    print(separator, flush = True)

    # Recompute every final residual independently of the subspace cache.
    for root, vector in enumerate(vectors):
        sigma = matvec(vector)
        e_exc[root] = np.dot(vector, sigma) / dot(vector, vector)
        residual = np.linalg.norm(sigma - e_exc[root] * metric(vector))
        converged[root] = residual < r_convergence or energy_converged
        if inp.flag_davidson and not matched[root]:
            converged[root] = False
    for root in range(1, nroot):
        for previous in range(root):
            if abs(e_exc[root] - e_exc[previous]) < 10.0 * r_convergence and abs(dot(vectors[root], vectors[previous])) > 1.0 - 10.0 * r_convergence:
                converged[root] = False
                warnings.warn('Triplet roots collapsed to the same state; use Davidson for distinct roots.', RuntimeWarning)
    if inp.flag_davidson:
        if np.all(converged):
            print(" THC-CCSD Davidson solver converged in", iteration, "iterations!", flush = True)
        else:
            print(" THC-CCSD Davidson solver did not converge after", iteration, "iterations!", flush = True)
    elif np.all(converged):
        print(" THC-CCSD right-hand excitation equations converged in", iteration, "iterations!", flush = True)
    else:
        print(" THC-CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    order = np.arange(nroot) if target is not None else np.argsort(e_exc, kind = 'stable')[:nroot]
    amplitudes = [unpack(vectors[root], response_to_amp) for root in order]
    print(" THC-CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)

    print("\n exci_r: ", np.array2string(e_exc[order], formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(e_exc[order] * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s" % (root + 1, converged[order[root]]), flush = True)
        print_amplitudes_t1(amplitudes[root][0], name = "R")
    if not np.all(converged):
        warnings.warn('Some triplet EE-EOM-THC-CCSD roots did not converge.', RuntimeWarning)

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_t = torch.as_tensor(e_exc[order], dtype = dtype2),
        r1_t = torch.stack([r1.cpu() for r1, _, _ in amplitudes]),
        R_KL_t = torch.stack([torch.stack((rp.cpu(), rm.cpu())) for _, rp, rm in amplitudes]),
        xo_t = xo_r.cpu(), yv_t = yv_r.cpu(),
    )
    if root_data is not None:
        state['eom_converged'] = bool(np.all(converged))
    return out


# =====================================================================
# Ground-state Lagrangian multiplier: solve the Lambda equations with the
# converged T1-transformed integrals of the ground-state calculation.
# =====================================================================

def solve_ground_state_multiplier(inp, out, state):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    compile_enabled = device.type == "cuda"
    m_print = inp.m_print

    # unpack the workspace
    mf = state['mf']
    nocc = state['nocc']
    nvir = state['nvir']
    nmo = state['nmo']
    o = state['o']
    v = state['v']
    ncore = state['ncore']
    naux = state['naux']
    n_amp = state['n_amp']
    ninterp = state['ninterp']
    ninterp_block = state['ninterp_block']
    ninterp_block_x = state['ninterp_block_x']
    C = state['C']
    Cocc = state['Cocc']
    Cvir = state['Cvir']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    epsilon = state['epsilon']
    sylvester_vectors = state['sylvester_vectors']
    sylvester_gaps = state['sylvester_gaps']
    t1 = state['t1'].to(dtype2)
    T_KL = state['T_KL']
    po = state['po']
    hv = state['hv']
    M_KL = state['M_KL']
    xo = state['xo']
    yv = state['yv']
    X = state['X']
    Y = state['Y']
    WW_amp = state['WW_amp']
    M_amp = state['M_amp']
    D_amp = state['D_amp']
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    BC_o_a = state['BC_o_a']
    BC_v_a = state['BC_v_a']
    Foo_hat = state['Foo_hat'].to(dtype2)
    Fov_hat = state['Fov_hat'].to(dtype2)
    Fvv_hat = state['Fvv_hat'].to(dtype2)
    Foo_hat_add = state['Foo_hat_add']
    Fvv_hat_add = state['Fvv_hat_add']
    xchunk = state['xchunk']

    state.clear()

    Sx = xo @ xo.T
    Sy = yv @ yv.T
    S_amp = WW_amp

    def compute_F_bar(l1):
        Fvo_bar = Fvv_hat.T @ l1 - l1 @ Foo_hat.T
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvo.to(dtype2), Bvv.to(dtype2)
            tmp_q = torch.einsum('bj, Qbj->Q', l1, Bvo)
            Fvo_bar += 2.0 * torch.einsum('Q, Qia->ai', tmp_q, Bov)
            tmp_qbi = torch.einsum('bj, Qij->Qbi', l1, Boo)
            Fvo_bar -= torch.einsum('Qbi, Qba->ai', tmp_qbi, Bvv)
            del tmp_q, tmp_qbi, Boo, Bov, Bvo, Bvv
        return Fvo_bar

    def update_l1_body(l1, L_KL, l2t2_vv, l2t2_oo, l1t2_vo, Boo, Bov, Bvo, Bvv):
        # Contribution of one Q chunk to the singles-multiplier residual
        dr1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
        # l1t2_vo
        tmp0 = torch.einsum('em, Qme->Q', l1t2_vo, Bov)
        dr1 += 2.0 * torch.einsum('Q, Qia->ai', tmp0, Bov)
        tmp1 = torch.einsum('em, Qma->Qea', l1t2_vo, Bov)
        dr1 -= torch.einsum('Qea, Qie->ai', tmp1, Bov)
        del tmp0, tmp1
        # Bvo contractions for the l2l terms (T1 same-index, T1b cross-index)
        P1 = torch.einsum('Qck, Nk->QcN', Bvo, xo)
        T1 = torch.einsum('QcN, Nc->QN', P1, yv)
        T1b = torch.einsum('QcN, Mc->QMN', P1, yv)
        del P1
        U1 = T1 @ L_KL.T
        U2 = T1 @ L_KL
        Z = L_KL[None, :, :] * T1b
        Zc = L_KL[None, :, :] * T1b.transpose(1, 2)
        del T1, T1b
        V1 = U1[:, :, None] * yv[None, :, :]
        W = Z @ yv
        del Z
        # Bvv and Boo contractions share the same Q-b-i tensor.
        qvo2 = V1.transpose(1, 2) @ xo
        qvo1 = W.transpose(1, 2) @ xo
        qvo = 2.0 * qvo2 - qvo1
        dr1 += torch.einsum('Qbi, Qba->ai', qvo, Bvv)
        dr1 -= 0.5 * torch.einsum('Qaj, Qij->ai', qvo, Boo)
        del qvo, qvo2, qvo1, V1, W
        # Boo * l2l * Bvo (tmp_qak, coeff +0.5)
        V2 = U2[:, :, None] * yv[None, :, :]
        del U1, U2
        Wc = Zc @ xo
        del Zc
        qak2 = V2.transpose(1, 2) @ xo
        qak1 = yv.T @ Wc
        qak = - 2.0 * qak2 + qak1
        dr1 += 0.5 * torch.einsum('Qak, Qik->ai', qak, Boo)
        del qak, qak2, qak1, V2, Wc
        # l2t2_vv (coeff +1, -0.5, and transposed partner)
        tmp20 = torch.einsum('be, Qbe->Q', l2t2_vv, Bvv)
        dr1 += torch.einsum('Q, Qia->ai', tmp20, Bov)
        del tmp20
        tmp21 = torch.einsum('be, Qba->Qea', l2t2_vv, Bvv)
        dr1 -= 0.5 * torch.einsum('Qea, Qie->ai', tmp21, Bov)
        del tmp21
        tmp20 = torch.einsum('eb, Qbe->Q', l2t2_vv, Bvv)
        dr1 += torch.einsum('Q, Qia->ai', tmp20, Bov)
        del tmp20
        tmp21 = torch.einsum('eb, Qba->Qea', l2t2_vv, Bvv)
        dr1 -= 0.5 * torch.einsum('Qea, Qie->ai', tmp21, Bov)
        del tmp21
        # l2t2_oo (coeff -1, +0.5, and transposed partner)
        tmp22 = torch.einsum('mj, Qmj->Q', l2t2_oo, Boo)
        dr1 -= torch.einsum('Q, Qia->ai', tmp22, Bov)
        del tmp22
        tmp23 = torch.einsum('mj, Qij->Qim', l2t2_oo, Boo)
        dr1 += 0.5 * torch.einsum('Qim, Qma->ai', tmp23, Bov)
        del tmp23
        tmp22 = torch.einsum('jm, Qmj->Q', l2t2_oo, Boo)
        dr1 -= torch.einsum('Q, Qia->ai', tmp22, Bov)
        del tmp22
        tmp23 = torch.einsum('jm, Qij->Qim', l2t2_oo, Boo)
        dr1 += 0.5 * torch.einsum('Qim, Qma->ai', tmp23, Bov)
        del tmp23
        return dr1

    compiled_l1_body = update_l1_body
    if inp.use_compile and compile_enabled and n_amp >= inp.compile_min_ninterp:
        try:
            compiled_l1_body = torch.compile(update_l1_body)
        except Exception as e:
            print(" torch.compile failed (%s); keeping update_l1_body eager" % type(e).__name__, flush = True)

    def update_l1(l1, L_KL, Fvo_bar):
        nonlocal compiled_l1_body
        tmp0 = (L_KL @ WW_amp) @ T_KL.T
        tmp2 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        tmp4 = torch.empty((n_amp, n_amp), dtype = dtype2, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            TS = T_KL[K0:K1, None, :] * Sy[None, :, :]
            W = torch.einsum('KML, NL->KMN', TS, Sx)
            del TS
            tmp1 = Sx.T[K0:K1, :, None] * L_KL[None, :, :]
            tmp2[:, K0:K1] = torch.sum(tmp1 * W, dim = 1).T
            del tmp1
            tmp3 = Sy.T[K0:K1, None, :] * L_KL[None, :, :]
            tmp4[:, K0:K1] = torch.sum(tmp3 * W, dim = 2).T
            del tmp3, W
        l2t2_vv = 2.0 * (yv.T @ (Sx * tmp0) @ yv) - (yv.T @ tmp2 @ yv)
        del tmp2
        l2t2_oo = (2.0 * (xo.T @ (Sy * tmp0) @ xo) - xo.T @ tmp4 @ xo).T
        del tmp0, tmp4
        tmp5 = xo @ l1.T
        tmp6 = torch.sum(yv * tmp5, dim = 1)
        del tmp5
        tmp7 = (yv * (tmp6 @ T_KL)[:, None]).T @ xo
        tmp8 = xo @ (yv @ l1).T
        l1t2_vo = 2.0 * tmp7 - yv.T @ ((T_KL * tmp8) @ xo)
        del tmp6, tmp7, tmp8

        rhs1 = Fov_hat.T + Fvo_bar
        rhs1 += Fvv_hat_add.T @ l1
        rhs1 -= l1 @ Foo_hat_add.T
        rhs1 -= l2t2_vv @ Fov_hat.T
        rhs1 -= Fov_hat.T @ l2t2_oo

        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvo.to(dtype2), Bvv.to(dtype2)
            try:
                dr1 = compiled_l1_body(l1, L_KL, l2t2_vv, l2t2_oo, l1t2_vo, Boo, Bov, Bvo, Bvv)
            except Exception as e:
                if compiled_l1_body is update_l1_body:
                    raise
                print(" torch.compile failed (%s); switching update_l1_body to eager" % type(e).__name__, flush = True)
                compiled_l1_body = update_l1_body
                dr1 = compiled_l1_body(l1, L_KL, l2t2_vv, l2t2_oo, l1t2_vo, Boo, Bov, Bvo, Bvv)
            rhs1 += dr1
            del dr1
            del Boo, Bov, Bvo, Bvv

        # ---- pass 2 (merged): aecf / tmp_abcn / tmp_bj / tmp_akem / pass2b share RI-CP intermediates ----
        A_static = WW_amp @ T_KL
        A_left = L_KL @ A_static
        A_right = L_KL.T @ A_static
        del A_static
        for s0, e0, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvv.to(dtype2)
            B_vv_yv = yv @ Bvv
            B_vv = B_vv_yv @ yv.T
            B_ov_yv = Bov @ yv.T
            B_ov_xo = xo @ Bov
            tmpB = xo @ Boo
            B_oo_xo = tmpB @ xo.T
            del tmpB
            B_ov_yv_xo = torch.einsum('Qe, rQe->rQ', yv, B_ov_xo)
            C1q = B_ov_xo @ yv.T
            Boo_xo = Boo @ xo.T

            # aecf: rhs1 += T1 - 2*T2
            T2 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                A1s = Sx[None, N0:N1, :] * B_vv[:, N0:N1, :]
                D = torch.einsum('PQ, rNQ->rPN', T_KL, A1s)
                del A1s
                for M0 in range(0, n_amp, ninterp_block_x):
                    M1 = min(M0 + ninterp_block_x, n_amp)
                    B2r = torch.einsum('MN, rPN->rMP', L_KL[M0:M1, N0:N1], D)
                    G = Sx[None, M0:M1, :] * B2r
                    del B2r
                    X = torch.einsum('rMP, riP->rMi', G, B_ov_yv)
                    del G
                    T2 += torch.einsum('Ma, rMi->ai', yv[M0:M1], X)
                    del X
                del D
            # Exact crossed aecf term; O(naux * n_amp**3 * nvir).
            T1 = torch.zeros((nvir, nocc), dtype = dtype2, device = device)
            for M0 in range(0, n_amp, ninterp_block_x):
                M1 = min(M0 + ninterp_block_x, n_amp)
                C1 = L_KL[M0:M1, :, None] * yv[None, :, :]
                C2 = torch.einsum('MNa, NQ->MQa', C1, Sx)
                del C1
                C3 = B_vv[:, M0:M1, :, None] * C2[None, :, :, :]
                C4 = torch.einsum('rMQa, PQ->rMPa', C3, T_KL)
                del C3
                C5 = torch.einsum('rMPa, MP->rPa', C4, Sx[M0:M1])
                del C4
                T1 += torch.einsum('rPa, riP->ai', C5, B_ov_yv)
                del C5
                del C2
            rhs1 += T1 - 2.0 * T2
            del T1, T2

            # tmp_abcn: rhs1 += 2*G1 - A3
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                SB = Sy[None, N0:N1, :] * B_oo_xo.transpose(1, 2)[:, N0:N1, :]
                D1 = torch.einsum('PQ, rNQ->rPN', T_KL, SB)
                del SB
                for M0 in range(0, n_amp, ninterp_block_x):
                    M1 = min(M0 + ninterp_block_x, n_amp)
                    E1 = torch.einsum('MN, rPN->rMP', L_KL[M0:M1, N0:N1], D1)
                    F1 = Sy[None, M0:M1, :] * E1
                    del E1
                    G1 = torch.einsum('rMP, rPa->rMa', F1, B_ov_xo)
                    del F1
                    rhs1 += 2.0 * torch.einsum('rMa, Mi->ai', G1, xo[M0:M1])
                    del G1
                del D1
            # Exact crossed abcn term; O(naux * n_amp**3 * nocc).
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                C1 = L_KL[:, N0:N1, None] * xo[:, None, :]
                C2 = torch.einsum('MNi, MQ->NQi', C1, Sy)
                del C1
                C3 = B_oo_xo[:, :, N0:N1].transpose(1, 2)[:, :, :, None] * C2[None, :, :, :]
                C4 = torch.einsum('rNQi, PQ->rNPi', C3, T_KL)
                del C3
                C5 = torch.einsum('rNPi, NP->rPi', C4, Sy[N0:N1])
                del C4
                rhs1 -= torch.einsum('rPi, rPa->ai', C5, B_ov_xo)
                del C5
                del C2

            # tmp_bj_c/ic_c: rhs1 += 4*B3 - 2*A5
            B2r = B_ov_yv_xo @ A_left.T
            B3 = B2r[:, :, None] * B_vv_yv
            del B2r
            rhs1 += 4.0 * torch.einsum('rMa, Mi->ai', B3, xo)
            del B3
            T_C1 = B_ov_yv_xo @ T_KL.T
            tmpA = T_C1[:, None, :] * Sy[None, :, :]
            del T_C1
            A4 = tmpA @ Sx.T
            del tmpA
            L_A4 = L_KL[None, :, :] * A4
            del A4
            A5 = L_A4 @ B_vv_yv
            del L_A4
            rhs1 -= 2.0 * torch.einsum('rMa, Mi->ai', A5, xo)
            del A5

            # tmp_bj_m/ic_m: rhs1 += T4b - 2*T4a
            T_C1 = T_KL[None, :, :] * C1q.transpose(1, 2)
            A2b = torch.einsum('MQ, rPQ->rMP', Sy, T_C1)
            B3_tmp = torch.einsum('NP,rNP->rN', Sx, A2b)
            for M0 in range(0, n_amp, ninterp_block_x):
                M1 = min(M0 + ninterp_block_x, n_amp)
                B3 = B3_tmp @ L_KL[M0:M1].T
                B3a = B3[:, :, None] * B_vv_yv[:, M0:M1]
                del B3
                rhs1 -= 2.0 * torch.einsum('rMa, Mi->ai', B3a, xo[M0:M1])
                del B3a
                A3b = torch.zeros((e0 - s0, M1 - M0, nvir), dtype = dtype2, device = device)
                for N0 in range(0, n_amp, ninterp_block):
                    N1 = min(N0 + ninterp_block, n_amp)
                    B1S = B_vv_yv[:, N0:N1, None, :] * Sx[None, N0:N1, :, None]
                    A1b = torch.einsum('MN, rNPa->rMPa', L_KL[M0:M1, N0:N1], B1S)
                    del B1S
                    A3b += torch.einsum('rMPa, rMP->rMa', A1b, A2b[:, M0:M1])
                    del A1b
                rhs1 += torch.einsum('rMa, Mi->ai', A3b, xo[M0:M1])
                del A3b
            del T_C1, A2b, B3_tmp

            # tmp_akem P1..P8
            T_Y = B_ov_yv_xo @ T_KL.T
            tmpA = T_Y[:, None, :] * Sx[None, :, :]
            del T_Y
            A2 = tmpA @ Sy.T
            del tmpA
            L_A2 = L_KL[None, :, :] * A2
            del A2
            A3 = L_A2 @ Boo_xo.transpose(1, 2)
            del L_A2
            rhs1 += 2.0 * torch.einsum('rMi, Ma->ai', A3, yv)
            del A3
            A3 = B_ov_yv_xo @ A_right.T
            A3y = A3[:, :, None] * yv[None, :, :]
            del A3
            rhs1 -= 4.0 * torch.einsum('rNa, riN->ai', A3y, Boo_xo)
            del A3y
            T_C1 = T_KL[None, :, :] * C1q.transpose(1, 2)
            A1 = torch.einsum('NQ, rPQ->rNP', Sy, T_C1)
            del T_C1
            A2 = (A1 @ Sx.T).transpose(1, 2)
            del A1
            L_A2 = L_KL[None, :, :] * A2
            del A2
            A3 = L_A2 @ Boo_xo.transpose(1, 2)
            del L_A2
            rhs1 -= torch.einsum('rMi, Ma->ai', A3, yv)
            del A3
            T_C1 = T_KL[None, :, :] * C1q.transpose(1, 2)
            A1 = torch.einsum('MQ, rPQ->rMP', Sy, T_C1)
            del T_C1
            A2 = (A1 * Sx[None]).sum(2)
            del A1
            A2L = A2 @ L_KL
            del A2
            A3 = A2L[:, None, :] * Boo_xo
            del A2L
            rhs1 += 2.0 * torch.einsum('riN, Na->ai', A3, yv)
            del A3
            A1 = torch.einsum('rQN, riQ->NiQ', B_oo_xo, B_ov_yv)
            A5 = torch.zeros((n_amp, nocc), dtype = dtype2, device = device)
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                A2 = A1[N0:N1] @ T_KL.T
                tmpA = Sy[N0:N1, None, :] * Sx[None, :, :]
                A4 = torch.einsum('NMP, NiP->MNi', tmpA, A2)
                A5 += torch.einsum('MN, MNi->Mi', L_KL[:, N0:N1], A4)
                del A2, tmpA, A4
            del A1
            rhs1 -= yv.T @ A5
            del A5
            A2_yv = A_right[:, :, None] * yv[:, None, :]
            A3 = torch.einsum('NQa, rQN->rQa', A2_yv, B_oo_xo)
            del A2_yv
            rhs1 += 2.0 * torch.einsum('rQa, riQ->ai', A3, B_ov_yv)
            del A3
            S_B2 = Sy.T[None, :, :] * B_oo_xo
            A1 = T_KL @ S_B2
            del S_B2
            A4 = torch.zeros((n_amp, nocc), dtype = dtype2, device = device)
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                A2 = torch.einsum('rPN, riP->NPi', A1[:, :, N0:N1], B_ov_yv)
                A3 = torch.einsum('MP, NPi->MNi', Sx, A2)
                A4 += torch.einsum('MN, MNi->Mi', L_KL[:, N0:N1], A3)
                del A2, A3
            del A1
            rhs1 += 2.0 * yv.T @ A4
            del A4
            for N0 in range(0, n_amp, ninterp_block_x):
                N1 = min(N0 + ninterp_block_x, n_amp)
                A4 = torch.zeros((N1 - N0, nocc), dtype = dtype2, device = device)
                for P0 in range(0, n_amp, ninterp_block_x):
                    P1 = min(P0 + ninterp_block_x, n_amp)
                    A_q = torch.einsum('MQ, PQ, rQN->rNMP', Sy, T_KL[P0:P1], B_oo_xo[:, :, N0:N1])
                    A3 = torch.einsum('MN, MP, rNMP->rNP', L_KL[:, N0:N1], Sx[:, P0:P1], A_q)
                    A4 += torch.einsum('rNP, riP->Ni', A3, B_ov_yv[:, :, P0:P1])
                    del A_q, A3
                rhs1 -= yv[N0:N1].T @ A4
                del A4

            # pass2b
            A3 = A_left[None, :, :] * B_vv
            A4 = A3 @ B_ov_xo
            del A3
            rhs1 -= 2.0 * torch.einsum('rMa, Mi->ai', A4, xo)
            del A4
            A3 = torch.zeros((e0 - s0, n_amp, nvir), dtype = dtype2, device = device)
            for M0 in range(0, n_amp, ninterp_block_x):
                M1 = min(M0 + ninterp_block_x, n_amp)
                A2 = torch.zeros((e0 - s0, M1 - M0, n_amp), dtype = dtype2, device = device)
                for N0 in range(0, n_amp, ninterp_block_x):
                    N1 = min(N0 + ninterp_block_x, n_amp)
                    A_static = Sx.T[:, N0:N1, None] * T_KL[:, None, :]
                    A_pass = torch.einsum('MP, PNQ->MNQ', Sy[M0:M1], A_static)
                    del A_static
                    A_pass *= L_KL[M0:M1, N0:N1, None]
                    A2 += torch.einsum('MNQ, rNQ->rMQ', A_pass, B_vv[:, N0:N1, :])
                    del A_pass
                A3[:, M0:M1] = A2 @ B_ov_xo
                del A2
            rhs1 += torch.einsum('rMa, Mi->ai', A3, xo)
            del A3
            tmpA = Sx[None, :, :] * B_vv
            A1 = tmpA @ T_KL
            del tmpA
            A2 = L_KL @ A1
            del A1
            tmpB = Sy[None, :, :] * A2
            del A2
            A3 = tmpB @ B_ov_xo
            del tmpB
            rhs1 -= 2.0 * torch.einsum('rMa, Mi->ai', A3, xo)
            del A3
            for M0 in range(0, n_amp, ninterp_block_x):
                M1 = min(M0 + ninterp_block_x, n_amp)
                tmpA = Sx[None, None, :, :] * B_vv[:, M0:M1, None, :]
                A1 = torch.einsum('PQ, rMNP->rMNQ', T_KL, tmpA)
                del tmpA
                tmpB = A1 * Sy[None, None, :, :]
                del A1
                A2 = torch.einsum('rMNQ, rQa->rMNa', tmpB, B_ov_xo)
                del tmpB
                L_A2 = L_KL[None, M0:M1, :, None] * A2
                del A2
                rhs1 += torch.einsum('rMNa, Mi->ai', L_A2, xo[M0:M1])
                del L_A2
            del B_vv, B_ov_yv, B_ov_xo, B_oo_xo, B_vv_yv, B_ov_yv_xo, C1q, Boo_xo

            del Boo, Bov, Bvv

        del A_left, A_right
        dl1 = rhs1 / Dai
        return l1 + dl1, l2t2_vv, l2t2_oo, l1t2_vo

    def qchunk_body(Boo, Bvv, L_KL):
        tmp_o = xo @ Boo.transpose(1, 2)
        tmp_o = xo @ tmp_o.transpose(1, 2)
        tmp_v = yv @ Bvv
        tmp_v = yv @ tmp_v.transpose(1, 2)
        tmp_ov = tmp_o * tmp_v
        tmp_o *= Sy[None, :, :]
        tmp_v *= Sx[None, :, :]
        dA = torch.sum((tmp_o @ L_KL) @ tmp_o.transpose(1, 2), dim = 0)
        dB = torch.sum((tmp_v @ L_KL) @ tmp_v.transpose(1, 2), dim = 0)
        dC = -2.0 * torch.sum((tmp_v @ L_KL) @ tmp_o.transpose(1, 2), dim = 0)
        dC -= 2.0 * (Sx * Sy) @ L_KL @ torch.sum(tmp_ov, dim = 0).T
        del tmp_o, tmp_v, tmp_ov
        return dA, dB, dC

    compiled_qchunk = qchunk_body
    if inp.use_compile and compile_enabled and n_amp >= inp.compile_min_ninterp:
        try:
            compiled_qchunk = torch.compile(qchunk_body)
        except Exception as e:
            print(" torch.compile failed (%s); keeping qchunk_body eager" % type(e).__name__, flush = True)

    def update_l2(l1, L_KL, l2t2_vv, l2t2_oo):
        nonlocal compiled_qchunk
        rhs2 = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        q_l1 = torch.sum((yv @ l1) * xo, dim = 1)
        q_fov = torch.sum((xo @ Fov_hat) * yv, dim = 1)
        l1_fov = q_l1[:, None] * q_fov[None, :]
        rhs2 += (l1_fov + l1_fov.T)
        del q_l1, q_fov, l1_fov
        for s0, e0, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, xchunk):
            Boo, Bov, Bvo, Bvv = Boo.to(dtype2), Bov.to(dtype2), Bvo.to(dtype2), Bvv.to(dtype2)
            source = torch.einsum('Qia, Aa->QAi', Bov, yv)
            source = torch.sum(source * xo[None, :, :], dim = 2)
            rhs2 += (source.T @ source)
            ring_vo = torch.einsum('ci, Qca->Qai', l1, Bvv)
            ring_vo -= torch.einsum('ak, Qik->Qai', l1, Boo)
            ring_vo -= torch.einsum('ae, Qie->Qai', l2t2_vv, Bov)
            ring_vo -= torch.einsum('mi, Qma->Qai', l2t2_oo, Bov)
            ring_proj = torch.einsum('Qai, Aa->QAi', ring_vo, yv)
            ring_proj = torch.sum(ring_proj * xo[None, :, :], dim = 2)
            ring_term = ring_proj.T @ source
            rhs2 += (ring_term + ring_term.T)
            del ring_vo, ring_proj, ring_term
            l2_bvo = torch.einsum('Qai, Ma->QMi', Bvo, yv)
            l2_diag = torch.sum(l2_bvo * xo[None, :, :], dim = 2)
            l2_proj = 2.0 * (l2_diag @ L_KL @ WW_amp)
            l2_cross = l2_bvo @ xo.T
            l2_cross = (l2_cross * L_KL[None, :, :]) @ Sy.T
            l2_proj -= torch.sum(l2_cross * Sx.T[None, :, :], dim = 1)
            l2_term = l2_proj.T @ source
            rhs2 += (l2_term + l2_term.T)
            del l2_bvo, l2_diag, l2_cross, l2_proj, l2_term, source, Boo, Bov, Bvo, Bvv
        tmp_R = torch.zeros((n_amp, n_amp), dtype = dtype2, device = device)
        # Fock terms use the original Lambda index orientation.
        tmp_v = Sx * (yv @ (Fvv_hat + Fvv_hat_add).T @ yv.T)
        tmp_o = Sy * (xo @ (Foo_hat + Foo_hat_add) @ xo.T)
        tmp_R += 2.0 * ((tmp_v - tmp_o) @ L_KL @ WW_amp)
        del tmp_v, tmp_o
        # RI ladders
        for _, _, Boo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_vv), naux, xchunk):
            Boo, Bvv = Boo.to(dtype2), Bvv.to(dtype2)
            try:
                dA, dB, dC = compiled_qchunk(Boo, Bvv, L_KL)
            except Exception as e:
                if compiled_qchunk is qchunk_body:
                    raise
                print(" torch.compile failed (%s); switching qchunk_body to eager" % type(e).__name__, flush = True)
                compiled_qchunk = qchunk_body
                dA, dB, dC = compiled_qchunk(Boo, Bvv, L_KL)
            tmp_R += dA + dB + dC
            del dA, dB, dC, Boo, Bvv
        U = xo @ po.T
        V = yv @ hv.T
        # Direct Lambda diagrams; each contraction has at most four indices.
        UV = U * V
        LS = L_KL[:, :, None] * Sx[None, :, :]
        tx = T_KL[:, :, None] * X[None, :, :]
        z = tx * Y[:, None, :]
        direct = T_KL @ (X * Y)
        cross = torch.einsum('NP, PQR->NQR', Sx, z)
        cross = torch.sum(cross * Sy[:, :, None], dim = 1)
        h = 2.0 * (WW_amp @ direct) - cross
        result = 2.0 * WW_amp @ L_KL @ h @ M_KL @ UV.T
        del cross, h
        ld = torch.einsum('MNP, AN->AMP', LS, Sy)
        ld *= Sx[:, :, None]
        ld = torch.sum(ld * Sy[None, :, :], dim = 1)
        result -= 2.0 * ld @ direct @ M_KL @ UV.T
        zy = torch.einsum('PQR, MQ->MPR', z, Sy)
        lz = torch.einsum('MNP, MPR->MNR', LS, zy)
        lz = torch.einsum('MNR, AN->AMR', lz, Sy)
        lz = torch.sum(lz * Sx[:, :, None], dim = 1)
        result += lz @ M_KL @ UV.T
        del direct, z, zy, lz

        # Exchange integral orientations in the four ring partners.
        ty = torch.einsum('PQS, MQ->MPS', tx, Sy)
        ring_a = ld @ T_KL
        ring_c = WW_amp @ L_KL
        ring_b = ring_c @ WW_amp @ T_KL
        for B0 in range(0, n_amp, ninterp_block):
            B1 = min(B0 + ninterp_block, n_amp)
            by = M_KL[None, :, :] * V[B0:B1, None, :]
            bu = by * U[B0:B1, :, None]
            bx = torch.einsum('BRS, QS->BQR', bu, X)
            bx = torch.sum(bx * Y[None, :, :], dim = 2)
            result[:, B0:B1] += ring_a @ bx.T
            result[:, B0:B1] -= 2.0 * ring_b @ bx.T
            del by, bu, bx
            byu = M_KL[None, :, :] * U[B0:B1, :, None]
            fy = torch.einsum('BRS, PR->BPS', byu, Y)
            del byu
            ex = torch.einsum('PQS, BPS->BPQ', tx, fy * V[B0:B1, None, :])
            ex = torch.einsum('BPQ, NP->BNQ', ex, Sx)
            ex = torch.sum(ex * Sy[None, :, :], dim = 2)
            result[:, B0:B1] += ring_c @ ex.T
            del ex
            ld_b = torch.einsum('MNP, BN->BMP', LS, Sy[B0:B1])
            for b in range(B0, B1):
                tmp = torch.sum(ld_b[b - B0, :, :, None] * ty * fy[b - B0, None, :, :], dim = 1)
                result[:, b] += torch.sum((tmp @ V.T).T * Sx, dim = 1)
                del tmp
            del ld_b, fy
        del ld, ty, tx, LS, ring_a, ring_b, ring_c

        # Two amplitude ladders with occupied or virtual output legs.
        tx = T_KL[:, :, None] * X[:, None, :]
        ty = torch.einsum('PQR, MP->MQR', tx, Sy)
        del tx
        for B0 in range(0, n_amp, ninterp_block_x):
            B1 = min(B0 + ninterp_block_x, n_amp)
            by = M_KL[None, :, :] * V[B0:B1, None, :]
            bx = torch.einsum('BRS, QS->BQR', by, X)
            del by
            ln = L_KL[None, :, :] * Sx[B0:B1, None, :]
            ln = ln @ Sy
            for b in range(B0, B1):
                tmp = torch.sum(ln[b - B0, :, :, None] * ty * bx[b - B0, None, :, :], dim = 1)
                result[:, b] += 0.25 * torch.sum((tmp @ V.T).T * Sx, dim = 1)
                del tmp
            del ln, bx
        del ty
        ty = torch.einsum('PQR, MQ->MPR', T_KL[:, :, None] * X[None, :, :], Sy)
        for B0 in range(0, n_amp, ninterp_block_x):
            B1 = min(B0 + ninterp_block_x, n_amp)
            by = M_KL[None, :, :] * V[B0:B1, None, :]
            bx = torch.einsum('BRS, QS->BQR', by, X)
            del by
            ln = L_KL[None, :, :] * Sx[B0:B1, None, :]
            ln = ln @ Sy
            for b in range(B0, B1):
                tmp = torch.sum(ln[b - B0, :, :, None] * ty * bx[b - B0, None, :, :], dim = 1)
                result[:, b] += 0.25 * torch.sum((tmp @ V.T).T * Sx, dim = 1)
                del tmp
            del ln, bx
        del ty
        ty = torch.einsum('PQR, MP->MQR', T_KL[:, :, None] * Y[:, None, :], Sx)
        lx_base = L_KL[:, :, None] * Sx[None, :, :]
        for B0 in range(0, n_amp, ninterp_block_x):
            B1 = min(B0 + ninterp_block_x, n_amp)
            lx = torch.einsum('MNQ, BN->BMQ', lx_base, Sy[B0:B1])
            bv = M_KL[None, :, :] * U[B0:B1, None, :]
            bv = torch.einsum('BRS, QS->BQR', bv, Y)
            for b in range(B0, B1):
                tmp = torch.sum(lx[b - B0, :, :, None] * ty * bv[b - B0, None, :, :], dim = 1)
                result[:, b] += 0.5 * torch.sum((tmp @ U.T).T * Sy, dim = 1)
                del tmp
            del lx, bv
        del ty, lx_base
        tmp_R += 2.0 * result
        del U, V, result

        rhs2 += tmp_R
        del tmp_R
        rhs = sylvester_vectors.T @ (0.5 * (rhs2 + rhs2.T)) @ sylvester_vectors
        dL = sylvester_vectors @ solve_sylvester(rhs, sylvester_gaps) @ sylvester_vectors.T
        return L_KL + dL

    # ---- Lambda iterations ----
    t_ = time.time()

    l1 = t1.clone()
    L_KL = T_KL.clone()

    n_dim = nvir * nocc + n_amp * n_amp
    l_all = torch.empty((0, n_dim), dtype = dtype2, device = device)
    e_all = torch.empty((0, n_dim), dtype = dtype2, device = device)

    converged = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting Lambda iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    print(f" ninterp: {ninterp:4d}  ", f"naux: {naux:9d}", flush = True)
    title = "  iter     dl1          dl2   "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    # optional short profiler window for locating expensive CUDA operators
    profile_enabled = os.environ.get("THC_PROFILE", "0") == "1"
    profile_start = int(os.environ.get("THC_PROFILE_START", "2"))
    profile_steps = int(os.environ.get("THC_PROFILE_STEPS", "2"))
    profile_ctx = None
    profile = None
    if profile_enabled and device.type == "cuda":
        try:
            profile_ctx = torch.profiler.profile(
                activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes = True,
                with_stack = True,
                profile_memory = False,
            )
        except Exception as e:
            print(" [profiler unavailable: %s]" % e, flush = True)

    for i in range(1, maxiter + 1):
        if profile_ctx is not None and i == profile_start:
            profile = profile_ctx.__enter__()
        diis_active = flag_diis and i >= 4
        l1_old = l1.clone()
        L_KL_old = L_KL.clone()
        Fvo_bar = compute_F_bar(l1)

        # update l1 and cache the l2-t2 contractions for update_l2
        l1_new, l2t2_vv, l2t2_oo, l1t2_vo = update_l1(l1, L_KL, Fvo_bar)
        dl1 = torch.sqrt(torch.mean(((l1_new - l1_old).to(dtype2)) ** 2))

        # update l2
        L_KL_new = update_l2(l1, L_KL, l2t2_vv, l2t2_oo)
        dL = L_KL_new - L_KL_old
        dl2_sq = torch.sum(dL * (S_amp @ dL @ S_amp.T)) / (nocc * nvir) ** 2
        dl2 = torch.sqrt(torch.clamp(dl2_sq, min = 0.0))
        del Fvo_bar, dL
        l1 = l1_new
        L_KL = L_KL_new
        del l1_new, L_KL_new

        if not torch.isfinite(l1).all() or not torch.isfinite(L_KL).all() or not torch.isfinite(dl2):
            raise FloatingPointError("Non-finite multipliers at Lambda iteration %d" % i)
        if diis_active:
            if i == 4:
                print("  start joint l1/L_KL DIIS", flush = True)
            l_add = torch.cat((l1.reshape(-1).to(dtype2), L_KL.reshape(-1)))
            e_add = torch.cat(((l1 - l1_old).reshape(-1).to(dtype2), (L_KL - L_KL_old).reshape(-1)))
            l_all = torch.cat((l_all, l_add[None]), dim = 0)
            e_all = torch.cat((e_all, e_add[None]), dim = 0)
            l_all, e_all, l_new = diis_cal(l_all, e_all, diis_max_count, dtype2, device, dtype2)
            l1 = (diis_factor * l1 + (1.0 - diis_factor) * l_new[:nvir * nocc].reshape(nvir, nocc)).to(dtype2)
            L_KL = diis_factor * L_KL + (1.0 - diis_factor) * l_new[nvir * nocc:].reshape(n_amp, n_amp)
            del l_add, e_add, l_new
        del l1_old, L_KL_old

        print("%4d  %12.4e %12.4e" % (i, dl1.item(), dl2.item()), flush = True)
        if dl1 < r_convergence and dl2 < r_convergence:
            converged = True
            break

        if profile is not None and i >= profile_start + profile_steps - 1:
            profile.step()
            profile_ctx.__exit__(None, None, None)
            profile = None
            print("\n [profiler] CUDA operations for iterations %d-%d:" %
                  (profile_start, i), flush = True)
            events = profile_ctx
            try:
                print(events.key_averages(group_by_stack_n = 5).table(
                    sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
            except Exception as e:
                print(" [profiler report unavailable: %s]" % e, flush = True)

    if profile is not None:
        profile_ctx.__exit__(None, None, None)
        print("\n [profiler] CUDA operations:" , flush = True)
        try:
            print(profile_ctx.key_averages(group_by_stack_n = 5).table(
                sort_by = "self_cuda_time_total", row_limit = 30), flush = True)
        except Exception as e:
            print(" [profiler report unavailable: %s]" % e, flush = True)

    print(separator, flush = True)
    del l_all, e_all

    if converged:
        print(" Lambda equations converged in", i, "iterations!", flush = True)
    else:
        print(" Lambda equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" Lambda equation time:      ", f"{time.time() - t_:.6f}", "s", flush = True)

    # Refresh shared Lambda contractions after the final DIIS extrapolation.
    Fvo_bar = compute_F_bar(l1)
    _, l2t2_vv, l2t2_oo, l1t2_vo = update_l1(l1, L_KL, Fvo_bar)
    del Fvo_bar

    print("", flush = True)
    print_amplitudes_t1(l1, name = "L")
    if m_print:
        print("\n l1:\n", l1.cpu().numpy(), flush = True)

    # ---- outputs (dataclass) ----
    out = replace(out,
        l1 = l1,
        L_KL = L_KL,
    )
    # ---- workspace for the gradient solver ----
    state = dict(
        mf = mf, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore, naux = naux,
        C = C, Cocc = Cocc, Cvir = Cvir, Dai = Dai, epsilon = epsilon, eo = eo,
        t1 = t1, T_KL = T_KL, L_KL = L_KL, L_xo = xo, yv = yv,
        BC_o_a = BC_o_a, BC_v_a = BC_v_a,
        l1 = l1, l2t2_vv = l2t2_vv, l2t2_oo = l2t2_oo, l1t2_vo = l1t2_vo,
        M_amp = M_amp, D_amp = D_amp,
    )
    return out, state


# =====================================================================
# Z-vector equation and gradient solution
# =====================================================================

def solve_ground_state_grad(inp, out, state):
    dtype = inp.dtype2
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print

    mf = state['mf']
    nocc = state['nocc']
    nvir = state['nvir']
    nmo = state['nmo']
    o = state['o']
    v = state['v']
    ncore = state['ncore']
    naux = state['naux']
    C = state['C'].to(dtype)
    Cocc = state['Cocc'].to(dtype)
    Cvir = state['Cvir'].to(dtype)
    Dai = state['Dai']
    eo = state['eo']
    epsilon = state['epsilon']
    t1 = state['t1'].to(dtype)
    l1 = state['l1'].to(dtype)
    T_KL = state['T_KL']
    L_KL = state['L_KL']
    xo = state['L_xo']
    yv = state['yv']
    BC_o_a = state['BC_o_a']
    BC_v_a = state['BC_v_a']
    l2t2_vv = state['l2t2_vv']
    l2t2_oo = state['l2t2_oo']
    l1t2_vo = state['l1t2_vo']

    state.clear()

    mol = mf.mol
    if ncore:
        raise NotImplementedError("The gradient requires all occupied orbitals correlated; set auto_frozen_core = False")
    if mol.spin != 0 or not np.all(np.isin(mf.mo_occ, [0, 2])):
        raise ValueError("Gradient requires a closed-shell RHF reference")
    norb = mol.nao_nr()

    aux_block = inp.aux_block

    n_amp = T_KL.size(0)
    ninterp_block = inp.ninterp_block

    B_Q_oo = torch.empty((naux, nocc, nocc), dtype = dtype, device = device)
    B_Q_ov = torch.empty((naux, nocc, nvir), dtype = dtype, device = device)
    B_Q_vo = torch.empty((naux, nvir, nocc), dtype = dtype, device = device)
    B_Q_vv = torch.empty((naux, nvir, nvir), dtype = dtype, device = device)
    B_Q_ab = torch.empty((naux, norb, norb), dtype = dtype, device = device)
    C_inv = torch.linalg.inv(C)
    for Q0 in range(0, naux, aux_block):
        Q1 = min(Q0 + aux_block, naux)
        BC_o = BC_o_a[Q0:Q1].to(dtype)
        BC_v = BC_v_a[Q0:Q1].to(dtype)
        Boo = BC_o @ Cocc
        Bvo = Cvir.T @ BC_o.transpose(1, 2)
        Bvv = Cvir.T @ BC_v
        Bov = Bvo.transpose(1, 2)
        B_Q_oo[Q0:Q1], B_Q_ov[Q0:Q1] = Boo, Bov
        B_Q_vo[Q0:Q1], B_Q_vv[Q0:Q1] = Bvo, Bvv
        Bmo = torch.zeros((Q1 - Q0, nmo, nmo), dtype = dtype, device = device)
        Bmo[:, o, o], Bmo[:, o, v] = Boo, Bov
        Bmo[:, v, o], Bmo[:, v, v] = Bvo, Bvv
        B_Q_ab[Q0:Q1] = C_inv.T @ Bmo @ C_inv
        del BC_o, BC_v, Boo, Bvo, Bvv, Bov, Bmo
    del C_inv
    if device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()

    def assemble_bq(Boo, Bov, Bvo, Bvv):
        # MO-basis RI factors for one auxiliary block
        tmp_B = torch.zeros((Boo.size(0), nmo, nmo), dtype = dtype, device = device)
        tmp_B[:, o, o] = Boo
        tmp_B[:, o, v] = Bov
        tmp_B[:, v, o] = Bvo
        tmp_B[:, v, v] = Bvv
        return tmp_B

    def make_gradient_rdm(t1, T_KL, l1, L_KL, l2t2_vv, l2t2_oo):
        # D_Q[Q,p,q] = sum_{rs} B_Q[r,s] dm2[p,q,r,s]; the four-index density is never formed

        # Shared overlaps and projections
        Sx = xo @ xo.T
        Sy = yv @ yv.T
        t1_yv = yv @ t1
        t1_xo = xo @ t1.T
        l1_yv = yv @ l1
        t1l1_oo = t1.T @ l1
        t1l1_vv = t1 @ l1.T

        # One-particle density from cached Lambda contractions
        dm1mo = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        doo = - t1l1_oo - l2t2_oo.T
        dvv = t1l1_vv + l2t2_vv.T
        dm1mo[o, o] = doo + doo.T
        dm1mo[v, v] = dvv + dvv.T
        del doo, dvv

        D_Q = torch.zeros((naux, nmo, nmo), dtype = dtype, device = device)

        # oooo density contributions
        # Terms 1-2; O(N^5)
        A_jNK_9 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_6 = L_KL[:, R0:R1, None] * Sy.T[:, None, :]
            A_jNK_9[:, R0:R1, :] = torch.einsum('Mj, MNK->jNK', xo, A_MNK_6)
            del A_MNK_6
        A_NkK_10 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LkK_7 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_NkK_10[:, :, R0:R1] = torch.einsum('LN, LkK->NkK', Sy, A_LkK_7)
            del A_LkK_7
        A_KLN_14 = T_KL[:, :, None] * Sy[None, :, :]
        A_ijL_24 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KjL_21 = xo[:, :, None] * L_KL[:, None, R0:R1]
            A_ijL_24[:, :, R0:R1] = torch.einsum('Ki, KjL->ijL', t1_yv, A_KjL_21)
            del A_KjL_21
        A_Llk_22 = xo[:, :, None] * t1_yv[:, None, :]
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_NQk_8 = torch.einsum('Nl, Qkl->NQk', xo, Boo)
            A_NQK_11 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NQK_11[R0:R1, :, :] = A_NQk_8[R0:R1] @ A_NkK_10[R0:R1]
            A_jKQ_12 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jKQ_12[:, R0:R1, :] = (A_jNK_9.permute(2, 0, 1)[R0:R1] @ A_NQK_11.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_NQK_11
            A_ijQ_13 = torch.einsum('Ki, jKQ->ijQ', xo, A_jKQ_12)
            D_Q[Q0:Q1, o, o] += 4.0 * A_ijQ_13.permute(2, 0, 1)
            del A_jKQ_12, A_ijQ_13
            A_KNQ_15 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KNQ_15[R0:R1, :, :] = torch.einsum('Ki, NQi->KNQ', (xo)[R0:R1, :], A_NQk_8)
            A_jkQ_18 = torch.zeros((nocc, nocc, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLNQ_16 = torch.einsum('KLN, KNQ->KLNQ', A_KLN_14[:, :, R0:R1], A_KNQ_15[:, R0:R1, :])
                A_kKNQ_17 = torch.einsum('Lk, KLNQ->kKNQ', xo, A_KLNQ_16)
                del A_KLNQ_16
                rdm_block = torch.einsum('jNK, kKNQ->jkQ', A_jNK_9[:, R0:R1, :], A_kKNQ_17)
                del A_kKNQ_17
                A_jkQ_18 += rdm_block
                del rdm_block
            del A_KNQ_15
            D_Q[Q0:Q1, o, o] -= 2.0 * A_jkQ_18.permute(2, 0, 1)
            del A_jkQ_18
            A_QL_23 = torch.einsum('Qkl, Llk->QL', Boo, A_Llk_22)
            A_Qij_25 = torch.einsum('QL, ijL->Qij', A_QL_23, A_ijL_24)
            D_Q[Q0:Q1, o, o] += 4.0 * A_Qij_25
            del A_QL_23, A_Qij_25
            A_LQj_29 = torch.empty((n_amp, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQj_29[R0:R1, :, :] = A_NQk_8[R0:R1] @ A_ijL_24.permute(2, 0, 1)[R0:R1]
            del A_NQk_8
            A_kQj_30 = torch.einsum('Lk, LQj->kQj', t1_yv, A_LQj_29)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kQj_30.permute(1, 2, 0)
            del A_LQj_29, A_kQj_30, Boo, Bov, Bvo, Bvv
        del A_ijL_24, A_jNK_9, A_NkK_10, A_KLN_14, A_Llk_22

        # vvvv density contributions
        # Terms 1-2; O(N^5)
        A_MNL_6 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_bLM_9 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLM_7 = T_KL[:, R0:R1, None] * Sx[:, None, :]
            A_bLM_9[:, R0:R1, :] = torch.einsum('Kb, KLM->bLM', yv, A_KLM_7)
            del A_KLM_7
        A_baL_24 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KaL_21 = yv[:, :, None] * L_KL[:, None, R0:R1]
            A_baL_24[:, :, R0:R1] = torch.einsum('Kb, KaL->baL', t1_xo, A_KaL_21)
            del A_KaL_21
        A_Lcd_22 = yv[:, :, None] * t1_xo[:, None, :]
        A_LcK_26 = yv[:, :, None] * L_KL.T[:, None, :]
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_NQd_8 = torch.einsum('Nc, Qcd->NQd', yv, Bvv)
            A_LNQ_10 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LNQ_10[R0:R1, :, :] = torch.einsum('Ld, NQd->LNQ', (yv)[R0:R1, :], A_NQd_8)
            del A_NQd_8
            A_MLQ_11 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MLQ_11[:, R0:R1, :] = (A_MNL_6.permute(2, 0, 1)[R0:R1] @ A_LNQ_10[R0:R1]).permute(1, 0, 2)
            del A_LNQ_10
            A_bMQ_12 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bMQ_12[:, R0:R1, :] = (A_bLM_9.permute(2, 0, 1)[R0:R1] @ A_MLQ_11[R0:R1]).permute(1, 0, 2)
            del A_MLQ_11
            A_abQ_13 = torch.einsum('Ma, bMQ->abQ', yv, A_bMQ_12)
            D_Q[Q0:Q1, v, v] += 4.0 * A_abQ_13.permute(2, 0, 1)
            del A_bMQ_12, A_abQ_13
            A_NQb_14 = torch.einsum('Nc, Qbc->NQb', yv, Bvv)
            A_LMQ_16 = torch.zeros((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, nvir, ninterp_block):
                R1 = min(R0 + ninterp_block, nvir)
                A_MLQb_15 = torch.einsum('MNL, NQb->MLQb', A_MNL_6, A_NQb_14[:, :, R0:R1])
                rdm_block = torch.einsum('bLM, MLQb->LMQ', A_bLM_9[R0:R1, :, :], A_MLQb_15)
                del A_MLQb_15
                A_LMQ_16 += rdm_block
                del rdm_block
            del A_NQb_14

            A_aLQ_17 = torch.einsum('Ma, LMQ->aLQ', yv, A_LMQ_16)
            del A_LMQ_16
            A_daQ_18 = torch.einsum('Ld, aLQ->daQ', yv, A_aLQ_17)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_daQ_18.permute(2, 1, 0)
            del A_aLQ_17, A_daQ_18
            A_QL_23 = torch.einsum('Qcd, Lcd->QL', Bvv, A_Lcd_22)
            A_Qba_25 = torch.einsum('QL, baL->Qba', A_QL_23, A_baL_24)
            D_Q[Q0:Q1, v, v] += 4.0 * A_Qba_25.transpose(1, 2)
            del A_QL_23, A_Qba_25
            A_QcK_27 = torch.einsum('Qbc, Kb->QcK', Bvv, t1_xo)
            A_LKQ_28 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_28[:, R0:R1, :] = (A_LcK_26.permute(2, 0, 1)[R0:R1] @ A_QcK_27.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QcK_27
            A_dKQ_29 = torch.einsum('Ld, LKQ->dKQ', t1_xo, A_LKQ_28)
            del A_LKQ_28
            A_adQ_30 = torch.einsum('Ka, dKQ->adQ', yv, A_dKQ_29)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_adQ_30.permute(2, 0, 1)
            del A_dKQ_29, A_adQ_30, Boo, Bov, Bvo, Bvv
        del A_MNL_6, A_bLM_9, A_Lcd_22, A_baL_24, A_LcK_26

        # ooov density contributions
        # Terms 1-4; O(N^4)
        A_Kak_6 = yv[:, :, None] * xo[:, None, :]
        A_LiK_7 = xo[:, :, None] * T_KL.T[:, None, :]
        A_jiK_9 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jiK_9[:, :, R0:R1] = torch.einsum('Lj, LiK->jiK', l1_yv, A_LiK_7[:, :, R0:R1])
        A_LbK_18 = yv[:, :, None] * T_KL.T[:, None, :]
        A_LiK_36 = xo[:, :, None] * L_KL.T[:, None, :]
        A_jiK_37 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jiK_37[:, :, R0:R1] = torch.einsum('Lj, LiK->jiK', t1_yv, A_LiK_36[:, :, R0:R1])
        A_akL_44 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KkL_42 = xo[:, :, None] * L_KL[:, None, R0:R1]
            A_akL_44[:, :, R0:R1] = torch.einsum('Ka, KkL->akL', yv, A_KkL_42)
            del A_KkL_42
        A_KLN_53 = T_KL[:, :, None] * Sx[:, None, :]
        A_NjL_56 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MjL_55 = xo[:, :, None] * Sy.T[:, None, R0:R1]
            A_NjL_56[:, :, R0:R1] = torch.einsum('MN, MjL->NjL', L_KL, A_MjL_55)
            del A_MjL_55
        A_kMK_63 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_61 = L_KL[R0:R1, :, None] * Sx.T[None, :, :]
            A_kMK_63[:, R0:R1, :] = torch.einsum('Nk, MNK->kMK', t1_yv, A_MNK_61)
            del A_MNK_61
        A_iKM_64 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLM_62 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_iKM_64[:, R0:R1, :] = torch.einsum('Li, KLM->iKM', xo, A_KLM_62)
            del A_KLM_62
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QK_8 = torch.einsum('Qak, Kak->QK', Bvo, A_Kak_6)
            A_Qji_10 = torch.einsum('QK, jiK->Qji', A_QK_8, A_jiK_9)
            D_Q[Q0:Q1, o, o] -= 4.0 * A_Qji_10.transpose(1, 2)
            del A_Qji_10
            A_LQi_12 = torch.einsum('Lj, Qij->LQi', l1_yv, Boo)
            A_KQ_13 = torch.einsum('LiK, LQi->KQ', A_LiK_7, A_LQi_12)
            del A_LQi_12
            A_akQ_14 = torch.einsum('Kak, KQ->akQ', A_Kak_6, A_KQ_13)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_akQ_14.permute(2, 1, 0)
            del A_KQ_13, A_akQ_14
            A_KQi_15 = torch.einsum('Ka, Qai->KQi', yv, Bvo)
            A_jKQ_16 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jKQ_16[:, R0:R1, :] = (A_jiK_9.permute(2, 0, 1)[R0:R1] @ A_KQi_15.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_kjQ_17 = torch.einsum('Kk, jKQ->kjQ', xo, A_jKQ_16)
            D_Q[Q0:Q1, o, o] += 2.0 * A_kjQ_17.permute(2, 1, 0)
            del A_jKQ_16, A_kjQ_17
            A_KQj_19 = torch.einsum('Kk, Qjk->KQj', xo, Boo)
            A_bKQ_20 = torch.einsum('bj, KQj->bKQ', l1, A_KQj_19)
            A_LKQ_21 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_21[:, R0:R1, :] = (A_LbK_18.permute(2, 0, 1)[R0:R1] @ A_bKQ_20.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            del A_bKQ_20
            A_aLQ_22 = torch.einsum('Ka, LKQ->aLQ', yv, A_LKQ_21)
            del A_LKQ_21
            A_iaQ_23 = torch.einsum('Li, aLQ->iaQ', xo, A_aLQ_22)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_23.permute(2, 0, 1)
            del A_aLQ_22, A_iaQ_23
            A_Q_25 = torch.einsum('Qak, ak->Q', Bvo, t1)
            A_Qji_27 = A_Q_25[:, None, None] * t1l1_oo.T[None, :, :]
            D_Q[Q0:Q1, o, o] -= 4.0 * A_Qji_27.transpose(1, 2)
            del A_Q_25, A_Qji_27
            A_Q_28 = torch.einsum('Qij, ji->Q', Boo, t1l1_oo.T)
            A_akQ_29 = t1[:, :, None] * A_Q_28[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_akQ_29.permute(2, 1, 0)
            del A_Q_28, A_akQ_29
            A_Qik_30 = torch.einsum('Qai, ak->Qik', Bvo, t1)
            A_jQk_31 = torch.einsum('ji, Qik->jQk', t1l1_oo.T, A_Qik_30)
            D_Q[Q0:Q1, o, o] += 2.0 * A_jQk_31.permute(1, 0, 2)
            del A_Qik_30, A_jQk_31
            A_Qja_32 = torch.einsum('Qjk, ak->Qja', Boo, t1)
            A_iQa_33 = torch.einsum('ji, Qja->iQa', t1l1_oo.T, A_Qja_32)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iQa_33.permute(1, 0, 2)
            del A_Qja_32, A_iQa_33
            A_Qji_38 = torch.einsum('QK, jiK->Qji', A_QK_8, A_jiK_37)
            D_Q[Q0:Q1, o, o] -= 4.0 * A_Qji_38.transpose(1, 2)
            del A_QK_8, A_Qji_38
            A_QiL_39 = torch.einsum('Qij, Lj->QiL', Boo, t1_yv)
            A_KQ_40 = torch.einsum('LiK, QiL->KQ', A_LiK_36, A_QiL_39)
            del A_QiL_39
            A_akQ_41 = torch.einsum('Kak, KQ->akQ', A_Kak_6, A_KQ_40)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_akQ_41.permute(2, 1, 0)
            del A_KQ_40, A_akQ_41
            A_LQa_43 = torch.einsum('Li, Qai->LQa', xo, Bvo)
            A_LQk_45 = torch.empty((n_amp, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQk_45[R0:R1, :, :] = A_LQa_43[R0:R1] @ A_akL_44.permute(2, 0, 1)[R0:R1]
            del A_LQa_43
            A_jQk_46 = torch.einsum('Lj, LQk->jQk', t1_yv, A_LQk_45)
            D_Q[Q0:Q1, o, o] += 2.0 * A_jQk_46.permute(1, 0, 2)
            del A_LQk_45, A_jQk_46
            A_QkL_48 = torch.einsum('Qjk, Lj->QkL', Boo, t1_yv)
            A_QLa_50 = torch.empty((Q1 - Q0, n_amp, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QLa_50[:, R0:R1, :] = (A_QkL_48.permute(2, 0, 1)[R0:R1] @ A_akL_44.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QkL_48
            A_iQa_51 = torch.einsum('Li, QLa->iQa', xo, A_QLa_50)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iQa_51.permute(1, 0, 2)
            del A_QLa_50, A_iQa_51
            A_KQN_57 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_57[R0:R1, :, :] = torch.einsum('KQk, Nk->KQN', A_KQi_15[R0:R1, :, :], t1_yv)
            A_LNQ_58 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LNQ_58[:, R0:R1, :] = (A_KLN_53.permute(2, 1, 0)[R0:R1] @ A_KQN_57.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_KQN_57
            A_jLQ_59 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jLQ_59[:, R0:R1, :] = (A_NjL_56.permute(2, 1, 0)[R0:R1] @ A_LNQ_58[R0:R1]).permute(1, 0, 2)
            del A_LNQ_58
            A_ijQ_60 = torch.einsum('Li, jLQ->ijQ', xo, A_jLQ_59)
            D_Q[Q0:Q1, o, o] += 4.0 * A_ijQ_60.permute(2, 0, 1)
            del A_jLQ_59, A_ijQ_60
            A_MQK_65 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQK_65[R0:R1, :, :] = A_KQj_19[R0:R1] @ A_iKM_64.permute(2, 0, 1)[R0:R1]
            del A_KQj_19
            A_kKQ_66 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_kKQ_66[:, R0:R1, :] = (A_kMK_63.permute(2, 0, 1)[R0:R1] @ A_MQK_65.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_MQK_65
            A_akQ_67 = torch.einsum('Ka, kKQ->akQ', yv, A_kKQ_66)
            D_Q[Q0:Q1, o, v] += 4.0 * A_akQ_67.permute(2, 1, 0)
            del A_kKQ_66, A_akQ_67
            A_LKQ_68 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_68[R0:R1, :, :] = torch.einsum('Li, KQi->LKQ', (xo)[R0:R1, :], A_KQi_15)
            del A_KQi_15
            A_LNQ_69 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LNQ_69[R0:R1, :, :] = A_KLN_53.permute(1, 2, 0)[R0:R1] @ A_LKQ_68[R0:R1]
            del A_LKQ_68
            A_NjQ_70 = torch.empty((n_amp, nocc, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NjQ_70[R0:R1, :, :] = A_NjL_56[R0:R1] @ A_LNQ_69.permute(1, 0, 2)[R0:R1]
            del A_LNQ_69
            A_kjQ_71 = torch.einsum('Nk, NjQ->kjQ', t1_yv, A_NjQ_70)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kjQ_71.permute(2, 1, 0)
            del A_NjQ_70, A_kjQ_71
            A_MQk_74 = torch.einsum('Mj, Qjk->MQk', xo, Boo)
            A_KMQ_75 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KMQ_75[:, R0:R1, :] = (A_kMK_63.permute(1, 2, 0)[R0:R1] @ A_MQk_74.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_MQk_74
            A_iKQ_76 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_iKQ_76[:, R0:R1, :] = (A_iKM_64.permute(1, 0, 2)[R0:R1] @ A_KMQ_75[R0:R1]).permute(1, 0, 2)
            del A_KMQ_75
            A_aiQ_77 = torch.einsum('Ka, iKQ->aiQ', yv, A_iKQ_76)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_aiQ_77.permute(2, 1, 0)
            del A_iKQ_76, A_aiQ_77, Boo, Bov, Bvo, Bvv
        del A_akL_44, A_kMK_63, l1_yv, A_Kak_6, A_LiK_7, A_jiK_9, A_LbK_18, A_LiK_36, A_jiK_37, A_KLN_53, A_NjL_56, A_iKM_64

        # Terms 5-8; O(N^4)
        A_MLi_12 = torch.empty((n_amp, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LNi_8 = Sx[R0:R1, :, None] * t1_yv[None, :, :]
            A_MLi_12[:, R0:R1, :] = torch.einsum('MN, LNi->MLi', L_KL, A_LNi_8)
            del A_LNi_8
        A_Kak_9 = yv[:, :, None] * xo[:, None, :]
        A_MjL_11 = xo[:, :, None] * Sy.T[:, None, :]
        A_jLi_13 = torch.empty((nocc, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jLi_13[:, R0:R1, :] = (A_MjL_11.permute(2, 1, 0)[R0:R1] @ A_MLi_12.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
        A_Lak_14 = torch.empty((n_amp, nvir, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Lak_14[R0:R1, :, :] = torch.einsum('KL, Kak->Lak', (T_KL)[:, R0:R1], A_Kak_9)
        A_MjN_19 = xo[:, :, None] * L_KL[:, None, :]
        A_LNM_20 = Sx[:, :, None] * Sy[:, None, :]
        A_MKN_29 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_28 = T_KL[R0:R1, :, None] * Sx[None, :, :]
            A_MKN_29[:, R0:R1, :] = torch.einsum('LM, KLN->MKN', Sy, A_KLN_28)
            del A_KLN_28
        A_MNK_30 = L_KL[:, :, None] * A_MKN_29.transpose(1, 2)
        del A_MKN_29, A_MLi_12
        A_Kji_36 = torch.empty((n_amp, nocc, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Kji_36[R0:R1, :, :] = torch.einsum('KL, jLi->Kji', (T_KL)[R0:R1, :], A_jLi_13)
        W_amp = Sx * Sy
        T_W = T_KL @ W_amp
        del W_amp
        LT_W = L_KL @ T_W.T
        A_Mji_43 = xo[:, :, None] * t1_yv[:, None, :]
        A_akM_57 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KkM_55 = xo[:, :, None] * LT_W.T[:, None, R0:R1]
            A_akM_57[:, :, R0:R1] = torch.einsum('Ka, KkM->akM', yv, A_KkM_55)
            del A_KkM_55
        A_NaL_63 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KaL_60 = yv[:, :, None] * T_KL[:, None, R0:R1]
            A_NaL_63[:, :, R0:R1] = torch.einsum('KN, KaL->NaL', Sx, A_KaL_60)
            del A_KaL_60
        A_ijN_62 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_ijN_62[:, :, R0:R1] = torch.einsum('iM, MjN->ijN', t1_yv.T, A_MjN_19[:, :, R0:R1])
        A_kNa_64 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_kNa_64[:, R0:R1, :] = (A_MjL_11.permute(2, 1, 0)[R0:R1] @ A_NaL_63.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
        del A_MjL_11, A_NaL_63
        A_MKL_74 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MKL_74[R0:R1, :, :] = torch.einsum('MN, KNL->MKL', (L_KL)[R0:R1, :], A_LNM_20.permute(1, 0, 2))
        A_KLM_75 = T_KL[:, :, None] * A_MKL_74.permute(1, 2, 0)
        del A_MKL_74
        A_kKM_79 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_kKM_79[:, R0:R1, :] = torch.einsum('Lk, KLM->kKM', xo, A_KLM_75[R0:R1, :, :])
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QL_15 = torch.einsum('Qak, Lak->QL', Bvo, A_Lak_14)
            A_jiQ_16 = torch.einsum('jLi, QL->jiQ', A_jLi_13, A_QL_15)
            D_Q[Q0:Q1, o, o] += 4.0 * A_jiQ_16.permute(2, 1, 0)
            del A_QL_15, A_jiQ_16
            A_NQj_21 = torch.einsum('iN, Qij->NQj', t1_yv.T, Boo)
            A_MNQ_22 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MNQ_22[:, R0:R1, :] = (A_MjN_19.permute(2, 0, 1)[R0:R1] @ A_NQj_21.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_LQ_24 = torch.einsum('LNM, MNQ->LQ', A_LNM_20, A_MNQ_22)
            del A_MNQ_22
            A_akQ_25 = torch.einsum('akL, LQ->akQ', A_Lak_14.permute(1, 2, 0), A_LQ_24)
            D_Q[Q0:Q1, o, v] += 4.0 * A_akQ_25.permute(2, 1, 0)
            del A_LQ_24, A_akQ_25
            A_QaN_26 = torch.einsum('Qai, iN->QaN', Bvo, t1_yv.T)
            A_KQN_27 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_27[R0:R1, :, :] = torch.einsum('Ka, QaN->KQN', (yv)[R0:R1, :], A_QaN_26)
            del A_QaN_26
            A_KQM_31 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQM_31[R0:R1, :, :] = A_KQN_27[R0:R1] @ A_MNK_30.permute(2, 1, 0)[R0:R1]
            A_jKQ_32 = torch.einsum('Mj, KQM->jKQ', xo, A_KQM_31)
            del A_KQM_31
            A_kjQ_33 = torch.einsum('Kk, jKQ->kjQ', xo, A_jKQ_32)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kjQ_33.permute(2, 1, 0)
            del A_jKQ_32, A_kjQ_33
            A_KQj_37 = torch.einsum('Kk, Qjk->KQj', xo, Boo)
            A_KiQ_38 = torch.empty((n_amp, nocc, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KiQ_38[R0:R1, :, :] = A_Kji_36.transpose(1, 2)[R0:R1] @ A_KQj_37.transpose(1, 2)[R0:R1]
            del A_KQj_37
            A_aiQ_39 = torch.einsum('Ka, KiQ->aiQ', yv, A_KiQ_38)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_aiQ_39.permute(2, 1, 0)
            del A_KiQ_38, A_aiQ_39
            A_QK_44 = torch.einsum('Qak, Kak->QK', Bvo, A_Kak_9)
            A_MQ_45 = LT_W @ A_QK_44.T
            del A_QK_44
            A_jiQ_46 = torch.einsum('Mji, MQ->jiQ', A_Mji_43, A_MQ_45)
            D_Q[Q0:Q1, o, o] -= 8.0 * A_jiQ_46.permute(2, 1, 0)
            del A_MQ_45, A_jiQ_46
            A_QM_47 = torch.einsum('Qij, Mji->QM', Boo, A_Mji_43)
            A_KQ_48 = LT_W.T @ A_QM_47.T
            del A_QM_47
            A_akQ_49 = torch.einsum('Kak, KQ->akQ', A_Kak_9, A_KQ_48)
            D_Q[Q0:Q1, o, v] -= 8.0 * A_akQ_49.permute(2, 1, 0)
            del A_KQ_48, A_akQ_49
            A_KQM_50 = A_KQN_27 * LT_W.T[:, None, :]
            A_jKQ_51 = torch.einsum('Mj, KQM->jKQ', xo, A_KQM_50)
            del A_KQM_50
            A_kjQ_52 = torch.einsum('Kk, jKQ->kjQ', xo, A_jKQ_51)
            D_Q[Q0:Q1, o, o] += 4.0 * A_kjQ_52.permute(2, 1, 0)
            del A_jKQ_51, A_kjQ_52
            A_MQk_56 = torch.einsum('Mj, Qjk->MQk', xo, Boo)
            A_MQa_58 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_58[R0:R1, :, :] = A_MQk_56[R0:R1] @ A_akM_57.permute(2, 1, 0)[R0:R1]
            A_iQa_59 = torch.einsum('iM, MQa->iQa', t1_yv.T, A_MQa_58)
            D_Q[Q0:Q1, o, v] += 4.0 * A_iQa_59.permute(1, 0, 2)
            del A_MQa_58, A_iQa_59
            A_QN_65 = torch.einsum('Qak, kNa->QN', Bvo, A_kNa_64)
            A_ijQ_66 = torch.einsum('ijN, QN->ijQ', A_ijN_62, A_QN_65)
            D_Q[Q0:Q1, o, o] += 4.0 * A_ijQ_66.permute(2, 0, 1)
            del A_QN_65, A_ijQ_66
            A_NQ_71 = torch.einsum('MjN, MQj->NQ', A_MjN_19, A_NQj_21)
            del A_NQj_21
            A_akQ_72 = torch.einsum('aNk, NQ->akQ', A_kNa_64.permute(2, 1, 0), A_NQ_71)
            D_Q[Q0:Q1, o, v] += 4.0 * A_akQ_72.permute(2, 1, 0)
            del A_NQ_71, A_akQ_72
            A_QML_76 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QML_76[:, R0:R1, :] = (A_KQN_27.permute(2, 1, 0)[R0:R1] @ A_KLM_75.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_KQN_27
            A_jQL_77 = torch.einsum('Mj, QML->jQL', xo, A_QML_76)
            del A_QML_76
            A_kjQ_78 = torch.einsum('Lk, jQL->kjQ', xo, A_jQL_77)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kjQ_78.permute(2, 1, 0)
            del A_jQL_77, A_kjQ_78
            A_MQK_80 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQK_80[R0:R1, :, :] = A_MQk_56[R0:R1] @ A_kKM_79.permute(2, 0, 1)[R0:R1]
            del A_MQk_56
            A_iQK_81 = torch.einsum('iM, MQK->iQK', t1_yv.T, A_MQK_80)
            del A_MQK_80
            A_aiQ_82 = torch.einsum('Ka, iQK->aiQ', yv, A_iQK_81)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_aiQ_82.permute(2, 1, 0)
            del A_iQK_81, A_aiQ_82
            A_Q_84 = torch.einsum('ak, Qak->Q', t1, Bvo)
            A_ijQ_85 = l2t2_oo[:, :, None] * A_Q_84[None, None, :]
            D_Q[Q0:Q1, o, o] -= 4.0 * A_ijQ_85.permute(2, 0, 1)
            del A_Q_84, A_ijQ_85
            A_Q_86 = torch.einsum('Qij, ij->Q', Boo, l2t2_oo)
            A_akQ_87 = t1[:, :, None] * A_Q_86[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_akQ_87.permute(2, 1, 0)
            del A_Q_86, A_akQ_87
            A_kQi_88 = torch.einsum('ak, Qai->kQi', t1, Bvo)
            A_jkQ_89 = torch.einsum('ij, kQi->jkQ', l2t2_oo, A_kQi_88)
            D_Q[Q0:Q1, o, o] += 2.0 * A_jkQ_89.permute(2, 0, 1)
            del A_kQi_88, A_jkQ_89
            A_aQj_90 = torch.einsum('ak, Qjk->aQj', t1, Boo)
            A_iaQ_91 = torch.einsum('ij, aQj->iaQ', l2t2_oo, A_aQj_90)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_91.permute(2, 0, 1)
            del A_aQj_90, A_iaQ_91, Boo, Bov, Bvo, Bvv
        del A_LNM_20, A_Lak_14, A_jLi_13, A_kNa_64, A_Kak_9, A_MjN_19, A_MNK_30, A_Kji_36, A_Mji_43, A_akM_57, A_ijN_62, A_KLM_75, A_kKM_79

        # Terms 9-10; O(N^5)
        A_KLM_7 = T_KL[:, :, None] * Sy[:, None, :]
        A_MlL_9 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NlL_8 = xo[:, :, None] * Sy.T[:, None, R0:R1]
            A_MlL_9[:, :, R0:R1] = torch.einsum('MN, NlL->MlL', L_KL, A_NlL_8)
            del A_NlL_8
        A_aML_10 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aML_10[:, R0:R1, :] = torch.einsum('al, MlL->aML', t1, A_MlL_9[R0:R1, :, :])
        del A_MlL_9
        A_iLM_12 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iLM_12[:, R0:R1, :] = torch.einsum('Ki, KLM->iLM', xo, A_KLM_7[:, R0:R1, :])
        A_kKN_31 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_28 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_kKN_31[:, R0:R1, :] = torch.einsum('Lk, KLN->kKN', xo, A_KLN_28)
            del A_KLN_28
        A_jNK_30 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_29 = L_KL[:, R0:R1, None] * Sy.T[:, None, :]
            A_jNK_30[:, R0:R1, :] = torch.einsum('Mj, MNK->jNK', xo, A_MNK_29)
            del A_MNK_29
        A_KjL_37 = xo[:, :, None] * L_KL[:, None, :]
        A_aLk_38 = t1_xo.T[:, :, None] * t1_yv[None, :, :]
        A_ijL_40 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_ijL_40[:, :, R0:R1] = torch.einsum('iK, KjL->ijL', t1_yv.T, A_KjL_37[:, :, R0:R1])
        A_KLi_45 = L_KL[:, :, None] * t1_yv[:, None, :]
        A_Lca_50 = yv[:, :, None] * t1_xo[:, None, :]
        A_Kca_51 = torch.empty((n_amp, nvir, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Kca_51[R0:R1, :, :] = torch.einsum('KL, Lca->Kca', (L_KL)[R0:R1, :], A_Lca_50)
        del A_Lca_50
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_LQa_11 = torch.einsum('Lk, Qak->LQa', xo, Bvo)
            A_MLQ_13 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MLQ_13[:, R0:R1, :] = (A_aML_10.permute(2, 1, 0)[R0:R1] @ A_LQa_11.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_iMQ_14 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_iMQ_14[:, R0:R1, :] = (A_iLM_12.permute(2, 0, 1)[R0:R1] @ A_MLQ_13[R0:R1]).permute(1, 0, 2)
            del A_MLQ_13
            A_jiQ_15 = torch.einsum('Mj, iMQ->jiQ', xo, A_iMQ_14)
            D_Q[Q0:Q1, o, o] += 4.0 * A_jiQ_15.permute(2, 1, 0)
            del A_iMQ_14, A_jiQ_15
            A_MQi_17 = torch.einsum('Mj, Qij->MQi', xo, Boo)
            A_LMQ_18 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LMQ_18[:, R0:R1, :] = (A_iLM_12.permute(2, 1, 0)[R0:R1] @ A_MQi_17.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_MQi_17
            A_aLQ_19 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aLQ_19[:, R0:R1, :] = (A_aML_10.permute(2, 0, 1)[R0:R1] @ A_LMQ_18[R0:R1]).permute(1, 0, 2)
            del A_LMQ_18
            A_kaQ_20 = torch.einsum('Lk, aLQ->kaQ', xo, A_aLQ_19)
            D_Q[Q0:Q1, o, v] += 4.0 * A_kaQ_20.permute(2, 0, 1)
            del A_aLQ_19, A_kaQ_20
            A_MLQ_25 = torch.zeros((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, nvir, ninterp_block):
                R1 = min(R0 + ninterp_block, nvir)
                A_LMQa_24 = torch.einsum('KLM, KQa->LMQa', A_KLM_7, A_LQa_11[:, :, R0:R1])
                rdm_block = torch.einsum('aML, LMQa->MLQ', A_aML_10[R0:R1, :, :], A_LMQa_24)
                del A_LMQa_24
                A_MLQ_25 += rdm_block
                del rdm_block
            del A_LQa_11

            A_jLQ_26 = torch.einsum('Mj, MLQ->jLQ', xo, A_MLQ_25)
            del A_MLQ_25
            A_kjQ_27 = torch.einsum('Lk, jLQ->kjQ', xo, A_jLQ_26)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kjQ_27.permute(2, 1, 0)
            del A_jLQ_26, A_kjQ_27
            A_NKQ_33 = torch.zeros((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, nocc, ninterp_block):
                R1 = min(R0 + ninterp_block, nocc)
                A_QjKN_32 = torch.einsum('Qjk, kKN->QjKN', (Boo)[:, R0:R1, :], A_kKN_31)
                rdm_block = torch.einsum('jNK, QjKN->NKQ', A_jNK_30[R0:R1, :, :], A_QjKN_32)
                del A_QjKN_32
                A_NKQ_33 += rdm_block
                del rdm_block

            A_iNQ_34 = torch.einsum('Ki, NKQ->iNQ', xo, A_NKQ_33)
            del A_NKQ_33
            A_aiQ_35 = torch.einsum('aN, iNQ->aiQ', t1_xo.T, A_iNQ_34)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_aiQ_35.permute(2, 1, 0)
            del A_iNQ_34, A_aiQ_35
            A_QL_39 = torch.einsum('Qak, aLk->QL', Bvo, A_aLk_38)
            A_Qij_41 = torch.einsum('QL, ijL->Qij', A_QL_39, A_ijL_40)
            D_Q[Q0:Q1, o, o] += 4.0 * A_Qij_41
            del A_QL_39, A_Qij_41
            A_QjK_42 = torch.einsum('Qij, iK->QjK', Boo, t1_yv.T)
            A_LQ_43 = torch.einsum('KjL, QjK->LQ', A_KjL_37, A_QjK_42)
            del A_QjK_42
            A_akQ_44 = torch.einsum('aLk, LQ->akQ', A_aLk_38, A_LQ_43)
            D_Q[Q0:Q1, o, v] += 4.0 * A_akQ_44.permute(2, 1, 0)
            del A_LQ_43, A_akQ_44
            A_QiL_46 = torch.einsum('Qai, aL->QiL', Bvo, t1_xo.T)
            A_KLQ_47 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_47[:, R0:R1, :] = (A_KLi_45.permute(1, 0, 2)[R0:R1] @ A_QiL_46.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QiL_46
            A_jLQ_48 = torch.einsum('Kj, KLQ->jLQ', xo, A_KLQ_47)
            del A_KLQ_47
            A_kjQ_49 = torch.einsum('kL, jLQ->kjQ', t1_yv.T, A_jLQ_48)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_kjQ_49.permute(2, 1, 0)
            del A_jLQ_48, A_kjQ_49
            A_KQk_52 = torch.einsum('Kj, Qjk->KQk', xo, Boo)
            A_cKQ_53 = torch.einsum('ck, KQk->cKQ', t1, A_KQk_52)
            del A_KQk_52
            A_KaQ_54 = torch.empty((n_amp, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KaQ_54[R0:R1, :, :] = A_Kca_51.transpose(1, 2)[R0:R1] @ A_cKQ_53.permute(1, 0, 2)[R0:R1]
            del A_cKQ_53
            A_iaQ_55 = torch.einsum('iK, KaQ->iaQ', t1_yv.T, A_KaQ_54)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_iaQ_55.permute(2, 0, 1)
            del A_KaQ_54, A_iaQ_55, Boo, Bov, Bvo, Bvv
        del A_aML_10, A_KLM_7, A_iLM_12, A_jNK_30, A_kKN_31, A_KjL_37, A_aLk_38, A_ijL_40, A_KLi_45, A_Kca_51

        # ovvv density contributions
        # Terms 1-4; O(N^5)
        A_Lb_5 = xo @ l1.T
        A_Kai_6 = yv[:, :, None] * xo[:, None, :]
        A_bcK_13 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            A_LcK_7 = yv[:, :, None] * T_KL.T[:, None, K0:K1]
            A_bcK_13[:, :, K0:K1] = torch.einsum('Lb, LcK->bcK', A_Lb_5, A_LcK_7)
            del A_LcK_7
        A_LjK_15 = xo[:, :, None] * T_KL.T[:, None, :]
        A_KiL_21 = xo[:, :, None] * T_KL[:, None, :]
        A_LcK_38 = yv[:, :, None] * L_KL.T[:, None, :]
        A_bcK_42 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bcK_42[:, :, R0:R1] = torch.einsum('Lb, LcK->bcK', t1_xo, A_LcK_38[:, :, R0:R1])
        A_KaL_44 = yv[:, :, None] * L_KL[:, None, :]
        A_KiL_49 = xo[:, :, None] * L_KL[:, None, :]
        A_iMK_57 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_55 = L_KL[R0:R1, :, None] * Sx.T[None, :, :]
            A_iMK_57[:, R0:R1, :] = torch.einsum('Ni, MNK->iMK', t1_yv, A_MNK_55)
            del A_MNK_55
        A_cKM_58 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLM_56 = T_KL[R0:R1, :, None] * Sx[None, :, :]
            A_cKM_58[:, R0:R1, :] = torch.einsum('Lc, KLM->cKM', yv, A_KLM_56)
            del A_KLM_56
        A_KLN_62 = T_KL[:, :, None] * Sx[:, None, :]
        A_NbL_64 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MbL_63 = yv[:, :, None] * Sx.T[:, None, R0:R1]
            A_NbL_64[:, :, R0:R1] = torch.einsum('MN, MbL->NbL', L_KL, A_MbL_63)
            del A_MbL_63
        A_aLN_74 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aLN_74[:, R0:R1, :] = torch.einsum('Ka, KLN->aLN', yv, A_KLN_62[:, R0:R1, :])
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QcL_8 = torch.einsum('Qbc, Lb->QcL', Bvv, A_Lb_5)
            A_LQ_9 = torch.einsum('Lc, QcL->LQ', yv, A_QcL_8)
            del A_QcL_8
            A_KQ_9 = T_KL @ A_LQ_9
            del A_LQ_9
            A_aiQ_10 = torch.einsum('Kai, KQ->aiQ', A_Kai_6, A_KQ_9)
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_10.permute(2, 1, 0)
            del A_KQ_9, A_aiQ_10
            A_KQ_12 = torch.einsum('Kai, Qai->KQ', A_Kai_6, Bvo)
            A_Qbc_14 = torch.einsum('KQ, bcK->Qbc', A_KQ_12, A_bcK_13)
            D_Q[Q0:Q1, v, v] += 4.0 * A_Qbc_14
            del A_Qbc_14
            A_KQb_16 = torch.einsum('Ka, Qab->KQb', yv, Bvv)
            A_jKQ_17 = torch.einsum('bj, KQb->jKQ', l1, A_KQb_16)
            A_LKQ_18 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_18[:, R0:R1, :] = (A_LjK_15.permute(2, 0, 1)[R0:R1] @ A_jKQ_17.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            del A_jKQ_17
            A_cKQ_19 = torch.einsum('Lc, LKQ->cKQ', yv, A_LKQ_18)
            del A_LKQ_18
            A_icQ_20 = torch.einsum('Ki, cKQ->icQ', xo, A_cKQ_19)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_icQ_20.permute(2, 0, 1)
            del A_cKQ_19, A_icQ_20
            A_LQi_22 = torch.einsum('Lc, Qci->LQi', yv, Bvo)
            A_KLQ_23 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_23[:, R0:R1, :] = (A_KiL_21.permute(2, 0, 1)[R0:R1] @ A_LQi_22.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_bKQ_24 = torch.einsum('Lb, KLQ->bKQ', A_Lb_5, A_KLQ_23)
            del A_KLQ_23
            A_abQ_25 = torch.einsum('Ka, bKQ->abQ', yv, A_bKQ_24)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_abQ_25.permute(2, 0, 1)
            del A_bKQ_24, A_abQ_25
            A_Q_28 = torch.einsum('Qbc, bc->Q', Bvv, t1l1_vv.T)
            A_aiQ_29 = t1[:, :, None] * A_Q_28[None, None, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_29.permute(2, 1, 0)
            del A_Q_28, A_aiQ_29
            A_Q_30 = torch.einsum('Qai, ai->Q', Bvo, t1)
            A_bcQ_31 = t1l1_vv.T[:, :, None] * A_Q_30[None, None, :]
            D_Q[Q0:Q1, v, v] += 4.0 * A_bcQ_31.permute(2, 0, 1)
            del A_Q_30, A_bcQ_31
            A_Qbi_32 = torch.einsum('Qab, ai->Qbi', Bvv, t1)
            A_cQi_33 = torch.einsum('bc, Qbi->cQi', t1l1_vv.T, A_Qbi_32)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_cQi_33.permute(1, 2, 0)
            del A_Qbi_32, A_cQi_33
            A_Qca_34 = torch.einsum('Qci, ai->Qca', Bvo, t1)
            A_bQa_35 = torch.einsum('bc, Qca->bQa', t1l1_vv.T, A_Qca_34)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_bQa_35.permute(1, 2, 0)
            del A_Qca_34, A_bQa_35
            A_QcL_39 = torch.einsum('Qbc, Lb->QcL', Bvv, t1_xo)
            A_KQ_40 = torch.einsum('LcK, QcL->KQ', A_LcK_38, A_QcL_39)
            del A_QcL_39
            A_aiQ_41 = torch.einsum('Kai, KQ->aiQ', A_Kai_6, A_KQ_40)
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_41.permute(2, 1, 0)
            del A_KQ_40, A_aiQ_41
            A_Qbc_43 = torch.einsum('KQ, bcK->Qbc', A_KQ_12, A_bcK_42)
            D_Q[Q0:Q1, v, v] += 4.0 * A_Qbc_43
            del A_KQ_12, A_Qbc_43
            A_QaL_45 = torch.einsum('Qab, Lb->QaL', Bvv, t1_xo)
            A_KLQ_46 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_46[:, R0:R1, :] = (A_KaL_44.permute(2, 0, 1)[R0:R1] @ A_QaL_45.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QaL_45
            A_iLQ_47 = torch.einsum('Ki, KLQ->iLQ', xo, A_KLQ_46)
            del A_KLQ_46
            A_ciQ_48 = torch.einsum('Lc, iLQ->ciQ', yv, A_iLQ_47)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ciQ_48.permute(2, 1, 0)
            del A_iLQ_47, A_ciQ_48
            A_LQK_50 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQK_50[R0:R1, :, :] = A_LQi_22[R0:R1] @ A_KiL_49.permute(2, 1, 0)[R0:R1]
            A_bQK_51 = torch.einsum('Lb, LQK->bQK', t1_xo, A_LQK_50)
            del A_LQK_50
            A_abQ_52 = torch.einsum('Ka, bQK->abQ', yv, A_bQK_51)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_abQ_52.permute(2, 0, 1)
            del A_bQK_51, A_abQ_52
            A_MQK_59 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQK_59[R0:R1, :, :] = A_KQb_16[R0:R1] @ A_cKM_58.permute(2, 0, 1)[R0:R1]
            del A_KQb_16
            A_iKQ_60 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_iKQ_60[:, R0:R1, :] = (A_iMK_57.permute(2, 0, 1)[R0:R1] @ A_MQK_59.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_MQK_59
            A_aiQ_61 = torch.einsum('Ka, iKQ->aiQ', yv, A_iKQ_60)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_61.permute(2, 1, 0)
            del A_iKQ_60, A_aiQ_61
            A_KQN_65 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_65[R0:R1, :, :] = torch.einsum('KQi, Ni->KQN', A_LQi_22[R0:R1, :, :], t1_yv)
            del A_LQi_22
            A_LNQ_66 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LNQ_66[:, R0:R1, :] = (A_KLN_62.permute(2, 1, 0)[R0:R1] @ A_KQN_65.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            A_bLQ_67 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bLQ_67[:, R0:R1, :] = (A_NbL_64.permute(2, 1, 0)[R0:R1] @ A_LNQ_66[R0:R1]).permute(1, 0, 2)
            del A_LNQ_66
            A_cbQ_68 = torch.einsum('Lc, bLQ->cbQ', yv, A_bLQ_67)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_cbQ_68.permute(2, 1, 0)
            del A_bLQ_67, A_cbQ_68
            A_MQa_69 = torch.einsum('Mb, Qab->MQa', yv, Bvv)
            A_KMQ_71 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KMQ_71[R0:R1, :, :] = torch.einsum('Ka, MQa->KMQ', (yv)[R0:R1, :], A_MQa_69)
            del A_MQa_69
            A_icQ_73 = torch.zeros((nocc, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_cKMQ_72 = torch.einsum('cKM, KMQ->cKMQ', A_cKM_58[:, :, R0:R1], A_KMQ_71[:, R0:R1, :])
                rdm_block = torch.einsum('iMK, cKMQ->icQ', A_iMK_57[:, R0:R1, :], A_cKMQ_72)
                del A_cKMQ_72
                A_icQ_73 += rdm_block
                del rdm_block
            del A_KMQ_71
            D_Q[Q0:Q1, o, v] += 2.0 * A_icQ_73.permute(2, 0, 1)
            del A_icQ_73
            A_abQ_76 = torch.zeros((nvir, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NbLQ_75 = torch.einsum('NbL, NLQ->NbLQ', A_NbL_64[R0:R1, :, :], (A_KQN_65.permute(2, 0, 1))[R0:R1, :, :])
                rdm_block = torch.einsum('aLN, NbLQ->abQ', A_aLN_74[:, :, R0:R1], A_NbLQ_75)
                del A_NbLQ_75
                A_abQ_76 += rdm_block
                del rdm_block
            del A_KQN_65
            D_Q[Q0:Q1, v, v] += 2.0 * A_abQ_76.permute(2, 0, 1)
            del A_abQ_76, Boo, Bov, Bvo, Bvv
        del A_cKM_58, A_Lb_5, A_Kai_6, A_bcK_13, A_LjK_15, A_KiL_21, A_LcK_38, A_bcK_42, A_KaL_44, A_KiL_49, A_iMK_57, A_KLN_62, A_NbL_64, A_aLN_74

        # Terms 5-8; O(N^4)
        A_KbL_7 = yv[:, :, None] * L_KL[:, None, :]
        A_iLa_8 = t1_yv.T[:, :, None] * t1_xo[None, :, :]
        A_cbL_14 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_cbL_14[:, :, R0:R1] = torch.einsum('cK, KbL->cbL', t1_xo.T, A_KbL_7[:, :, R0:R1])
        A_Kai_26 = yv[:, :, None] * xo[:, None, :]
        A_MKN_29 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_27 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_MKN_29[:, R0:R1, :] = torch.einsum('LM, KLN->MKN', Sx, A_KLN_27)
            del A_KLN_27
        A_bNK_33 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bNK_33[:, R0:R1, :] = (A_KbL_7.permute(2, 1, 0)[R0:R1] @ A_MKN_29.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        A_cbK_34 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_cbK_34[:, :, R0:R1] = torch.einsum('cN, bNK->cbK', t1_xo.T, A_bNK_33[:, :, R0:R1])
        del A_bNK_33
        A_MNK_46 = L_KL[:, :, None] * A_MKN_29.transpose(1, 2)
        A_Mbc_53 = yv[:, :, None] * t1_xo[:, None, :]
        A_bcK_60 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_cMK_59 = t1_xo.T[:, :, None] * LT_W[None, :, R0:R1]
            A_bcK_60[:, :, R0:R1] = torch.einsum('Mb, cMK->bcK', yv, A_cMK_59)
            del A_cMK_59
        A_aiM_66 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KiM_65 = xo[:, :, None] * LT_W.T[:, None, R0:R1]
            A_aiM_66[:, :, R0:R1] = torch.einsum('Ka, KiM->aiM', yv, A_KiM_65)
            del A_KiM_65
        A_NKL_72 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KkL_69 = xo[R0:R1, :, None] * T_KL[R0:R1, None, :]
            A_NKL_72[:, R0:R1, :] = torch.einsum('Nk, KkL->NKL', xo, A_KkL_69)
            del A_KkL_69
        A_LiN_71 = xo[:, :, None] * Sy[:, None, :]
        A_iNK_74 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iNK_74[:, R0:R1, :] = (A_LiN_71.permute(2, 1, 0)[R0:R1] @ A_NKL_72.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
        del A_NKL_72
        A_aiN_75 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aiN_75[:, :, R0:R1] = torch.einsum('Ka, iNK->aiN', yv, A_iNK_74[:, R0:R1, :])
        del A_iNK_74, A_LiN_71
        A_MLK_85 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LNK_84 = Sy[R0:R1, :, None] * Sx.T[None, :, :]
            A_MLK_85[:, R0:R1, :] = torch.einsum('MN, LNK->MLK', L_KL, A_LNK_84)
            del A_LNK_84
        A_KLM_86 = T_KL[:, :, None] * A_MLK_85.permute(2, 1, 0)
        del A_MLK_85
        A_MNK_90 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_NiK_92 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LiK_91 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_NiK_92[:, :, R0:R1] = torch.einsum('LN, LiK->NiK', Sy, A_LiK_91)
            del A_LiK_91
        A_MKi_93 = torch.empty((n_amp, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MKi_93[:, R0:R1, :] = (A_MNK_90.permute(2, 0, 1)[R0:R1] @ A_NiK_92.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        del A_MNK_90, A_NiK_92
        A_aMi_94 = torch.empty((nvir, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aMi_94[:, R0:R1, :] = torch.einsum('Ka, MKi->aMi', yv, A_MKi_93[R0:R1, :, :])
        del A_MKi_93
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QbK_9 = torch.einsum('Qbc, cK->QbK', Bvv, t1_xo.T)
            A_LQ_10 = torch.einsum('KbL, QbK->LQ', A_KbL_7, A_QbK_9)
            A_iaQ_11 = torch.einsum('iLa, LQ->iaQ', A_iLa_8, A_LQ_10)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_iaQ_11.permute(2, 0, 1)
            del A_iaQ_11
            A_LQ_13 = torch.einsum('iLa, Qai->LQ', A_iLa_8, Bvo)
            A_Qcb_15 = torch.einsum('LQ, cbL->Qcb', A_LQ_13, A_cbL_14)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_Qcb_15.transpose(1, 2)
            del A_LQ_13, A_Qcb_15
            A_QbL_16 = torch.einsum('Qab, aL->QbL', Bvv, t1_xo.T)
            A_KLQ_17 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_17[:, R0:R1, :] = (A_KbL_7.permute(2, 0, 1)[R0:R1] @ A_QbL_16.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QbL_16
            A_cLQ_18 = torch.einsum('cK, KLQ->cLQ', t1_xo.T, A_KLQ_17)
            del A_KLQ_17
            A_icQ_19 = torch.einsum('iL, cLQ->icQ', t1_yv.T, A_cLQ_18)
            D_Q[Q0:Q1, o, v] += 2.0 * A_icQ_19.permute(2, 0, 1)
            del A_cLQ_18, A_icQ_19
            A_LQc_20 = torch.einsum('iL, Qci->LQc', t1_yv.T, Bvo)
            A_bLQ_21 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bLQ_21[:, R0:R1, :] = (A_cbL_14.permute(2, 1, 0)[R0:R1] @ A_LQc_20.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_LQc_20
            A_abQ_22 = torch.einsum('aL, bLQ->abQ', t1_xo.T, A_bLQ_21)
            D_Q[Q0:Q1, v, v] += 2.0 * A_abQ_22.permute(2, 0, 1)
            del A_bLQ_21, A_abQ_22
            A_MNQ_28 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MNQ_28[:, R0:R1, :] = (A_KbL_7.permute(2, 0, 1)[R0:R1] @ A_QbK_9.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QbK_9
            A_QK_30 = torch.einsum('MNQ, MKN->QK', A_MNQ_28, A_MKN_29)
            del A_MNQ_28
            A_aiQ_31 = torch.einsum('Kai, QK->aiQ', A_Kai_26, A_QK_30)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_31.permute(2, 1, 0)
            del A_QK_30, A_aiQ_31
            A_QK_32 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_26)
            A_Qcb_35 = torch.einsum('QK, cbK->Qcb', A_QK_32, A_cbK_34)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_Qcb_35.transpose(1, 2)
            del A_Qcb_35
            A_KQb_41 = torch.einsum('Ka, Qab->KQb', yv, Bvv)
            A_KcQ_42 = torch.empty((n_amp, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KcQ_42[R0:R1, :, :] = A_cbK_34.permute(2, 0, 1)[R0:R1] @ A_KQb_41.transpose(1, 2)[R0:R1]
            A_icQ_43 = torch.einsum('Ki, KcQ->icQ', xo, A_KcQ_42)
            D_Q[Q0:Q1, o, v] += 2.0 * A_icQ_43.permute(2, 0, 1)
            del A_KcQ_42, A_icQ_43
            A_NQi_44 = torch.einsum('cN, Qci->NQi', t1_xo.T, Bvo)
            A_KNQ_45 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KNQ_45[R0:R1, :, :] = torch.einsum('Ki, NQi->KNQ', (xo)[R0:R1, :], A_NQi_44)
            A_KQM_47 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQM_47[R0:R1, :, :] = A_KNQ_45.transpose(1, 2)[R0:R1] @ A_MNK_46.permute(2, 1, 0)[R0:R1]
            del A_KNQ_45
            A_bKQ_48 = torch.einsum('Mb, KQM->bKQ', yv, A_KQM_47)
            del A_KQM_47
            A_abQ_49 = torch.einsum('Ka, bKQ->abQ', yv, A_bKQ_48)
            D_Q[Q0:Q1, v, v] += 2.0 * A_abQ_49.permute(2, 0, 1)
            del A_bKQ_48, A_abQ_49
            A_QM_54 = torch.einsum('Qbc, Mbc->QM', Bvv, A_Mbc_53)
            A_KQ_55 = LT_W.T @ A_QM_54.T
            del A_QM_54
            A_aiQ_56 = torch.einsum('Kai, KQ->aiQ', A_Kai_26, A_KQ_55)
            D_Q[Q0:Q1, o, v] += 8.0 * A_aiQ_56.permute(2, 1, 0)
            del A_KQ_55, A_aiQ_56
            A_QM_57 = A_QK_32 @ LT_W.T
            del A_QK_32
            A_bcQ_58 = torch.einsum('Mbc, QM->bcQ', A_Mbc_53, A_QM_57)
            D_Q[Q0:Q1, v, v] += 8.0 * A_bcQ_58.permute(2, 0, 1)
            del A_QM_57, A_bcQ_58
            A_KQc_61 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQc_61[R0:R1, :, :] = A_KQb_41[R0:R1] @ A_bcK_60.permute(2, 0, 1)[R0:R1]
            A_iQc_62 = torch.einsum('Ki, KQc->iQc', xo, A_KQc_61)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_iQc_62.permute(1, 0, 2)
            del A_KQc_61, A_iQc_62
            A_MQa_67 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_67[R0:R1, :, :] = A_NQi_44[R0:R1] @ A_aiM_66.permute(2, 1, 0)[R0:R1]
            A_bQa_68 = torch.einsum('Mb, MQa->bQa', yv, A_MQa_67)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_bQa_68.permute(1, 2, 0)
            del A_MQa_67, A_bQa_68
            A_aiQ_77 = torch.einsum('aiN, QN->aiQ', A_aiN_75, A_LQ_10.T)
            del A_LQ_10
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_77.permute(2, 1, 0)
            del A_aiQ_77
            A_QN_81 = torch.einsum('Qai, iNa->QN', Bvo, A_aiN_75.permute(1, 2, 0))
            A_cbQ_82 = torch.einsum('cbN, QN->cbQ', A_cbL_14, A_QN_81)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_cbQ_82.permute(2, 1, 0)
            del A_QN_81, A_cbQ_82
            A_MKQ_83 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MKQ_83[R0:R1, :, :] = torch.einsum('Mb, KQb->MKQ', (yv)[R0:R1, :], A_KQb_41)
            del A_KQb_41
            A_MQL_87 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_87[R0:R1, :, :] = A_MKQ_83.transpose(1, 2)[R0:R1] @ A_KLM_86.permute(2, 0, 1)[R0:R1]
            del A_MKQ_83
            A_cQL_88 = torch.einsum('cM, MQL->cQL', t1_xo.T, A_MQL_87)
            del A_MQL_87
            A_icQ_89 = torch.einsum('Li, cQL->icQ', xo, A_cQL_88)
            D_Q[Q0:Q1, o, v] += 2.0 * A_icQ_89.permute(2, 0, 1)
            del A_cQL_88, A_icQ_89
            A_MQa_95 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_95[R0:R1, :, :] = A_NQi_44[R0:R1] @ A_aMi_94.permute(1, 2, 0)[R0:R1]
            del A_NQi_44
            A_bQa_96 = torch.einsum('Mb, MQa->bQa', yv, A_MQa_95)
            D_Q[Q0:Q1, v, v] += 2.0 * A_bQa_96.permute(1, 2, 0)
            del A_MQa_95, A_bQa_96, Boo, Bov, Bvo, Bvv
        del A_aiN_75, A_cbK_34, A_KbL_7, A_iLa_8, A_cbL_14, A_Kai_26, A_MKN_29, A_MNK_46, A_Mbc_53, A_bcK_60, A_aiM_66, A_KLM_86, A_aMi_94

        # Terms 9-10; O(N^4)
        A_iKN_12 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_8 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_iKN_12[:, R0:R1, :] = torch.einsum('Li, KLN->iKN', xo, A_KLN_8)
            del A_KLN_8
        A_bNK_11 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MbN_9 = yv[:, :, None] * L_KL[:, None, R0:R1]
            A_bNK_11[:, R0:R1, :] = torch.einsum('MbN, KM->bNK', A_MbN_9, Sx)
            del A_MbN_9
        A_cLM_23 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLM_18 = T_KL[:, R0:R1, None] * Sx[:, None, :]
            A_cLM_23[:, R0:R1, :] = torch.einsum('Kc, KLM->cLM', yv, A_KLM_18)
            del A_KLM_18
        A_MkL_20 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NkL_19 = xo[:, :, None] * Sy.T[:, None, R0:R1]
            A_MkL_20[:, :, R0:R1] = torch.einsum('MN, NkL->MkL', L_KL, A_NkL_19)
            del A_NkL_19
        A_aML_21 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aML_21[:, R0:R1, :] = torch.einsum('ak, MkL->aML', t1, A_MkL_20[R0:R1, :, :])
        del A_MkL_20
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_KQb_13 = torch.einsum('Kc, Qbc->KQb', yv, Bvv)
            A_NKQ_14 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NKQ_14[:, R0:R1, :] = (A_bNK_11.permute(2, 1, 0)[R0:R1] @ A_KQb_13.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_iNQ_15 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_iNQ_15[:, R0:R1, :] = (A_iKN_12.permute(2, 0, 1)[R0:R1] @ A_NKQ_14[R0:R1]).permute(1, 0, 2)
            del A_NKQ_14
            A_aiQ_16 = torch.einsum('aN, iNQ->aiQ', t1_xo.T, A_iNQ_15)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_16.permute(2, 1, 0)
            del A_iNQ_15, A_aiQ_16
            A_LQa_22 = torch.einsum('Li, Qai->LQa', xo, Bvo)
            A_MLQ_24 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MLQ_24[:, R0:R1, :] = (A_aML_21.permute(2, 1, 0)[R0:R1] @ A_LQa_22.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_cMQ_25 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_cMQ_25[:, R0:R1, :] = (A_cLM_23.permute(2, 0, 1)[R0:R1] @ A_MLQ_24[R0:R1]).permute(1, 0, 2)
            del A_MLQ_24
            A_bcQ_26 = torch.einsum('Mb, cMQ->bcQ', yv, A_cMQ_25)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_bcQ_26.permute(2, 0, 1)
            del A_cMQ_25, A_bcQ_26
            A_MQL_27 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_27[R0:R1, :, :] = A_KQb_13[R0:R1] @ A_aML_21.permute(1, 0, 2)[R0:R1]
            del A_KQb_13
            A_cLQ_28 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_cLQ_28[:, R0:R1, :] = (A_cLM_23.permute(1, 0, 2)[R0:R1] @ A_MQL_27.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_MQL_27
            A_icQ_29 = torch.einsum('Li, cLQ->icQ', xo, A_cLQ_28)
            D_Q[Q0:Q1, o, v] += 2.0 * A_icQ_29.permute(2, 0, 1)
            del A_cLQ_28, A_icQ_29
            A_LQM_30 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQM_30[R0:R1, :, :] = A_LQa_22[R0:R1] @ A_cLM_23.permute(1, 0, 2)[R0:R1]
            del A_LQa_22
            A_aMQ_31 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aMQ_31[:, R0:R1, :] = (A_aML_21.permute(1, 0, 2)[R0:R1] @ A_LQM_30.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_LQM_30
            A_baQ_32 = torch.einsum('Mb, aMQ->baQ', yv, A_aMQ_31)
            D_Q[Q0:Q1, v, v] += 2.0 * A_baQ_32.permute(2, 1, 0)
            del A_aMQ_31, A_baQ_32
            A_Q_34 = torch.einsum('Qbc, bc->Q', Bvv, l2t2_vv)
            A_aiQ_35 = t1[:, :, None] * A_Q_34[None, None, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_35.permute(2, 1, 0)
            del A_Q_34, A_aiQ_35
            A_Q_36 = torch.einsum('ai, Qai->Q', t1, Bvo)
            A_bcQ_37 = l2t2_vv[:, :, None] * A_Q_36[None, None, :]
            D_Q[Q0:Q1, v, v] += 4.0 * A_bcQ_37.permute(2, 0, 1)
            del A_Q_36, A_bcQ_37
            A_iQb_38 = torch.einsum('ai, Qab->iQb', t1, Bvv)
            A_ciQ_39 = torch.einsum('bc, iQb->ciQ', l2t2_vv, A_iQb_38)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ciQ_39.permute(2, 1, 0)
            del A_iQb_38, A_ciQ_39
            A_aQc_40 = torch.einsum('ai, Qci->aQc', t1, Bvo)
            A_baQ_41 = torch.einsum('bc, aQc->baQ', l2t2_vv, A_aQc_40)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_baQ_41.permute(2, 1, 0)
            del A_aQc_40, A_baQ_41, Boo, Bov, Bvo, Bvv
        del A_bNK_11, A_iKN_12, A_aML_21, A_cLM_23

        # ovvo density contributions
        # Terms 1-4; O(N^4)
        A_Kbj_16 = yv[:, :, None] * xo[:, None, :]
        A_MKN_24 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_22 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_MKN_24[:, R0:R1, :] = torch.einsum('LM, KLN->MKN', Sx, A_KLN_22)
            del A_KLN_22
        A_MaN_23 = yv[:, :, None] * L_KL[:, None, :]
        A_aNK_25 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aNK_25[:, R0:R1, :] = (A_MaN_23.permute(2, 1, 0)[R0:R1] @ A_MKN_24.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        A_iaK_26 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iaK_26[:, :, R0:R1] = torch.einsum('Ni, aNK->iaK', xo, A_aNK_25[:, :, R0:R1])
        del A_aNK_25
        A_KML_34 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNL_32 = L_KL[R0:R1, :, None] * Sy.T[None, :, :]
            A_KML_34[:, R0:R1, :] = torch.einsum('KN, MNL->KML', Sx, A_MNL_32)
            del A_MNL_32
        A_KbL_33 = yv[:, :, None] * T_KL[:, None, :]
        A_NjK_42 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LjK_38 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_NjK_42[:, :, R0:R1] = torch.einsum('LN, LjK->NjK', Sy, A_LjK_38)
            del A_LjK_38
        A_MiN_39 = xo[:, :, None] * L_KL[:, None, :]
        A_KbN_40 = yv[:, :, None] * Sx[:, None, :]
        A_bNj_44 = torch.empty((nvir, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bNj_44[:, R0:R1, :] = (A_KbN_40.permute(2, 1, 0)[R0:R1] @ A_NjK_42.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
        del A_KbN_40, A_NjK_42
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_Q_3 = torch.einsum('bj, Qbj->Q', t1, Bvo)
            A_aiQ_4 = l1[:, :, None] * A_Q_3[None, None, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_4.permute(2, 1, 0)
            del A_Q_3, A_aiQ_4
            A_Q_5 = torch.einsum('ai, Qai->Q', l1, Bvo)
            A_bjQ_6 = t1[:, :, None] * A_Q_5[None, None, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_bjQ_6.permute(2, 1, 0)
            del A_Q_5, A_bjQ_6
            A_QK_17 = torch.einsum('Qbj, Kbj->QK', Bvo, A_Kbj_16)
            A_MQ_18 = LT_W @ A_QK_17.T
            A_aiQ_19 = torch.einsum('Mai, MQ->aiQ', A_Kbj_16, A_MQ_18)
            D_Q[Q0:Q1, o, v] += 8.0 * A_aiQ_19.permute(2, 1, 0)
            del A_MQ_18, A_aiQ_19
            A_KQ_20 = LT_W.T @ A_QK_17.T
            A_bjQ_21 = torch.einsum('Kbj, KQ->bjQ', A_Kbj_16, A_KQ_20)
            D_Q[Q0:Q1, o, v] += 8.0 * A_bjQ_21.permute(2, 1, 0)
            del A_KQ_20, A_bjQ_21
            A_Qia_27 = torch.einsum('QK, iaK->Qia', A_QK_17, A_iaK_26)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qia_27
            del A_QK_17, A_Qia_27
            A_QaN_28 = torch.einsum('Qai, Ni->QaN', Bvo, xo)
            A_MNQ_29 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MNQ_29[:, R0:R1, :] = (A_MaN_23.permute(2, 0, 1)[R0:R1] @ A_QaN_28.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            A_KQ_30 = torch.einsum('MKN, MNQ->KQ', A_MKN_24, A_MNQ_29)
            del A_MNQ_29
            A_bjQ_31 = torch.einsum('Kbj, KQ->bjQ', A_Kbj_16, A_KQ_30)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_bjQ_31.permute(2, 1, 0)
            del A_KQ_30, A_bjQ_31
            A_QLK_35 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QLK_35[:, R0:R1, :] = (A_QaN_28.permute(2, 0, 1)[R0:R1] @ A_KbL_33.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QaN_28
            A_MQ_36 = torch.einsum('KML, QLK->MQ', A_KML_34, A_QLK_35)
            del A_QLK_35
            A_aiQ_37 = torch.einsum('Mai, MQ->aiQ', A_Kbj_16, A_MQ_36)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_37.permute(2, 1, 0)
            del A_MQ_36, A_aiQ_37
            A_QiM_41 = torch.einsum('Qai, Ma->QiM', Bvo, yv)
            A_NQ_43 = torch.einsum('MiN, QiM->NQ', A_MiN_39, A_QiM_41)
            del A_QiM_41
            A_Qbj_45 = torch.einsum('NQ, bNj->Qbj', A_NQ_43, A_bNj_44)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qbj_45.transpose(1, 2)
            del A_NQ_43, A_Qbj_45, Boo, Bov, Bvo, Bvv
        del A_Kbj_16, A_MaN_23, A_MKN_24, A_iaK_26, A_KbL_33, A_KML_34, A_MiN_39, A_bNj_44

        # Terms 5-7; O(N^4)
        A_LbM_16 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KbM_15 = yv[:, :, None] * Sx[:, None, R0:R1]
            A_LbM_16[:, :, R0:R1] = torch.einsum('KL, KbM->LbM', T_KL, A_KbM_15)
            del A_KbM_15
        A_MiL_18 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NiL_17 = xo[:, :, None] * Sy.T[:, None, R0:R1]
            A_MiL_18[:, :, R0:R1] = torch.einsum('MN, NiL->MiL', L_KL, A_NiL_17)
            del A_NiL_17
        A_Kai_25 = yv[:, :, None] * xo[:, None, :]
        A_KLb_26 = L_KL[:, :, None] * t1_xo[None, :, :]
        A_jKb_31 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jKb_31[:, R0:R1, :] = torch.einsum('Lj, KLb->jKb', t1_yv, A_KLb_26[R0:R1, :, :])
        A_LiK_33 = xo[:, :, None] * L_KL.T[:, None, :]
        A_jiK_35 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jiK_35[:, :, R0:R1] = torch.einsum('Lj, LiK->jiK', t1_yv, A_LiK_33[:, :, R0:R1])
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_KQj_5 = torch.einsum('Kb, Qbj->KQj', yv, Bvo)
            A_LKQ_6 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_6[R0:R1, :, :] = torch.einsum('Lj, KQj->LKQ', (xo)[R0:R1, :], A_KQj_5)
            A_KLQ_7 = T_KL[:, :, None] * A_LKQ_6.permute(1, 0, 2)
            del A_LKQ_6
            A_KQN_9 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_9[R0:R1, :, :] = torch.einsum('KLQ, LN->KQN', A_KLQ_7[R0:R1, :, :], Sy)
            del A_KLQ_7
            A_QNM_11 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QNM_11[:, R0:R1, :] = torch.einsum('KQN, KM->QNM', A_KQN_9[:, :, R0:R1], Sx)
            del A_KQN_9
            A_MNQ_12 = L_KL[:, :, None] * A_QNM_11.permute(2, 1, 0)
            del A_QNM_11
            A_iMQ_13 = torch.einsum('Ni, MNQ->iMQ', xo, A_MNQ_12)
            del A_MNQ_12
            A_aiQ_14 = torch.einsum('Ma, iMQ->aiQ', yv, A_iMQ_13)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aiQ_14.permute(2, 1, 0)
            del A_iMQ_13, A_aiQ_14
            A_MQL_19 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_19[R0:R1, :, :] = A_KQj_5[R0:R1] @ A_MiL_18[R0:R1]
            A_LbQ_20 = torch.empty((n_amp, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LbQ_20[R0:R1, :, :] = A_LbM_16[R0:R1] @ A_MQL_19.permute(2, 0, 1)[R0:R1]
            del A_MQL_19
            A_jbQ_21 = torch.einsum('Lj, LbQ->jbQ', xo, A_LbQ_20)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jbQ_21.permute(2, 0, 1)
            del A_LbQ_20, A_jbQ_21
            A_QbL_27 = torch.einsum('Qbj, Lj->QbL', Bvo, t1_yv)
            A_KQ_28 = torch.einsum('KLb, QbL->KQ', A_KLb_26, A_QbL_27)
            del A_QbL_27
            A_aiQ_29 = torch.einsum('Kai, KQ->aiQ', A_Kai_25, A_KQ_28)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_29.permute(2, 1, 0)
            del A_KQ_28, A_aiQ_29
            A_QK_30 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_25)
            A_Qjb_32 = torch.einsum('QK, jKb->Qjb', A_QK_30, A_jKb_31)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qjb_32
            del A_QK_30, A_Qjb_32
            A_QjK_34 = torch.einsum('Qbj, Kb->QjK', Bvo, t1_xo)
            A_QKi_36 = torch.empty((Q1 - Q0, n_amp, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QKi_36[:, R0:R1, :] = (A_QjK_34.permute(2, 0, 1)[R0:R1] @ A_jiK_35.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_QjK_34
            A_aQi_37 = torch.einsum('Ka, QKi->aQi', yv, A_QKi_36)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aQi_37.permute(1, 2, 0)
            del A_QKi_36, A_aQi_37
            A_KQL_38 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQL_38[R0:R1, :, :] = A_KQj_5[R0:R1] @ A_LiK_33.permute(2, 1, 0)[R0:R1]
            del A_KQj_5
            A_bQL_39 = torch.einsum('Kb, KQL->bQL', t1_xo, A_KQL_38)
            del A_KQL_38
            A_jbQ_40 = torch.einsum('Lj, bQL->jbQ', t1_yv, A_bQL_39)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jbQ_40.permute(2, 0, 1)
            del A_bQL_39, A_jbQ_40, Boo, Bov, Bvo, Bvv
        del A_LbM_16, A_MiL_18, A_Kai_25, A_KLb_26, A_jKb_31, A_LiK_33, A_jiK_35

        # oovv density contributions
        # Terms 1-4; O(N^4)
        A_aNK_25 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_22 = L_KL[:, R0:R1, None] * Sx.T[:, None, :]
            A_aNK_25[:, R0:R1, :] = torch.einsum('Ma, MNK->aNK', yv, A_MNK_22)
            del A_MNK_22
        A_NiK_26 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LiK_23 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_NiK_26[:, :, R0:R1] = torch.einsum('LN, LiK->NiK', Sy, A_LiK_23)
            del A_LiK_23
        A_MKN_31 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_30 = T_KL[R0:R1, :, None] * Sy[None, :, :]
            A_MKN_31[:, R0:R1, :] = torch.einsum('LM, KLN->MKN', Sx, A_KLN_30)
            del A_KLN_30
        A_MNK_32 = L_KL[:, :, None] * A_MKN_31.transpose(1, 2)
        del A_MKN_31
        A_ibM_48 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KbM_47 = yv[:, :, None] * LT_W.T[:, None, R0:R1]
            A_ibM_48[:, :, R0:R1] = torch.einsum('Ki, KbM->ibM', xo, A_KbM_47)
            del A_KbM_47
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_iQa_3 = torch.einsum('bi, Qab->iQa', t1, Bvv)
            A_jiQ_4 = torch.einsum('aj, iQa->jiQ', l1, A_iQa_3)
            D_Q[Q0:Q1, o, o] -= 2.0 * A_jiQ_4.permute(2, 1, 0)
            del A_iQa_3, A_jiQ_4
            A_bQj_6 = torch.einsum('bi, Qij->bQj', t1, Boo)
            A_abQ_7 = torch.einsum('aj, bQj->abQ', l1, A_bQj_6)
            D_Q[Q0:Q1, v, v] -= 2.0 * A_abQ_7.permute(2, 0, 1)
            del A_bQj_6, A_abQ_7
            A_QaK_12 = torch.einsum('Qab, Kb->QaK', Bvv, yv)
            A_MQK_13 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQK_13[R0:R1, :, :] = torch.einsum('Ma, QaK->MQK', (yv)[R0:R1, :], A_QaK_12)
            del A_QaK_12
            A_MQK_15 = A_MQK_13 * Sx.T[:, None, :]
            A_NQK_16 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NQK_16[R0:R1, :, :] = torch.einsum('MN, MQK->NQK', (L_KL)[:, R0:R1], A_MQK_15)
            del A_MQK_15
            A_LNQ_17 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LNQ_17[R0:R1, :, :] = torch.einsum('KL, NQK->LNQ', (T_KL)[:, R0:R1], A_NQK_16)
            del A_NQK_16
            A_LNQ_19 = A_LNQ_17 * Sy[:, :, None]
            del A_LNQ_17
            A_jLQ_20 = torch.einsum('Nj, LNQ->jLQ', xo, A_LNQ_19)
            del A_LNQ_19
            A_ijQ_21 = torch.einsum('Li, jLQ->ijQ', xo, A_jLQ_20)
            D_Q[Q0:Q1, o, o] -= 4.0 * A_ijQ_21.permute(2, 0, 1)
            del A_jLQ_20, A_ijQ_21
            A_QiN_24 = torch.einsum('Qij, Nj->QiN', Boo, xo)
            A_QNK_27 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QNK_27[:, R0:R1, :] = (A_QiN_24.permute(2, 0, 1)[R0:R1] @ A_NiK_26[R0:R1]).permute(1, 0, 2)
            A_aKQ_28 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aKQ_28[:, R0:R1, :] = (A_aNK_25.permute(2, 0, 1)[R0:R1] @ A_QNK_27.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_QNK_27
            A_baQ_29 = torch.einsum('Kb, aKQ->baQ', yv, A_aKQ_28)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_baQ_29.permute(2, 1, 0)
            del A_aKQ_28, A_baQ_29
            A_QKN_33 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QKN_33[:, R0:R1, :] = (A_MQK_13.permute(2, 1, 0)[R0:R1] @ A_MNK_32.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            A_jQK_34 = torch.einsum('Nj, QKN->jQK', xo, A_QKN_33)
            del A_QKN_33
            A_ijQ_35 = torch.einsum('Ki, jQK->ijQ', xo, A_jQK_34)
            D_Q[Q0:Q1, o, o] += 2.0 * A_ijQ_35.permute(2, 0, 1)
            del A_jQK_34, A_ijQ_35
            A_QjK_36 = torch.einsum('Qij, Ki->QjK', Boo, xo)
            A_NQK_37 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NQK_37[R0:R1, :, :] = torch.einsum('Nj, QjK->NQK', (xo)[R0:R1, :], A_QjK_36)
            del A_QjK_36
            A_MKQ_38 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MKQ_38[:, R0:R1, :] = (A_MNK_32.permute(2, 0, 1)[R0:R1] @ A_NQK_37.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_NQK_37
            A_bMQ_39 = torch.einsum('Kb, MKQ->bMQ', yv, A_MKQ_38)
            del A_MKQ_38
            A_abQ_40 = torch.einsum('Ma, bMQ->abQ', yv, A_bMQ_39)
            D_Q[Q0:Q1, v, v] += 2.0 * A_abQ_40.permute(2, 0, 1)
            del A_bMQ_39, A_abQ_40
            A_MQK_44 = A_MQK_13 * LT_W[:, None, :]
            del A_MQK_13
            A_jQK_45 = torch.einsum('Mj, MQK->jQK', xo, A_MQK_44)
            del A_MQK_44
            A_ijQ_46 = torch.einsum('Ki, jQK->ijQ', xo, A_jQK_45)
            D_Q[Q0:Q1, o, o] -= 4.0 * A_ijQ_46.permute(2, 0, 1)
            del A_jQK_45, A_ijQ_46
            A_QMb_49 = torch.empty((Q1 - Q0, n_amp, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QMb_49[:, R0:R1, :] = (A_QiN_24.permute(2, 0, 1)[R0:R1] @ A_ibM_48.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_QiN_24
            A_aQb_50 = torch.einsum('Ma, QMb->aQb', yv, A_QMb_49)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_aQb_50.permute(1, 0, 2)
            del A_QMb_49, A_aQb_50, Boo, Bov, Bvo, Bvv
        del A_aNK_25, A_NiK_26, A_MNK_32, A_ibM_48

        # Terms 5-7; O(N^4)
        A_MKL_10 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KNL_9 = Sx[R0:R1, :, None] * Sy.T[None, :, :]
            A_MKL_10[:, R0:R1, :] = torch.einsum('MN, KNL->MKL', L_KL, A_KNL_9)
            del A_KNL_9
        A_KLM_11 = T_KL[:, :, None] * A_MKL_10.permute(1, 2, 0)
        del A_MKL_10
        A_MNK_16 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_NiK_19 = torch.empty((n_amp, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LiK_17 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_NiK_19[:, :, R0:R1] = torch.einsum('LN, LiK->NiK', Sy, A_LiK_17)
            del A_LiK_17
        A_MKi_20 = torch.empty((n_amp, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MKi_20[:, R0:R1, :] = (A_MNK_16.permute(2, 0, 1)[R0:R1] @ A_NiK_19.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        del A_MNK_16, A_NiK_19
        A_KaL_27 = yv[:, :, None] * L_KL[:, None, :]
        A_Lji_28 = xo[:, :, None] * t1_yv[:, None, :]
        A_baL_33 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_baL_33[:, :, R0:R1] = torch.einsum('Kb, KaL->baL', t1_xo, A_KaL_27[:, :, R0:R1])
        A_bcK_37 = torch.empty((nvir, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LcK_35 = yv[:, :, None] * L_KL.T[:, None, R0:R1]
            A_bcK_37[:, :, R0:R1] = torch.einsum('Lb, LcK->bcK', t1_xo, A_LcK_35)
            del A_LcK_35
        A_bKi_42 = torch.empty((nvir, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLi_41 = L_KL[R0:R1, :, None] * t1_yv[None, :, :]
            A_bKi_42[:, R0:R1, :] = torch.einsum('Lb, KLi->bKi', t1_xo, A_KLi_41)
            del A_KLi_41
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_KQa_5 = torch.einsum('Kb, Qab->KQa', yv, Bvv)
            A_MKQ_6 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MKQ_6[R0:R1, :, :] = torch.einsum('Ma, KQa->MKQ', (yv)[R0:R1, :], A_KQa_5)
            del A_KQa_5
            A_MQL_12 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_12[R0:R1, :, :] = A_MKQ_6.transpose(1, 2)[R0:R1] @ A_KLM_11.permute(2, 0, 1)[R0:R1]
            del A_MKQ_6
            A_jQL_13 = torch.einsum('Mj, MQL->jQL', xo, A_MQL_12)
            del A_MQL_12
            A_ijQ_14 = torch.einsum('Li, jQL->ijQ', xo, A_jQL_13)
            D_Q[Q0:Q1, o, o] += 2.0 * A_ijQ_14.permute(2, 0, 1)
            del A_jQL_13, A_ijQ_14
            A_MQi_18 = torch.einsum('Mj, Qij->MQi', xo, Boo)
            A_MQK_21 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQK_21[R0:R1, :, :] = A_MQi_18[R0:R1] @ A_MKi_20.transpose(1, 2)[R0:R1]
            A_bMQ_22 = torch.einsum('Kb, MQK->bMQ', yv, A_MQK_21)
            del A_MQK_21
            A_abQ_23 = torch.einsum('Ma, bMQ->abQ', yv, A_bMQ_22)
            D_Q[Q0:Q1, v, v] += 2.0 * A_abQ_23.permute(2, 0, 1)
            del A_bMQ_22, A_abQ_23
            A_QaK_29 = torch.einsum('Qab, Kb->QaK', Bvv, t1_xo)
            A_LQ_30 = torch.einsum('KaL, QaK->LQ', A_KaL_27, A_QaK_29)
            del A_QaK_29
            A_jiQ_31 = torch.einsum('Lji, LQ->jiQ', A_Lji_28, A_LQ_30)
            D_Q[Q0:Q1, o, o] -= 4.0 * A_jiQ_31.permute(2, 1, 0)
            del A_LQ_30, A_jiQ_31
            A_QL_32 = torch.einsum('Qij, Lji->QL', Boo, A_Lji_28)
            A_Qba_34 = torch.einsum('QL, baL->Qba', A_QL_32, A_baL_33)
            D_Q[Q0:Q1, v, v] -= 4.0 * A_Qba_34.transpose(1, 2)
            del A_QL_32, A_Qba_34
            A_KQb_36 = torch.einsum('Ka, Qab->KQb', yv, Bvv)
            A_KQc_38 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQc_38[R0:R1, :, :] = A_KQb_36[R0:R1] @ A_bcK_37.permute(2, 0, 1)[R0:R1]
            del A_KQb_36
            A_jQc_39 = torch.einsum('Kj, KQc->jQc', xo, A_KQc_38)
            del A_KQc_38
            A_ijQ_40 = torch.einsum('ci, jQc->ijQ', t1, A_jQc_39)
            D_Q[Q0:Q1, o, o] += 2.0 * A_ijQ_40.permute(2, 0, 1)
            del A_jQc_39, A_ijQ_40
            A_KQb_43 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQb_43[R0:R1, :, :] = A_MQi_18[R0:R1] @ A_bKi_42.permute(1, 2, 0)[R0:R1]
            del A_MQi_18
            A_aQb_44 = torch.einsum('Ka, KQb->aQb', yv, A_KQb_43)
            D_Q[Q0:Q1, v, v] += 2.0 * A_aQb_44.permute(1, 0, 2)
            del A_KQb_43, A_aQb_44, Boo, Bov, Bvo, Bvv
        del A_KLM_11, A_MKi_20, A_KaL_27, A_Lji_28, A_baL_33, A_bcK_37, A_bKi_42

        # ovov density contributions
        # Terms 1-4; O(N^4)
        A_Kai_4 = yv[:, :, None] * xo[:, None, :]
        A_LbK_5 = yv[:, :, None] * L_KL.T[:, None, :]
        A_jbK_10 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jbK_10[:, :, R0:R1] = torch.einsum('Lj, LbK->jbK', xo, A_LbK_5[:, :, R0:R1])
        A_LbK_20 = yv[:, :, None] * T_KL.T[:, None, :]
        A_jbK_23 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jbK_23[:, :, R0:R1] = torch.einsum('Lj, LbK->jbK', xo, A_LbK_20[:, :, R0:R1])
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_LQb_6 = torch.einsum('Lj, Qbj->LQb', xo, Bvo)
            A_KQ_7 = torch.einsum('LbK, LQb->KQ', A_LbK_5, A_LQb_6)
            A_aiQ_8 = torch.einsum('Kai, KQ->aiQ', A_Kai_4, A_KQ_7)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aiQ_8.permute(2, 1, 0)
            del A_KQ_7, A_aiQ_8
            A_QK_9 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_4)
            A_Qjb_11 = torch.einsum('QK, jbK->Qjb', A_QK_9, A_jbK_10)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qjb_11
            del A_Qjb_11
            A_KQj_14 = torch.empty((n_amp, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQj_14[R0:R1, :, :] = A_LQb_6[R0:R1] @ A_jbK_10.permute(2, 1, 0)[R0:R1]
            A_aQj_15 = torch.einsum('Ka, KQj->aQj', yv, A_KQj_14)
            D_Q[Q0:Q1, o, v] -= A_aQj_15.permute(1, 2, 0)
            del A_KQj_14, A_aQj_15
            A_KQj_16 = torch.einsum('Ka, Qaj->KQj', yv, Bvo)
            A_bKQ_17 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bKQ_17[:, R0:R1, :] = (A_jbK_10.permute(2, 1, 0)[R0:R1] @ A_KQj_16.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_ibQ_18 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_17)
            D_Q[Q0:Q1, o, v] -= A_ibQ_18.permute(2, 0, 1)
            del A_bKQ_17, A_ibQ_18
            A_QK_21 = torch.einsum('LQb, LbK->QK', A_LQb_6, A_LbK_20)
            A_aiQ_22 = torch.einsum('Kai, QK->aiQ', A_Kai_4, A_QK_21)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aiQ_22.permute(2, 1, 0)
            del A_QK_21, A_aiQ_22
            A_Qjb_24 = torch.einsum('QK, jbK->Qjb', A_QK_9, A_jbK_23)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qjb_24
            del A_QK_9, A_Qjb_24
            A_KQj_27 = torch.empty((n_amp, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQj_27[R0:R1, :, :] = A_LQb_6[R0:R1] @ A_jbK_23.permute(2, 1, 0)[R0:R1]
            del A_LQb_6
            A_aQj_28 = torch.einsum('Ka, KQj->aQj', yv, A_KQj_27)
            D_Q[Q0:Q1, o, v] -= A_aQj_28.permute(1, 2, 0)
            del A_KQj_27, A_aQj_28
            A_KQb_29 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQb_29[R0:R1, :, :] = A_KQj_16[R0:R1] @ A_jbK_23.permute(2, 0, 1)[R0:R1]
            del A_KQj_16
            A_iQb_30 = torch.einsum('Ki, KQb->iQb', xo, A_KQb_29)
            D_Q[Q0:Q1, o, v] -= A_iQb_30.permute(1, 0, 2)
            del A_KQb_29, A_iQb_30
            A_Q_32 = torch.einsum('Qbj, bj->Q', Bvo, t1)
            A_aiQ_33 = t1[:, :, None] * A_Q_32[None, None, :]
            D_Q[Q0:Q1, o, v] += 2.0 * A_aiQ_33.permute(2, 1, 0)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aiQ_33.permute(2, 1, 0)
            del A_aiQ_33
            A_Qba_34 = torch.einsum('Qbi, ai->Qba', Bvo, t1)
            A_jQa_35 = torch.einsum('bj, Qba->jQa', t1, A_Qba_34)
            D_Q[Q0:Q1, o, v] -= A_jQa_35.permute(1, 0, 2)
            del A_Qba_34
            D_Q[Q0:Q1, o, v] -= A_jQa_35.permute(1, 0, 2)
            del A_jQa_35
            A_Qai_39 = A_Q_32[:, None, None] * l1t2_vo[None, :, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_Qai_39.transpose(1, 2)
            del A_Q_32, A_Qai_39
            A_Q_40 = torch.einsum('Qai, ai->Q', Bvo, l1t2_vo)
            A_bjQ_41 = t1[:, :, None] * A_Q_40[None, None, :]
            D_Q[Q0:Q1, o, v] += 4.0 * A_bjQ_41.permute(2, 1, 0)
            del A_Q_40, A_bjQ_41
            A_Qba_42 = torch.einsum('Qbi, ai->Qba', Bvo, l1t2_vo)
            A_jQa_43 = torch.einsum('bj, Qba->jQa', t1, A_Qba_42)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_jQa_43.permute(1, 0, 2)
            del A_Qba_42, A_jQa_43
            A_Qji_44 = torch.einsum('Qaj, ai->Qji', Bvo, l1t2_vo)
            A_bQi_45 = torch.einsum('bj, Qji->bQi', t1, A_Qji_44)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_bQi_45.permute(1, 2, 0)
            del A_Qji_44, A_bQi_45, Boo, Bov, Bvo, Bvv
        del A_jbK_10, A_jbK_23, A_Kai_4, A_LbK_5, A_LbK_20

        # Terms 5-8; O(N^5)
        A_Lj_7 = xo @ t1l1_oo.T
        A_Kai_8 = yv[:, :, None] * xo[:, None, :]
        A_LbK_9 = yv[:, :, None] * T_KL.T[:, None, :]
        A_jbK_14 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jbK_14[:, :, R0:R1] = torch.einsum('Lj, LbK->jbK', A_Lj_7, A_LbK_9[:, :, R0:R1])
        A_LkK_16 = xo[:, :, None] * T_KL.T[:, None, :]
        A_jLK_18 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jLK_18[:, R0:R1, :] = torch.einsum('jk, LkK->jLK', t1l1_oo, A_LkK_16[R0:R1, :, :])
        del t1l1_oo
        A_Lb_27 = yv @ t1l1_vv.T
        A_jKb_31 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jKb_31[:, R0:R1, :] = torch.einsum('LjK, Lb->jKb', A_LkK_16[:, :, R0:R1], A_Lb_27)
        A_jb_41 = t1.T @ t1l1_vv.T
        del t1l1_vv
        A_NHL_57 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HGL_53 = L_KL[R0:R1, :, None] * Sx.T[None, :, :]
            A_NHL_57[:, R0:R1, :] = torch.einsum('NG, HGL->NHL', Sy, A_HGL_53)
            del A_HGL_53
        A_HaL_56 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KaL_54 = yv[:, :, None] * T_KL[:, None, R0:R1]
            A_HaL_56[:, :, R0:R1] = torch.einsum('KH, KaL->HaL', Sx, A_KaL_54)
            del A_KaL_54
        A_MiH_55 = xo[:, :, None] * Sy[:, None, :]
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QbL_10 = torch.einsum('Qbj, Lj->QbL', Bvo, A_Lj_7)
            A_KQ_11 = torch.einsum('LbK, QbL->KQ', A_LbK_9, A_QbL_10)
            del A_QbL_10
            A_aiQ_12 = torch.einsum('Kai, KQ->aiQ', A_Kai_8, A_KQ_11)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_12.permute(2, 1, 0)
            del A_KQ_11, A_aiQ_12
            A_QK_13 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_8)
            A_Qjb_15 = torch.einsum('QK, jbK->Qjb', A_QK_13, A_jbK_14)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qjb_15
            del A_Qjb_15
            A_KQb_17 = torch.einsum('Ki, Qbi->KQb', xo, Bvo)
            A_KQj_20 = torch.empty((n_amp, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQj_20[R0:R1, :, :] = A_KQb_17[R0:R1] @ A_jbK_14.permute(2, 1, 0)[R0:R1]
            A_aQj_21 = torch.einsum('Ka, KQj->aQj', yv, A_KQj_20)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aQj_21.permute(1, 2, 0)
            del A_KQj_20, A_aQj_21
            A_KQj_22 = torch.einsum('Ka, Qaj->KQj', yv, Bvo)
            A_LKQ_23 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_23[:, R0:R1, :] = (A_jLK_18.permute(2, 1, 0)[R0:R1] @ A_KQj_22.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_bKQ_24 = torch.einsum('Lb, LKQ->bKQ', yv, A_LKQ_23)
            del A_LKQ_23
            A_ibQ_25 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_24)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_25.permute(2, 0, 1)
            del A_bKQ_24, A_ibQ_25
            A_QjL_28 = torch.einsum('Qbj, Lb->QjL', Bvo, A_Lb_27)
            A_KQ_29 = torch.einsum('LjK, QjL->KQ', A_LkK_16, A_QjL_28)
            del A_QjL_28
            A_aiQ_30 = torch.einsum('Kai, KQ->aiQ', A_Kai_8, A_KQ_29)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_30.permute(2, 1, 0)
            del A_KQ_29, A_aiQ_30
            A_Qjb_32 = torch.einsum('QK, jKb->Qjb', A_QK_13, A_jKb_31)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qjb_32
            del A_QK_13, A_Qjb_32
            A_KQL_33 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQL_33[R0:R1, :, :] = torch.einsum('KQb, Lb->KQL', A_KQb_17[R0:R1, :, :], A_Lb_27)
            del A_KQb_17
            A_jKQ_34 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jKQ_34[:, R0:R1, :] = (A_LkK_16.permute(2, 1, 0)[R0:R1] @ A_KQL_33.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_KQL_33
            A_ajQ_35 = torch.einsum('Ka, jKQ->ajQ', yv, A_jKQ_34)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ajQ_35.permute(2, 1, 0)
            del A_jKQ_34, A_ajQ_35
            A_LKQ_38 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_38[:, R0:R1, :] = (A_LkK_16.permute(2, 0, 1)[R0:R1] @ A_KQj_22.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_bKQ_39 = torch.einsum('bL, LKQ->bKQ', A_Lb_27.T, A_LKQ_38)
            del A_LKQ_38
            A_ibQ_40 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_39)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_40.permute(2, 0, 1)
            del A_bKQ_39, A_ibQ_40
            A_Q_42 = torch.einsum('Qbj, jb->Q', Bvo, A_jb_41)
            A_aiQ_43 = t1[:, :, None] * A_Q_42[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_43.permute(2, 1, 0)
            del A_Q_42, A_aiQ_43
            A_Q_44 = torch.einsum('ai, Qai->Q', t1, Bvo)
            A_jbQ_45 = A_jb_41[:, :, None] * A_Q_44[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_jbQ_45.permute(2, 0, 1)
            del A_Q_44, A_jbQ_45
            A_aQb_46 = torch.einsum('ai, Qbi->aQb', t1, Bvo)
            A_jaQ_47 = torch.einsum('jb, aQb->jaQ', A_jb_41, A_aQb_46)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jaQ_47.permute(2, 0, 1)
            del A_aQb_46, A_jaQ_47
            A_iQj_48 = torch.einsum('ai, Qaj->iQj', t1, Bvo)
            A_biQ_49 = torch.einsum('jb, iQj->biQ', A_jb_41, A_iQj_48)
            D_Q[Q0:Q1, o, v] += 2.0 * A_biQ_49.permute(2, 1, 0)
            del A_iQj_48, A_biQ_49
            A_iaQ_61 = torch.zeros((nocc, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NMLQ_58 = torch.einsum('NjM, LQj->NMLQ', A_LkK_16[:, :, R0:R1], A_KQj_22)
                A_HLMQ_59 = torch.einsum('NHL, NMLQ->HLMQ', A_NHL_57, A_NMLQ_58)
                del A_NMLQ_58
                A_HaMQ_60 = torch.einsum('HaL, HLMQ->HaMQ', A_HaL_56, A_HLMQ_59)
                del A_HLMQ_59
                rdm_block = torch.einsum('MiH, HaMQ->iaQ', A_MiH_55[R0:R1, :, :], A_HaMQ_60)
                del A_HaMQ_60
                A_iaQ_61 += rdm_block
                del rdm_block
            del A_KQj_22
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_61.permute(2, 0, 1)
            del A_iaQ_61
            A_jLQ_65 = torch.zeros((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QaMH_62 = torch.einsum('Qai, MiH->QaMH', Bvo, A_MiH_55[R0:R1, :, :])
                A_HLQM_63 = torch.einsum('HaL, QaMH->HLQM', A_HaL_56, A_QaMH_62)
                del A_QaMH_62
                A_NLQM_64 = torch.einsum('NHL, HLQM->NLQM', A_NHL_57, A_HLQM_63)
                del A_HLQM_63
                rdm_block = torch.einsum('NjM, NLQM->jLQ', A_LkK_16[:, :, R0:R1], A_NLQM_64)
                del A_NLQM_64
                A_jLQ_65 += rdm_block
                del rdm_block

            A_bjQ_66 = torch.einsum('Lb, jLQ->bjQ', yv, A_jLQ_65)
            D_Q[Q0:Q1, o, v] += 2.0 * A_bjQ_66.permute(2, 1, 0)
            del A_jLQ_65, A_bjQ_66, Boo, Bov, Bvo, Bvv
        del A_Lb_27, A_jbK_14, A_Lj_7, A_Kai_8, A_LbK_9, A_LkK_16, A_jLK_18, A_jKb_31, A_jb_41, A_MiH_55, A_HaL_56, A_NHL_57
        A_jMG_15 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NjM_11 = xo[:, :, None] * T_KL.T[:, None, R0:R1]
            A_jMG_15[:, R0:R1, :] = torch.einsum('NjM, NG->jMG', A_NjM_11, Sy)
            del A_NjM_11
        A_KHM_14 = Sx[:, :, None] * Sy.T[None, :, :]
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            A_KaL_10 = yv[:, :, None] * T_KL[:, K0:K1][:, None, :]
            A_HGL_13 = L_KL[:, :, None] * Sx[:, K0:K1][None, :, :]
            A_HLjM_18 = torch.einsum('HGL, jMG->HLjM', A_HGL_13, A_jMG_15)
            del A_HGL_13
            A_KMLj_19 = torch.einsum('KHM, HLjM->KMLj', A_KHM_14, A_HLjM_18)
            del A_HLjM_18
            A_aLMj_20 = torch.einsum('KaL, KMLj->aLMj', A_KaL_10, A_KMLj_19)
            del A_KaL_10, A_KMLj_19
            for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
                A_LQi_16 = torch.einsum('Lb, Qbi->LQi', yv[K0:K1, :], Bvo)
                A_MLQ_17 = torch.einsum('Mi, LQi->MLQ', xo, A_LQi_16)
                del A_LQi_16
                A_Qaj_21 = torch.einsum('MLQ, aLMj->Qaj', A_MLQ_17, A_aLMj_20)
                D_Q[Q0:Q1, o, v] -= A_Qaj_21.transpose(1, 2)
                del A_MLQ_17, A_Qaj_21, Boo, Bov, Bvo, Bvv
            del A_aLMj_20
        del A_KHM_14, A_jMG_15
        A_LbK_13 = yv[:, :, None] * T_KL.T[:, None, :]
        A_HGK_14 = L_KL[:, :, None] * Sx.T[:, None, :]
        for K0 in range(0, n_amp, ninterp_block):
            K1 = min(K0 + ninterp_block, n_amp)
            A_MiN_9 = xo[:, :, None] * T_KL[:, K0:K1][:, None, :]
            A_LGN_12 = Sx[:, :, None] * Sy[:, K0:K1][None, :, :]
            A_iNH_16 = torch.einsum('MiN, MH->iNH', A_MiN_9, Sy)
            del A_MiN_9
            A_GNbK_18 = torch.einsum('LGN, LbK->GNbK', A_LGN_12, A_LbK_13)
            del A_LGN_12
            A_HKNb_19 = torch.einsum('HGK, GNbK->HKNb', A_HGK_14, A_GNbK_18)
            del A_GNbK_18
            for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
                A_NQa_15 = torch.einsum('Nj, Qaj->NQa', xo[K0:K1, :], Bvo)
                A_KNQ_17 = torch.einsum('Ka, NQa->KNQ', yv, A_NQa_15)
                del A_NQa_15
                A_NQHb_20 = torch.einsum('KNQ, HKNb->NQHb', A_KNQ_17, A_HKNb_19)
                del A_KNQ_17
                A_iQb_21 = torch.einsum('iNH, NQHb->iQb', A_iNH_16, A_NQHb_20)
                D_Q[Q0:Q1, o, v] -= A_iQb_21.permute(1, 0, 2)
                del A_NQHb_20, A_iQb_21, Boo, Bov, Bvo, Bvv
            del A_iNH_16, A_HKNb_19
        del A_LbK_13, A_HGK_14

        # Terms 9-12; O(N^5)
        A_MNL_8 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_KkL_9 = xo[:, :, None] * T_KL[:, None, :]
        A_MKL_10 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MKL_10[R0:R1, :, :] = torch.einsum('Mk, KkL->MKL', (xo)[R0:R1, :], A_KkL_9)
        A_aML_11 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aML_11[:, R0:R1, :] = torch.einsum('Ka, MKL->aML', yv, A_MKL_10[R0:R1, :, :])
        A_MdL_19 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NdL_18 = yv[:, :, None] * Sx.T[:, None, R0:R1]
            A_MdL_19[:, :, R0:R1] = torch.einsum('MN, NdL->MdL', L_KL, A_NdL_18)
            del A_NdL_18
        A_jML_20 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jML_20[:, R0:R1, :] = torch.einsum('dj, MdL->jML', t1, A_MdL_19[R0:R1, :, :])
        del A_MdL_19
        A_KLN_37 = T_KL[:, :, None] * Sy[None, :, :]
        A_MNK_38 = L_KL[:, :, None] * Sy.T[:, None, :]
        A_aNK_39 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aNK_39[:, R0:R1, :] = torch.einsum('Ma, MNK->aNK', t1_xo, A_MNK_38[:, R0:R1, :])
        A_jKN_47 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jKN_47[:, R0:R1, :] = torch.einsum('Lj, KLN->jKN', xo, A_KLN_37[R0:R1, :, :])
        A_bML_57 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNL_54 = L_KL[R0:R1, :, None] * Sy.T[None, :, :]
            A_bML_57[:, R0:R1, :] = torch.einsum('Nb, MNL->bML', t1_xo, A_MNL_54)
            del A_MNL_54
        A_iLM_55 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iLM_55[:, R0:R1, :] = torch.einsum('KiL, KM->iLM', A_KkL_9[:, :, R0:R1], Sy)
        A_KLa_59 = L_KL[:, :, None] * t1_xo[:, None, :]
        A_Ljb_60 = t1_yv[:, :, None] * t1_xo[:, None, :]
        A_iLa_62 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iLa_62[:, R0:R1, :] = torch.einsum('Ki, KLa->iLa', t1_yv, A_KLa_59[:, R0:R1, :])
        A_KkL_66 = xo[:, :, None] * L_KL[:, None, :]
        A_ikL_67 = torch.empty((nocc, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_ikL_67[:, :, R0:R1] = torch.einsum('Ki, KkL->ikL', t1_yv, A_KkL_66[:, :, R0:R1])
        A_Lj_76 = xo @ l2t2_oo.T
        A_Kai_77 = yv[:, :, None] * xo[:, None, :]
        A_LbK_78 = yv[:, :, None] * T_KL.T[:, None, :]
        A_jbK_83 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jbK_83[:, :, R0:R1] = torch.einsum('Lj, LbK->jbK', A_Lj_76, A_LbK_78[:, :, R0:R1])
        A_LkK_88 = xo[:, :, None] * T_KL.T[:, None, :]
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_LQj_12 = torch.einsum('Lb, Qbj->LQj', yv, Bvo)
            A_NLQ_13 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NLQ_13[R0:R1, :, :] = torch.einsum('Nj, LQj->NLQ', (t1_yv)[R0:R1, :], A_LQj_12)
            A_MLQ_14 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MLQ_14[:, R0:R1, :] = (A_MNL_8.permute(2, 0, 1)[R0:R1] @ A_NLQ_13.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            A_aMQ_15 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aMQ_15[:, R0:R1, :] = (A_aML_11.permute(1, 0, 2)[R0:R1] @ A_MLQ_14[R0:R1]).permute(1, 0, 2)
            del A_MLQ_14
            A_iaQ_16 = torch.einsum('Mi, aMQ->iaQ', t1_yv, A_aMQ_15)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_16.permute(2, 0, 1)
            del A_aMQ_15, A_iaQ_16
            A_MQL_21 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_21[R0:R1, :, :] = A_NLQ_13.transpose(1, 2)[R0:R1] @ A_MKL_10[R0:R1]
            A_jLQ_22 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jLQ_22[:, R0:R1, :] = (A_jML_20.permute(2, 0, 1)[R0:R1] @ A_MQL_21.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_MQL_21
            A_bjQ_23 = torch.einsum('Lb, jLQ->bjQ', yv, A_jLQ_22)
            D_Q[Q0:Q1, o, v] += 2.0 * A_bjQ_23.permute(2, 1, 0)
            del A_jLQ_22, A_bjQ_23
            A_QbM_25 = torch.einsum('Qbi, Mi->QbM', Bvo, t1_yv)
            A_jaQ_30 = torch.zeros((nocc, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LaMQ_29 = torch.einsum('aML, MLQ->LaMQ', A_aML_11[:, R0:R1, :], A_NLQ_13[R0:R1, :, :])
                rdm_block = torch.einsum('jML, LaMQ->jaQ', A_jML_20[:, R0:R1, :], A_LaMQ_29)
                del A_LaMQ_29
                A_jaQ_30 += rdm_block
                del rdm_block
            D_Q[Q0:Q1, o, v] -= A_jaQ_30.permute(2, 0, 1)
            del A_jaQ_30
            A_MLQ_32 = torch.zeros((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LMQN_31 = torch.einsum('KLM, KQN->LMQN', A_MKL_10.permute(1, 2, 0), (A_NLQ_13.permute(1, 2, 0))[:, :, R0:R1])
                rdm_block = torch.einsum('MNL, LMQN->MLQ', A_MNL_8[:, R0:R1, :], A_LMQN_31)
                del A_LMQN_31
                A_MLQ_32 += rdm_block
                del rdm_block
            del A_NLQ_13

            A_bMQ_33 = torch.einsum('Lb, MLQ->bMQ', yv, A_MLQ_32)
            del A_MLQ_32
            A_ibQ_34 = torch.einsum('Mi, bMQ->ibQ', t1_yv, A_bMQ_33)
            D_Q[Q0:Q1, o, v] -= A_ibQ_34.permute(2, 0, 1)
            del A_bMQ_33, A_ibQ_34
            A_LQb_40 = torch.einsum('Lj, Qbj->LQb', xo, Bvo)
            A_NLQ_41 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NLQ_41[R0:R1, :, :] = torch.einsum('Nb, LQb->NLQ', (t1_xo)[R0:R1, :], A_LQb_40)
            del A_LQb_40
            A_KNQ_42 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KNQ_42[:, R0:R1, :] = (A_KLN_37.permute(2, 0, 1)[R0:R1] @ A_NLQ_41[R0:R1]).permute(1, 0, 2)
            A_aKQ_43 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aKQ_43[:, R0:R1, :] = (A_aNK_39.permute(2, 0, 1)[R0:R1] @ A_KNQ_42[R0:R1]).permute(1, 0, 2)
            del A_KNQ_42
            A_iaQ_44 = torch.einsum('Ki, aKQ->iaQ', xo, A_aKQ_43)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_44.permute(2, 0, 1)
            del A_aKQ_43, A_iaQ_44
            A_QiM_45 = torch.einsum('Qai, Ma->QiM', Bvo, t1_xo)
            A_NKQ_48 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NKQ_48[:, R0:R1, :] = (A_MNK_38.permute(2, 1, 0)[R0:R1] @ A_NLQ_41.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            A_jNQ_49 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_jNQ_49[:, R0:R1, :] = (A_jKN_47.permute(2, 0, 1)[R0:R1] @ A_NKQ_48[R0:R1]).permute(1, 0, 2)
            del A_NKQ_48
            A_bjQ_50 = torch.einsum('Nb, jNQ->bjQ', t1_xo, A_jNQ_49)
            D_Q[Q0:Q1, o, v] += 2.0 * A_bjQ_50.permute(2, 1, 0)
            del A_jNQ_49, A_bjQ_50
            A_aLQ_52 = torch.zeros((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLNQ_51 = torch.einsum('KLN, NKQ->KLNQ', A_KLN_37[:, :, R0:R1], A_NLQ_41[R0:R1, :, :])
                rdm_block = torch.einsum('aNK, KLNQ->aLQ', A_aNK_39[:, R0:R1, :], A_KLNQ_51)
                del A_KLNQ_51
                A_aLQ_52 += rdm_block
                del rdm_block

            A_jaQ_53 = torch.einsum('Lj, aLQ->jaQ', xo, A_aLQ_52)
            D_Q[Q0:Q1, o, v] -= A_jaQ_53.permute(2, 0, 1)
            del A_aLQ_52, A_jaQ_53
            A_Qib_58 = torch.zeros((Q1 - Q0, nocc, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQMi_56 = torch.einsum('MLQ, iLM->LQMi', A_NLQ_41[R0:R1, :, :], A_iLM_55[:, :, R0:R1])
                rdm_block = torch.einsum('LQMi, bML->Qib', A_LQMi_56, A_bML_57[:, R0:R1, :])
                del A_LQMi_56
                A_Qib_58 += rdm_block
                del rdm_block
            del A_NLQ_41
            D_Q[Q0:Q1, o, v] -= A_Qib_58
            del A_Qib_58
            A_QL_61 = torch.einsum('Qbj, Ljb->QL', Bvo, A_Ljb_60)
            A_Qia_63 = torch.einsum('QL, iLa->Qia', A_QL_61, A_iLa_62)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qia_63
            del A_QL_61, A_Qia_63
            A_QL_64 = torch.einsum('QaK, KLa->QL', A_QbM_25, A_KLa_59)
            A_jbQ_65 = torch.einsum('Ljb, QL->jbQ', A_Ljb_60, A_QL_64)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jbQ_65.permute(2, 0, 1)
            del A_QL_64, A_jbQ_65
            A_QLk_68 = torch.empty((Q1 - Q0, n_amp, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QLk_68[:, R0:R1, :] = (A_QiM_45.permute(2, 0, 1)[R0:R1] @ A_ikL_67.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_QiM_45
            A_jQk_69 = torch.einsum('Lj, QLk->jQk', t1_yv, A_QLk_68)
            del A_QLk_68
            A_ajQ_70 = torch.einsum('ak, jQk->ajQ', t1, A_jQk_69)
            D_Q[Q0:Q1, o, v] -= A_ajQ_70.permute(2, 1, 0)
            del A_jQk_69, A_ajQ_70
            A_kQL_71 = torch.einsum('ak, QaL->kQL', t1, A_QbM_25)
            del A_QbM_25
            A_KLQ_72 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_72[:, R0:R1, :] = (A_KkL_66.permute(2, 0, 1)[R0:R1] @ A_kQL_71.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_kQL_71
            A_iLQ_73 = torch.einsum('Ki, KLQ->iLQ', t1_yv, A_KLQ_72)
            del A_KLQ_72
            A_biQ_74 = torch.einsum('Lb, iLQ->biQ', t1_xo, A_iLQ_73)
            D_Q[Q0:Q1, o, v] -= A_biQ_74.permute(2, 1, 0)
            del A_iLQ_73, A_biQ_74
            A_QbL_79 = torch.einsum('Qbj, Lj->QbL', Bvo, A_Lj_76)
            A_KQ_80 = torch.einsum('LbK, QbL->KQ', A_LbK_78, A_QbL_79)
            del A_QbL_79
            A_aiQ_81 = torch.einsum('Kai, KQ->aiQ', A_Kai_77, A_KQ_80)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_81.permute(2, 1, 0)
            del A_KQ_80, A_aiQ_81
            A_QK_82 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_77)
            A_Qjb_84 = torch.einsum('QK, jbK->Qjb', A_QK_82, A_jbK_83)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qjb_84
            del A_QK_82, A_Qjb_84
            A_KLQ_85 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KLQ_85[:, R0:R1, :] = (A_KkL_9.permute(2, 0, 1)[R0:R1] @ A_LQj_12.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            A_jKQ_86 = torch.einsum('Lj, KLQ->jKQ', A_Lj_76, A_KLQ_85)
            del A_KLQ_85
            A_ajQ_87 = torch.einsum('Ka, jKQ->ajQ', yv, A_jKQ_86)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ajQ_87.permute(2, 1, 0)
            del A_jKQ_86, A_ajQ_87
            A_KQk_89 = torch.einsum('KQj, jk->KQk', A_LQj_12, l2t2_oo)
            del A_LQj_12
            A_LKQ_90 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_90[:, R0:R1, :] = (A_LkK_88.permute(2, 0, 1)[R0:R1] @ A_KQk_89.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_KQk_89
            A_bKQ_91 = torch.einsum('Lb, LKQ->bKQ', yv, A_LKQ_90)
            del A_LKQ_90
            A_ibQ_92 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_91)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_92.permute(2, 0, 1)
            del A_bKQ_91, A_ibQ_92, Boo, Bov, Bvo, Bvv
        del A_MKL_10, A_aML_11, A_jML_20, A_MNL_8, A_KkL_9, A_KLN_37, A_MNK_38, A_aNK_39, A_jKN_47, A_iLM_55, A_bML_57, A_KLa_59, A_Ljb_60, A_iLa_62, A_KkL_66, A_ikL_67, A_Lj_76, A_Kai_77, A_LbK_78, A_jbK_83, A_LkK_88

        # Terms 13-16; O(N^5)
        A_bj_3 = t1 @ l2t2_oo.T
        A_Lb_16 = yv @ l2t2_vv
        A_Kai_17 = yv[:, :, None] * xo[:, None, :]
        A_LjK_18 = xo[:, :, None] * T_KL.T[:, None, :]
        A_bjK_23 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bjK_23[:, :, R0:R1] = torch.einsum('Lb, LjK->bjK', A_Lb_16, A_LjK_18[:, :, R0:R1])
        A_LcK_25 = yv[:, :, None] * T_KL.T[:, None, :]
        A_jb_34 = t1.T @ l2t2_vv
        A_HGN_43 = L_KL[:, :, None] * Sy.T[:, None, :]
        A_MNG_44 = T_KL[:, :, None] * Sx[:, None, :]
        A_LjG_45 = xo[:, :, None] * Sy[:, None, :]
        A_aLH_46 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aLH_46[:, R0:R1, :] = torch.einsum('Ka, KLH->aLH', yv, A_MNG_44[:, R0:R1, :])
        A_MHL_55 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HGL_52 = L_KL[R0:R1, :, None] * Sy.T[None, :, :]
            A_MHL_55[:, R0:R1, :] = torch.einsum('MG, HGL->MHL', Sx, A_HGL_52)
            del A_HGL_52
        A_MbN_53 = yv[:, :, None] * T_KL[:, None, :]
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_Q_4 = torch.einsum('Qbj, bj->Q', Bvo, A_bj_3)
            A_aiQ_5 = t1[:, :, None] * A_Q_4[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_5.permute(2, 1, 0)
            del A_Q_4, A_aiQ_5
            A_Q_6 = torch.einsum('ai, Qai->Q', t1, Bvo)
            A_bjQ_7 = A_bj_3[:, :, None] * A_Q_6[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_bjQ_7.permute(2, 1, 0)
            del A_bjQ_7
            A_aQb_8 = torch.einsum('ai, Qbi->aQb', t1, Bvo)
            A_jaQ_9 = torch.einsum('bj, aQb->jaQ', A_bj_3, A_aQb_8)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jaQ_9.permute(2, 0, 1)
            del A_jaQ_9
            A_iQj_10 = torch.einsum('ai, Qaj->iQj', t1, Bvo)
            A_biQ_11 = torch.einsum('bj, iQj->biQ', A_bj_3, A_iQj_10)
            D_Q[Q0:Q1, o, v] += 2.0 * A_biQ_11.permute(2, 1, 0)
            del A_biQ_11
            A_QjL_19 = torch.einsum('Qbj, Lb->QjL', Bvo, A_Lb_16)
            A_KQ_20 = torch.einsum('LjK, QjL->KQ', A_LjK_18, A_QjL_19)
            del A_QjL_19
            A_aiQ_21 = torch.einsum('Kai, KQ->aiQ', A_Kai_17, A_KQ_20)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_21.permute(2, 1, 0)
            del A_KQ_20, A_aiQ_21
            A_QK_22 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_17)
            A_Qbj_24 = torch.einsum('QK, bjK->Qbj', A_QK_22, A_bjK_23)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qbj_24.transpose(1, 2)
            del A_QK_22, A_Qbj_24
            A_QbK_26 = torch.einsum('Qbi, Ki->QbK', Bvo, xo)
            A_cQK_27 = torch.einsum('cb, QbK->cQK', l2t2_vv, A_QbK_26)
            A_LKQ_28 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LKQ_28[:, R0:R1, :] = (A_LcK_25.permute(2, 0, 1)[R0:R1] @ A_cQK_27.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_cQK_27
            A_aLQ_29 = torch.einsum('Ka, LKQ->aLQ', yv, A_LKQ_28)
            del A_LKQ_28
            A_jaQ_30 = torch.einsum('Lj, aLQ->jaQ', xo, A_aLQ_29)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jaQ_30.permute(2, 0, 1)
            del A_aLQ_29, A_jaQ_30
            A_QjK_31 = torch.einsum('Qaj, Ka->QjK', Bvo, yv)
            A_bKQ_32 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bKQ_32[:, R0:R1, :] = (A_bjK_23.permute(2, 0, 1)[R0:R1] @ A_QjK_31.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            A_ibQ_33 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_32)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_33.permute(2, 0, 1)
            del A_bKQ_32, A_ibQ_33
            A_Q_35 = torch.einsum('Qbj, jb->Q', Bvo, A_jb_34)
            A_aiQ_36 = t1[:, :, None] * A_Q_35[None, None, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_36.permute(2, 1, 0)
            del A_Q_35, A_aiQ_36
            A_Qjb_37 = A_Q_6[:, None, None] * A_jb_34[None, :, :]
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qjb_37
            del A_Q_6, A_Qjb_37
            A_aQj_38 = torch.einsum('aQb, jb->aQj', A_aQb_8, A_jb_34)
            D_Q[Q0:Q1, o, v] += 2.0 * A_aQj_38.permute(1, 2, 0)
            del A_aQb_8, A_aQj_38
            A_iQb_39 = torch.einsum('iQj, jb->iQb', A_iQj_10, A_jb_34)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iQb_39.permute(1, 0, 2)
            del A_iQj_10, A_iQb_39
            A_aNQ_50 = torch.zeros((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QjNG_47 = torch.einsum('QjM, MNG->QjNG', A_QjK_31, A_MNG_44[:, R0:R1, :])
                A_LGQN_48 = torch.einsum('LjG, QjNG->LGQN', A_LjG_45, A_QjNG_47)
                del A_QjNG_47
                A_HNLQ_49 = torch.einsum('HGN, LGQN->HNLQ', A_HGN_43[:, :, R0:R1], A_LGQN_48)
                del A_LGQN_48
                rdm_block = torch.einsum('aLH, HNLQ->aNQ', A_aLH_46, A_HNLQ_49)
                del A_HNLQ_49
                A_aNQ_50[:, R0:R1, :] += rdm_block
                del rdm_block

            A_iaQ_51 = torch.einsum('Ni, aNQ->iaQ', xo, A_aNQ_50)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_51.permute(2, 0, 1)
            del A_aNQ_50, A_iaQ_51
            A_KQN_54 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_54[R0:R1, :, :] = torch.einsum('Ka, QaN->KQN', (yv)[R0:R1, :], A_QbK_26)
            del A_QbK_26
            A_bLQ_59 = torch.zeros((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NHKQ_56 = torch.einsum('NH, KQN->NHKQ', (Sy)[R0:R1, :], A_KQN_54[:, :, R0:R1])
                A_LHNQ_57 = torch.einsum('KLH, NHKQ->LHNQ', A_MNG_44, A_NHKQ_56)
                del A_NHKQ_56
                A_MLNQ_58 = torch.einsum('MHL, LHNQ->MLNQ', A_MHL_55, A_LHNQ_57)
                del A_LHNQ_57
                rdm_block = torch.einsum('MbN, MLNQ->bLQ', A_MbN_53[:, :, R0:R1], A_MLNQ_58)
                del A_MLNQ_58
                A_bLQ_59 += rdm_block
                del rdm_block

            A_jbQ_60 = torch.einsum('Lj, bLQ->jbQ', xo, A_bLQ_59)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jbQ_60.permute(2, 0, 1)
            del A_bLQ_59, A_jbQ_60, A_QjK_31
            A_MNQ_66 = T_KL[:, :, None] * A_KQN_54.permute(0, 2, 1)
            del A_KQN_54
            A_HMQ_67 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_HMQ_67[R0:R1, :, :] = torch.einsum('NH, MNQ->HMQ', (Sy)[:, R0:R1], A_MNQ_66)
            del A_MNQ_66
            A_HLQ_68 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_HLQ_68[R0:R1, :, :] = A_MHL_55.permute(1, 2, 0)[R0:R1] @ A_HMQ_67[R0:R1]
            A_LaQ_69 = torch.empty((n_amp, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LaQ_69[R0:R1, :, :] = A_aLH_46.permute(1, 0, 2)[R0:R1] @ A_HLQ_68.permute(1, 0, 2)[R0:R1]
            del A_HLQ_68
            A_jaQ_70 = torch.einsum('Lj, LaQ->jaQ', xo, A_LaQ_69)
            D_Q[Q0:Q1, o, v] -= A_jaQ_70.permute(2, 0, 1)
            del A_LaQ_69, A_jaQ_70
            A_HGQ_71 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_HGQ_71[R0:R1, :, :] = torch.einsum('KH, GKQ->HGQ', (Sx)[:, R0:R1], A_HMQ_67)
            del A_HMQ_67
            A_HGQ_72 = L_KL[:, :, None] * A_HGQ_71
            del A_HGQ_71
            A_MHQ_73 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MHQ_73[R0:R1, :, :] = torch.einsum('MG, HGQ->MHQ', (Sx)[R0:R1, :], A_HGQ_72)
            del A_HGQ_72
            A_NMQ_74 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NMQ_74[R0:R1, :, :] = torch.einsum('NH, MHQ->NMQ', (Sy)[R0:R1, :], A_MHQ_73)
            del A_MHQ_73
            A_MNQ_75 = T_KL[:, :, None] * A_NMQ_74.permute(1, 0, 2)
            del A_NMQ_74
            A_iMQ_76 = torch.einsum('Ni, MNQ->iMQ', xo, A_MNQ_75)
            del A_MNQ_75
            A_biQ_77 = torch.einsum('Mb, iMQ->biQ', yv, A_iMQ_76)
            D_Q[Q0:Q1, o, v] -= A_biQ_77.permute(2, 1, 0)
            del A_iMQ_76, A_biQ_77, Boo, Bov, Bvo, Bvv
        del A_MHL_55, A_aLH_46, A_bj_3, A_Lb_16, A_Kai_17, A_LjK_18, A_bjK_23, A_LcK_25, A_jb_34, A_HGN_43, A_MNG_44, A_LjG_45, A_MbN_53

        # Terms 17-20; O(N^5)
        A_MHG_11 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HkG_5 = xo[R0:R1, :, None] * L_KL[R0:R1, None, :]
            A_MHG_11[:, R0:R1, :] = torch.einsum('Mk, HkG->MHG', xo, A_HkG_5)
            del A_HkG_5
        A_KaL_8 = yv[:, :, None] * T_KL[:, None, :]
        A_MNG_9 = T_KL[:, :, None] * Sy[None, :, :]
        A_LcG_10 = yv[:, :, None] * Sx[:, None, :]
        A_HLG_12 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HLG_12[R0:R1, :, :] = torch.einsum('Hc, LcG->HLG', (yv)[R0:R1, :], A_LcG_10)
        A_MGL_14 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MGL_14[:, R0:R1, :] = (A_MHG_11.permute(2, 0, 1)[R0:R1] @ A_HLG_12.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        del A_MHG_11
        A_iaL_18 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iaL_18[:, :, R0:R1] = torch.einsum('Ki, KaL->iaL', xo, A_KaL_8[:, :, R0:R1])
        A_KiL_20 = xo[:, :, None] * T_KL[:, None, :]
        A_jdM_24 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NdM_21 = yv[:, :, None] * T_KL.T[:, None, R0:R1]
            A_jdM_24[:, :, R0:R1] = torch.einsum('Nj, NdM->jdM', xo, A_NdM_21)
            del A_NdM_21
        A_dLM_26 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_dLM_26[:, R0:R1, :] = torch.einsum('Gd, LGM->dLM', yv, (A_MGL_14.permute(2, 1, 0))[R0:R1, :, :])
        A_jML_27 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jML_27[:, R0:R1, :] = (A_jdM_24.permute(2, 0, 1)[R0:R1] @ A_dLM_26.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        del A_dLM_26
        A_bjL_29 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bjL_29[:, :, R0:R1] = torch.einsum('Mb, jML->bjL', yv, A_jML_27[:, :, R0:R1])
        del A_jML_27
        A_HKG_32 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLG_31 = T_KL[R0:R1, :, None] * Sx[None, :, :]
            A_HKG_32[:, R0:R1, :] = torch.einsum('LH, KLG->HKG', Sy, A_KLG_31)
            del A_KLG_31
        A_NHK_34 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HGK_33 = L_KL[R0:R1, :, None] * A_HKG_32.transpose(1, 2)[R0:R1, :, :]
            A_NHK_34[:, R0:R1, :] = torch.einsum('NG, HGK->NHK', Sy, A_HGK_33)
            del A_HGK_33
        del A_HKG_32
        A_MNK_35 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNK_35[R0:R1, :, :] = torch.einsum('MH, NHK->MNK', (Sx)[R0:R1, :], A_NHK_34)
        del A_NHK_34
        A_MNK_36 = T_KL[:, :, None] * A_MNK_35
        del A_MNK_35
        A_iKG_45 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iKG_45[:, R0:R1, :] = torch.einsum('Li, KLG->iKG', xo, A_MNG_9[R0:R1, :, :])
        A_Mbj_52 = yv[:, :, None] * xo[:, None, :]
        A_LaH_60 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LaH_60[R0:R1, :, :] = torch.einsum('KL, KaH->LaH', (T_KL)[:, R0:R1], A_LcG_10)
        A_LG_79 = torch.empty((n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HcG_76 = yv[:, :, None] * L_KL[:, None, R0:R1]
            A_LG_79[:, R0:R1] = torch.einsum('LcH, HcG->LG', A_LcG_10, A_HcG_76)
            del A_HcG_76
        A_GNj_78 = torch.empty((n_amp, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_GNj_78[R0:R1, :, :] = torch.einsum('Gd, Ndj->GNj', (yv)[R0:R1, :], A_Mbj_52)
        A_iaG_80 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iaG_80[:, :, R0:R1] = torch.einsum('iaL, LG->iaG', A_iaL_18, A_LG_79[:, R0:R1])
        A_Gbj_81 = torch.empty((n_amp, nvir, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Gbj_81[R0:R1, :, :] = A_LaH_60.permute(2, 1, 0)[R0:R1] @ A_GNj_78[R0:R1]
        del A_GNj_78
        A_bjL_87 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bjL_87[:, :, R0:R1] = torch.einsum('bGj, GL->bjL', A_Gbj_81.permute(1, 0, 2), (A_LG_79.T)[:, R0:R1])
        del A_LG_79
        LtT_W = L_KL.T @ T_W.T
        A_NMK_94 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MGK_93 = Sx[R0:R1, :, None] * LtT_W[None, :, :]
            A_NMK_94[:, R0:R1, :] = torch.einsum('NG, MGK->NMK', Sy, A_MGK_93)
            del A_MGK_93
        A_MNK_95 = T_KL[:, :, None] * A_NMK_94.permute(1, 0, 2)
        del A_NMK_94
        A_HGM_102 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_aLH_104 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aLH_104[:, R0:R1, :] = (A_KaL_8.permute(2, 1, 0)[R0:R1] @ A_HLG_12.permute(0, 2, 1)[R0:R1]).permute(1, 0, 2)
        del A_HLG_12
        A_HGL_109 = L_KL[:, :, None] * Sy.T[:, None, :]
        A_GLa_111 = torch.empty((n_amp, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_GLa_111[:, R0:R1, :] = (A_HGL_109.permute(2, 1, 0)[R0:R1] @ A_LaH_60.permute(0, 2, 1)[R0:R1]).permute(1, 0, 2)
        del A_LaH_60, A_HGL_109
        A_jMG_113 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jMG_113[:, R0:R1, :] = (A_jdM_24.permute(2, 0, 1)[R0:R1] @ A_LcG_10.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
        del A_LcG_10, A_jdM_24
        A_HMj_123 = torch.empty((n_amp, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HMj_123[:, R0:R1, :] = (A_HGM_102.permute(2, 0, 1)[R0:R1] @ A_iKG_45.permute(1, 2, 0)[R0:R1]).permute(1, 0, 2)
        del A_iKG_45
        A_bHj_125 = torch.empty((nvir, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bHj_125[:, R0:R1, :] = torch.einsum('Mb, HMj->bHj', yv, A_HMj_123[R0:R1, :, :])
        del A_HMj_123
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_NQb_13 = torch.einsum('Nj, Qbj->NQb', xo, Bvo)
            A_MNQ_15 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MNQ_15[R0:R1, :, :] = torch.einsum('Mb, NQb->MNQ', (yv)[R0:R1, :], A_NQb_13)
            A_MGQ_16 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MGQ_16[R0:R1, :, :] = A_MNG_9.transpose(1, 2)[R0:R1] @ A_MNQ_15[R0:R1]
            A_LQ_17 = torch.einsum('MGL, MGQ->LQ', A_MGL_14, A_MGQ_16)
            A_Qia_19 = torch.einsum('LQ, iaL->Qia', A_LQ_17, A_iaL_18)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qia_19
            del A_LQ_17
            A_KQi_23 = torch.einsum('Ka, Qai->KQi', yv, Bvo)
            A_LQ_28 = torch.einsum('KiL, KQi->LQ', A_KiL_20, A_KQi_23)
            A_Qbj_30 = torch.einsum('LQ, bjL->Qbj', A_LQ_28, A_bjL_29)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qbj_30.transpose(1, 2)
            A_KQN_37 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_37[R0:R1, :, :] = A_MNQ_15.permute(1, 2, 0)[R0:R1] @ A_MNK_36.permute(2, 0, 1)[R0:R1]
            A_aQN_38 = torch.einsum('Ka, KQN->aQN', yv, A_KQN_37)
            del A_KQN_37
            A_jaQ_39 = torch.einsum('Nj, aQN->jaQ', xo, A_aQN_38)
            del A_aQN_38
            D_Q[Q0:Q1, o, v] -= A_jaQ_39.permute(2, 0, 1)
            A_MKQ_41 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MKQ_41[:, R0:R1, :] = (A_MNK_36.permute(2, 0, 1)[R0:R1] @ A_MNQ_15[R0:R1]).permute(1, 0, 2)
            A_bKQ_42 = torch.einsum('Mb, MKQ->bKQ', yv, A_MKQ_41)
            del A_MKQ_41
            A_ibQ_43 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_42)
            del A_bKQ_42
            D_Q[Q0:Q1, o, v] -= A_ibQ_43.permute(2, 0, 1)
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qbj_30.permute(0, 2, 1)
            del A_Qbj_30
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qia_19
            del A_Qia_19, A_KQi_23
            D_Q[Q0:Q1, o, v] -= A_ibQ_43.permute(2, 0, 1)
            del A_ibQ_43
            D_Q[Q0:Q1, o, v] -= A_jaQ_39.permute(2, 0, 1)
            del A_jaQ_39
            A_QG_82 = torch.einsum('Qbj, Gbj->QG', Bvo, A_Gbj_81)
            A_iaQ_83 = torch.einsum('iaG, QG->iaQ', A_iaG_80, A_QG_82)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_iaQ_83.permute(2, 0, 1)
            del A_QG_82, A_iaQ_83
            A_bjQ_89 = torch.einsum('bjL, QL->bjQ', A_bjL_87, A_LQ_28.T)
            del A_LQ_28
            D_Q[Q0:Q1, o, v] -= 4.0 * A_bjQ_89.permute(2, 1, 0)
            del A_bjQ_89
            A_KQN_96 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_96[R0:R1, :, :] = A_MNQ_15.permute(1, 2, 0)[R0:R1] @ A_MNK_95.permute(2, 0, 1)[R0:R1]
            A_aQN_97 = torch.einsum('Ka, KQN->aQN', yv, A_KQN_96)
            del A_KQN_96
            A_jaQ_98 = torch.einsum('Nj, aQN->jaQ', xo, A_aQN_97)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jaQ_98.permute(2, 0, 1)
            del A_aQN_97, A_jaQ_98
            A_KQM_99 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQM_99[R0:R1, :, :] = A_MNQ_15.permute(0, 2, 1)[R0:R1] @ A_MNK_95.permute(2, 1, 0)[R0:R1]
            A_bKQ_100 = torch.einsum('Mb, KQM->bKQ', yv, A_KQM_99)
            del A_KQM_99
            A_ibQ_101 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_100)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_101.permute(2, 0, 1)
            del A_bKQ_100, A_ibQ_101
            A_HQ_106 = torch.einsum('HGM, GMQ->HQ', A_HGM_102, A_MGQ_16.permute(1, 0, 2))
            del A_MGQ_16
            A_aLQ_107 = torch.einsum('aLH, HQ->aLQ', A_aLH_104, A_HQ_106)
            del A_HQ_106
            A_iaQ_108 = torch.einsum('Li, aLQ->iaQ', xo, A_aLQ_107)
            D_Q[Q0:Q1, o, v] += 2.0 * A_iaQ_108.permute(2, 0, 1)
            del A_aLQ_107, A_iaQ_108
            A_QG_112 = torch.einsum('LQa, GLa->QG', A_NQb_13, A_GLa_111)
            del A_NQb_13
            A_Qbj_115 = torch.einsum('QG, bjG->Qbj', A_QG_112, A_Gbj_81.permute(1, 2, 0))
            D_Q[Q0:Q1, o, v] += 2.0 * A_Qbj_115.transpose(1, 2)
            del A_QG_112, A_Qbj_115
            A_aQj_120 = torch.zeros((nvir, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQjG_119 = torch.einsum('LMQ, jGM->LQjG', (A_MNQ_15.permute(1, 0, 2))[R0:R1, :, :], A_jMG_113.permute(0, 2, 1))
                rdm_block = torch.einsum('GLa, LQjG->aQj', A_GLa_111[:, R0:R1, :], A_LQjG_119)
                del A_LQjG_119
                A_aQj_120 += rdm_block
                del rdm_block
            del A_MNQ_15
            D_Q[Q0:Q1, o, v] -= A_aQj_120.permute(1, 2, 0)
            del A_aQj_120
            A_bQi_127 = torch.zeros((nvir, Q1 - Q0, nocc), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QjiH_126 = torch.einsum('Qaj, iHa->QjiH', Bvo, (A_Gbj_81.permute(2, 0, 1))[:, R0:R1, :])
                rdm_block = torch.einsum('bHj, QjiH->bQi', A_bHj_125[:, R0:R1, :], A_QjiH_126)
                del A_QjiH_126
                A_bQi_127 += rdm_block
                del rdm_block
            D_Q[Q0:Q1, o, v] -= A_bQi_127.permute(1, 2, 0)
            del A_bQi_127, Boo, Bov, Bvo, Bvv
        del A_Gbj_81, A_MGL_14, A_MNG_9, A_MNK_36, A_jMG_113, A_KaL_8, A_iaL_18, A_KiL_20, A_bjL_29, A_Mbj_52, A_iaG_80, A_bjL_87, A_MNK_95, A_HGM_102, A_aLH_104, A_GLa_111, A_bHj_125

        # Terms 21-24; O(N^4)
        A_Kai_7 = yv[:, :, None] * xo[:, None, :]
        A_KLH_8 = T_KL[:, :, None] * Sy[None, :, :]
        A_HGL_9 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_KHG_11 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KHG_11[:, R0:R1, :] = (A_KLH_8.permute(2, 0, 1)[R0:R1] @ A_HGL_9.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
        A_HMG_12 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_HMG_12[R0:R1, :, :] = torch.einsum('NH, MNG->HMG', (Sx)[:, R0:R1], A_KLH_8)
        A_KM_13 = torch.empty((n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KM_13[R0:R1, :] = torch.einsum('KHG, HMG->KM', A_KHG_11[R0:R1, :, :], A_HMG_12)
        del A_KHG_11, A_HMG_12
        A_LlH_18 = xo[:, :, None] * Sy[:, None, :]
        A_GlH_19 = xo[:, :, None] * L_KL.T[:, None, :]
        A_aiL_25 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KiL_20 = xo[:, :, None] * T_KL[:, None, R0:R1]
            A_aiL_25[:, :, R0:R1] = torch.einsum('Ka, KiL->aiL', yv, A_KiL_20)
            del A_KiL_20
        A_dMH_22 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_MNH_21 = T_KL[R0:R1, :, None] * Sx[None, :, :]
            A_dMH_22[:, R0:R1, :] = torch.einsum('Nd, MNH->dMH', yv, A_MNH_21)
            del A_MNH_21
        A_LHG_24 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LHG_24[:, R0:R1, :] = (A_LlH_18.permute(2, 0, 1)[R0:R1] @ A_GlH_19.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
        del A_LlH_18
        A_dLH_26 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_dLH_26[:, R0:R1, :] = torch.einsum('Gd, LHG->dLH', yv, A_LHG_24[R0:R1, :, :])
        del A_LHG_24
        A_ML_27 = torch.empty((n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_ML_27[R0:R1, :] = torch.einsum('dMH, dLH->ML', A_dMH_22[:, R0:R1, :], A_dLH_26)
        del A_dMH_22, A_dLH_26
        A_aiM_28 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aiM_28[:, :, R0:R1] = torch.einsum('aiL, ML->aiM', A_aiL_25, A_ML_27[R0:R1, :])
        del A_aiL_25, A_ML_27
        A_MK_44 = T_W @ LtT_W
        del LtT_W, T_W
        A_iaM_52 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KaM_51 = yv[:, :, None] * A_MK_44.T[:, None, R0:R1]
            A_iaM_52[:, :, R0:R1] = torch.einsum('Ki, KaM->iaM', xo, A_KaM_51)
            del A_KaM_51
        A_KaH_59 = yv[:, :, None] * Sx[:, None, :]
        A_aHL_61 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aHL_61[:, R0:R1, :] = (A_KaH_59.permute(2, 1, 0)[R0:R1] @ A_KLH_8.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
        A_iaH_63 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iaH_63[:, :, R0:R1] = torch.einsum('Li, aHL->iaH', xo, A_aHL_61[:, R0:R1, :])
        A_iaM_65 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iaM_65[:, :, R0:R1] = torch.einsum('iaH, MH->iaM', A_iaH_63, (LT_W.T)[R0:R1, :])
        del A_iaH_63
        A_LaM_72 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LaM_72[R0:R1, :, :] = torch.einsum('LHa, MH->LaM', (A_aHL_61.permute(2, 1, 0))[R0:R1, :, :], LT_W.T)
        del A_aHL_61
        A_LaH_76 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LaH_76[R0:R1, :, :] = torch.einsum('KL, KaH->LaH', (T_KL)[:, R0:R1], A_KaH_59)
        del A_KaH_59
        A_LKM_84 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KHM_83 = Sx[R0:R1, :, None] * LT_W[None, :, :]
            A_LKM_84[:, R0:R1, :] = torch.einsum('LH, KHM->LKM', Sy, A_KHM_83)
            del A_KHM_83
        A_KLM_85 = T_KL[:, :, None] * A_LKM_84.permute(1, 0, 2)
        del A_LKM_84, A_GlH_19
        A_iKM_93 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iKM_93[:, R0:R1, :] = torch.einsum('Li, KLM->iKM', xo, A_KLH_8[R0:R1, :, :])
        del A_KLH_8
        A_MNL_99 = L_KL[:, :, None] * Sy.T[:, None, :]
        A_aNL_106 = torch.empty((nvir, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_aNL_106[:, R0:R1, :] = torch.einsum('Ma, MNL->aNL', t1_xo, A_MNL_99[:, R0:R1, :])
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QM_10 = torch.einsum('Qbj, Mbj->QM', Bvo, A_Kai_7)
            A_QK_14 = A_QM_10 @ A_KM_13.T
            A_aiQ_15 = torch.einsum('Kai, QK->aiQ', A_Kai_7, A_QK_14)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_aiQ_15.permute(2, 1, 0)
            del A_QK_14, A_aiQ_15
            A_QM_16 = A_QM_10 @ A_KM_13
            A_bjQ_17 = torch.einsum('Mbj, QM->bjQ', A_Kai_7, A_QM_16)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_bjQ_17.permute(2, 1, 0)
            del A_QM_16, A_bjQ_17
            A_MQi_23 = torch.einsum('Mb, Qbi->MQi', yv, Bvo)
            A_MQa_29 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_29[R0:R1, :, :] = A_MQi_23[R0:R1] @ A_aiM_28.permute(2, 1, 0)[R0:R1]
            A_jQa_30 = torch.einsum('Mj, MQa->jQa', xo, A_MQa_29)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jQa_30.permute(1, 0, 2)
            del A_MQa_29, A_jQa_30
            A_MKQ_31 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MKQ_31[R0:R1, :, :] = torch.einsum('Mj, KQj->MKQ', (xo)[R0:R1, :], A_MQi_23)
            A_MKQ_38 = A_MKQ_31 * A_KM_13.T[:, :, None]
            A_bKQ_39 = torch.einsum('Mb, MKQ->bKQ', yv, A_MKQ_38)
            del A_MKQ_38
            A_ibQ_40 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_39)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_40.permute(2, 0, 1)
            del A_bKQ_39, A_ibQ_40
            A_QK_45 = A_QM_10 @ A_MK_44
            A_aiQ_46 = torch.einsum('Kai, QK->aiQ', A_Kai_7, A_QK_45)
            D_Q[Q0:Q1, o, v] += 8.0 * A_aiQ_46.permute(2, 1, 0)
            del A_QK_45, A_aiQ_46
            A_QM_47 = A_QM_10 @ A_MK_44.T
            A_bjQ_48 = torch.einsum('Mbj, QM->bjQ', A_Kai_7, A_QM_47)
            D_Q[Q0:Q1, o, v] += 8.0 * A_bjQ_48.permute(2, 1, 0)
            del A_QM_47, A_bjQ_48
            A_MQa_53 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_53[R0:R1, :, :] = A_MQi_23[R0:R1] @ A_iaM_52.permute(2, 0, 1)[R0:R1]
            A_jQa_54 = torch.einsum('Mj, MQa->jQa', xo, A_MQa_53)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_jQa_54.permute(1, 0, 2)
            del A_MQa_53, A_jQa_54
            A_MKQ_55 = A_MKQ_31 * A_MK_44[:, :, None]
            A_bKQ_56 = torch.einsum('Mb, MKQ->bKQ', yv, A_MKQ_55)
            del A_MKQ_55
            A_ibQ_57 = torch.einsum('Ki, bKQ->ibQ', xo, A_bKQ_56)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_ibQ_57.permute(2, 0, 1)
            del A_bKQ_56, A_ibQ_57
            A_Qia_66 = torch.einsum('QM, iaM->Qia', A_QM_10, A_iaM_65)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_Qia_66
            del A_QM_10, A_Qia_66
            A_LQa_73 = torch.einsum('Li, Qai->LQa', xo, Bvo)
            A_MQ_74 = torch.einsum('LaM, LQa->MQ', A_LaM_72, A_LQa_73)
            A_bjQ_75 = torch.einsum('Mbj, MQ->bjQ', A_Kai_7, A_MQ_74)
            D_Q[Q0:Q1, o, v] -= 4.0 * A_bjQ_75.permute(2, 1, 0)
            del A_MQ_74, A_bjQ_75
            A_MQa_81 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQa_81[R0:R1, :, :] = A_MQi_23[R0:R1] @ A_iaM_65.permute(2, 0, 1)[R0:R1]
            A_jQa_82 = torch.einsum('Mj, MQa->jQa', xo, A_MQa_81)
            D_Q[Q0:Q1, o, v] += 2.0 * A_jQa_82.permute(1, 0, 2)
            del A_MQa_81, A_jQa_82
            A_MQL_86 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_MQL_86[R0:R1, :, :] = A_MKQ_31.transpose(1, 2)[R0:R1] @ A_KLM_85.permute(2, 0, 1)[R0:R1]
            del A_MKQ_31
            A_bQL_87 = torch.einsum('Mb, MQL->bQL', yv, A_MQL_86)
            del A_MQL_86
            A_ibQ_88 = torch.einsum('Li, bQL->ibQ', xo, A_bQL_87)
            D_Q[Q0:Q1, o, v] += 2.0 * A_ibQ_88.permute(2, 0, 1)
            del A_bQL_87, A_ibQ_88
            A_KQN_94 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_94[R0:R1, :, :] = torch.einsum('KQj, Nj->KQN', A_MQi_23[R0:R1, :, :], t1_yv)
            del A_MQi_23
            A_KMQ_95 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KMQ_95[R0:R1, :, :] = A_HGL_9.permute(2, 0, 1)[R0:R1] @ A_KQN_94.transpose(1, 2)[R0:R1]
            del A_KQN_94
            A_iMQ_96 = torch.empty((nocc, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_iMQ_96[:, R0:R1, :] = (A_iKM_93.permute(2, 0, 1)[R0:R1] @ A_KMQ_95.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            del A_KMQ_95
            A_aiQ_97 = torch.einsum('Ma, iMQ->aiQ', t1_xo, A_iMQ_96)
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_97.permute(2, 1, 0)
            del A_iMQ_96, A_aiQ_97
            A_QiM_100 = torch.einsum('Qai, Ma->QiM', Bvo, t1_xo)
            A_LQM_102 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQM_102[R0:R1, :, :] = torch.einsum('Li, QiM->LQM', (xo)[R0:R1, :], A_QiM_100)
            A_NLQ_103 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NLQ_103[:, R0:R1, :] = (A_MNL_99.permute(2, 1, 0)[R0:R1] @ A_LQM_102.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
            del A_LQM_102
            A_bNQ_104 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bNQ_104[:, R0:R1, :] = (A_LaH_76.permute(2, 1, 0)[R0:R1] @ A_NLQ_103[R0:R1]).permute(1, 0, 2)
            del A_NLQ_103
            A_jbQ_105 = torch.einsum('Nj, bNQ->jbQ', t1_yv, A_bNQ_104)
            D_Q[Q0:Q1, o, v] += 4.0 * A_jbQ_105.permute(2, 0, 1)
            del A_bNQ_104, A_jbQ_105
            A_LQN_107 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LQN_107[R0:R1, :, :] = A_LQa_73[R0:R1] @ A_LaH_76[R0:R1]
            del A_LQa_73
            A_aNQ_108 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_aNQ_108[:, R0:R1, :] = (A_aNL_106.permute(1, 0, 2)[R0:R1] @ A_LQN_107.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_LQN_107
            A_jaQ_109 = torch.einsum('Nj, aNQ->jaQ', t1_yv, A_aNQ_108)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_jaQ_109.permute(2, 0, 1)
            del A_aNQ_108, A_jaQ_109
            A_NQM_110 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NQM_110[R0:R1, :, :] = torch.einsum('Nj, QjM->NQM', (t1_yv)[R0:R1, :], A_QiM_100)
            del A_QiM_100
            A_NLQ_111 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_NLQ_111[R0:R1, :, :] = A_MNL_99.permute(1, 2, 0)[R0:R1] @ A_NQM_110.transpose(1, 2)[R0:R1]
            del A_NQM_110
            A_bLQ_112 = torch.empty((nvir, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_bLQ_112[:, R0:R1, :] = (A_LaH_76[R0:R1] @ A_NLQ_111.permute(1, 0, 2)[R0:R1]).permute(1, 0, 2)
            del A_NLQ_111
            A_ibQ_113 = torch.einsum('Li, bLQ->ibQ', xo, A_bLQ_112)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ibQ_113.permute(2, 0, 1)
            del A_bLQ_112, A_ibQ_113, Boo, Bov, Bvo, Bvv
        del A_HGL_9, A_KM_13, A_LaH_76, A_LaM_72, A_MK_44, A_iaM_65, A_Kai_7, A_aiM_28, A_iaM_52, A_KLM_85, A_iKM_93, A_MNL_99, A_aNL_106

        # Terms 25-27; O(N^4)
        A_aiL_14 = torch.empty((nvir, nocc, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KiL_7 = xo[:, :, None] * T_KL[:, None, R0:R1]
            A_aiL_14[:, :, R0:R1] = torch.einsum('Ka, KiL->aiL', yv, A_KiL_7)
            del A_KiL_7
        A_MNL_11 = L_KL[:, :, None] * Sx.T[None, :, :]
        A_LMb_12 = Sy[:, :, None] * t1_xo[None, :, :]
        A_NLb_15 = torch.empty((n_amp, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_NLb_15[:, R0:R1, :] = (A_MNL_11.permute(2, 1, 0)[R0:R1] @ A_LMb_12[R0:R1]).permute(1, 0, 2)
        del A_MNL_11, A_LMb_12
        A_MNL_18 = L_KL[:, :, None] * Sy.T[:, None, :]
        A_jLM_20 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_LNM_19 = Sx[R0:R1, :, None] * A_MNL_18.permute(2, 1, 0)[R0:R1, :, :]
            A_jLM_20[:, R0:R1, :] = torch.einsum('jN, LNM->jLM', t1_yv.T, A_LNM_19)
            del A_LNM_19
        del A_MNL_18
        A_MKN_27 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KLN_26 = T_KL[R0:R1, :, None] * Sx[None, :, :]
            A_MKN_27[:, R0:R1, :] = torch.einsum('LM, KLN->MKN', Sy, A_KLN_26)
            del A_KLN_26
        A_MNK_28 = L_KL[:, :, None] * A_MKN_27.transpose(1, 2)
        del A_MKN_27
        A_jLb_35 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_jLb_35[:, R0:R1, :] = torch.einsum('jN, LNb->jLb', t1_yv.T, (A_NLb_15.permute(1, 0, 2))[R0:R1, :, :])
        A_Kjb_36 = torch.empty((n_amp, nocc, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Kjb_36[R0:R1, :, :] = torch.einsum('KL, jLb->Kjb', (T_KL)[R0:R1, :], A_jLb_35)
        del A_jLb_35
        A_Kai_43 = yv[:, :, None] * xo[:, None, :]
        A_jMb_44 = t1_yv.T[:, :, None] * t1_xo[None, :, :]
        A_jbK_55 = torch.empty((nocc, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bMK_54 = t1_xo.T[:, :, None] * LT_W[None, :, R0:R1]
            A_jbK_55[:, :, R0:R1] = torch.einsum('jM, bMK->jbK', t1_yv.T, A_bMK_54)
            del A_bMK_54
        A_LiN_58 = xo[:, :, None] * Sy[:, None, :]
        A_Mkj_59 = xo[:, :, None] * t1_yv[:, None, :]
        A_KLN_60 = T_KL[:, :, None] * Sx[:, None, :]
        A_Nkj_61 = torch.empty((n_amp, nocc, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_Nkj_61[R0:R1, :, :] = torch.einsum('MN, Mkj->Nkj', (L_KL)[:, R0:R1], A_Mkj_59)
        del A_Mkj_59
        A_bNj_62 = torch.empty((nvir, n_amp, nocc), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_bNj_62[:, R0:R1, :] = torch.einsum('bk, Nkj->bNj', t1, A_Nkj_61[R0:R1, :, :])
        del A_Nkj_61
        A_iNK_64 = torch.empty((nocc, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iNK_64[:, R0:R1, :] = (A_LiN_58.permute(2, 1, 0)[R0:R1] @ A_KLN_60.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
        del A_KLN_60
        A_NaL_69 = torch.empty((n_amp, nvir, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KaL_67 = yv[:, :, None] * T_KL[:, None, R0:R1]
            A_NaL_69[:, :, R0:R1] = torch.einsum('KN, KaL->NaL', Sx, A_KaL_67)
            del A_KaL_67
        A_iNa_70 = torch.empty((nocc, n_amp, nvir), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_iNa_70[:, R0:R1, :] = (A_LiN_58.permute(2, 1, 0)[R0:R1] @ A_NaL_69.transpose(1, 2)[R0:R1]).permute(1, 0, 2)
        del A_LiN_58, A_NaL_69
        A_MKL_74 = torch.empty((n_amp, n_amp, n_amp), dtype = dtype, device = device)
        for R0 in range(0, n_amp, ninterp_block):
            R1 = min(R0 + ninterp_block, n_amp)
            A_KNL_73 = Sx[R0:R1, :, None] * Sy.T[None, :, :]
            A_MKL_74[:, R0:R1, :] = torch.einsum('MN, KNL->MKL', L_KL, A_KNL_73)
            del A_KNL_73
        del Sx, Sy
        A_KLM_75 = T_KL[:, :, None] * A_MKL_74.permute(1, 2, 0)
        del A_MKL_74
        for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            A_QbN_13 = torch.einsum('Qbj, jN->QbN', Bvo, t1_yv.T)
            A_QL_16 = torch.einsum('QbN, NLb->QL', A_QbN_13, A_NLb_15)
            A_aiQ_17 = torch.einsum('aiL, QL->aiQ', A_aiL_14, A_QL_16)
            D_Q[Q0:Q1, o, v] += 4.0 * A_aiQ_17.permute(2, 1, 0)
            del A_QL_16, A_aiQ_17
            A_QL_21 = torch.einsum('Qai, aiL->QL', Bvo, A_aiL_14)
            A_jMQ_22 = torch.einsum('jLM, QL->jMQ', A_jLM_20, A_QL_21)
            del A_QL_21
            A_bjQ_23 = torch.einsum('bM, jMQ->bjQ', t1_xo.T, A_jMQ_22)
            D_Q[Q0:Q1, o, v] += 4.0 * A_bjQ_23.permute(2, 1, 0)
            del A_jMQ_22, A_bjQ_23
            A_QiM_24 = torch.einsum('Qbi, bM->QiM', Bvo, t1_xo.T)
            A_KQM_25 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQM_25[R0:R1, :, :] = torch.einsum('Ki, QiM->KQM', (xo)[R0:R1, :], A_QiM_24)
            del A_QiM_24
            A_KQN_29 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQN_29[R0:R1, :, :] = A_KQM_25[R0:R1] @ A_MNK_28.permute(2, 0, 1)[R0:R1]
            A_jKQ_30 = torch.einsum('jN, KQN->jKQ', t1_yv.T, A_KQN_29)
            del A_KQN_29
            A_ajQ_31 = torch.einsum('Ka, jKQ->ajQ', yv, A_jKQ_30)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ajQ_31.permute(2, 1, 0)
            del A_jKQ_30, A_ajQ_31
            A_KQj_37 = torch.einsum('Ka, Qaj->KQj', yv, Bvo)
            A_KbQ_38 = torch.empty((n_amp, nvir, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KbQ_38[R0:R1, :, :] = A_Kjb_36.transpose(1, 2)[R0:R1] @ A_KQj_37.transpose(1, 2)[R0:R1]
            A_ibQ_39 = torch.einsum('Ki, KbQ->ibQ', xo, A_KbQ_38)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ibQ_39.permute(2, 0, 1)
            del A_KbQ_38, A_ibQ_39
            A_QM_45 = torch.einsum('Qbj, jMb->QM', Bvo, A_jMb_44)
            A_KQ_46 = LT_W.T @ A_QM_45.T
            del A_QM_45
            A_aiQ_47 = torch.einsum('Kai, KQ->aiQ', A_Kai_43, A_KQ_46)
            D_Q[Q0:Q1, o, v] -= 8.0 * A_aiQ_47.permute(2, 1, 0)
            del A_KQ_46, A_aiQ_47
            A_QK_48 = torch.einsum('Qai, Kai->QK', Bvo, A_Kai_43)
            A_MQ_49 = LT_W @ A_QK_48.T
            del A_QK_48
            A_jbQ_50 = torch.einsum('jMb, MQ->jbQ', A_jMb_44, A_MQ_49)
            D_Q[Q0:Q1, o, v] -= 8.0 * A_jbQ_50.permute(2, 0, 1)
            del A_MQ_49, A_jbQ_50
            A_KQM_51 = A_KQM_25 * LT_W.T[:, None, :]
            A_jKQ_52 = torch.einsum('jM, KQM->jKQ', t1_yv.T, A_KQM_51)
            del A_KQM_51
            A_ajQ_53 = torch.einsum('Ka, jKQ->ajQ', yv, A_jKQ_52)
            D_Q[Q0:Q1, o, v] += 4.0 * A_ajQ_53.permute(2, 1, 0)
            del A_jKQ_52, A_ajQ_53
            A_KQb_56 = torch.empty((n_amp, Q1 - Q0, nvir), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQb_56[R0:R1, :, :] = A_KQj_37[R0:R1] @ A_jbK_55.permute(2, 0, 1)[R0:R1]
            del A_KQj_37
            A_iQb_57 = torch.einsum('Ki, KQb->iQb', xo, A_KQb_56)
            D_Q[Q0:Q1, o, v] += 4.0 * A_iQb_57.permute(1, 0, 2)
            del A_KQb_56, A_iQb_57
            A_QN_63 = torch.einsum('Qbj, bNj->QN', Bvo, A_bNj_62)
            A_QiK_65 = torch.einsum('QN, iNK->QiK', A_QN_63, A_iNK_64)
            del A_QN_63
            A_aQi_66 = torch.einsum('Ka, QiK->aQi', yv, A_QiK_65)
            D_Q[Q0:Q1, o, v] += 4.0 * A_aQi_66.permute(1, 2, 0)
            del A_QiK_65, A_aQi_66
            A_QN_71 = torch.einsum('Qai, iNa->QN', Bvo, A_iNa_70)
            A_jbQ_72 = torch.einsum('jNb, QN->jbQ', A_bNj_62.permute(2, 1, 0), A_QN_71)
            D_Q[Q0:Q1, o, v] += 4.0 * A_jbQ_72.permute(2, 0, 1)
            del A_QN_71, A_jbQ_72
            A_QMK_76 = torch.empty((Q1 - Q0, n_amp, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_QMK_76[:, R0:R1, :] = (A_KQM_25.permute(2, 1, 0)[R0:R1] @ A_KLM_75.permute(2, 1, 0)[R0:R1]).permute(1, 0, 2)
            del A_KQM_25
            A_jQK_77 = torch.einsum('jM, QMK->jQK', t1_yv.T, A_QMK_76)
            del A_QMK_76
            A_ajQ_78 = torch.einsum('Ka, jQK->ajQ', yv, A_jQK_77)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ajQ_78.permute(2, 1, 0)
            del A_jQK_77, A_ajQ_78
            A_KQM_79 = torch.empty((n_amp, Q1 - Q0, n_amp), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_KQM_79[R0:R1, :, :] = torch.einsum('Ka, QaM->KQM', (yv)[R0:R1, :], A_QbN_13)
            del A_QbN_13
            A_LMQ_80 = torch.empty((n_amp, n_amp, Q1 - Q0), dtype = dtype, device = device)
            for R0 in range(0, n_amp, ninterp_block):
                R1 = min(R0 + ninterp_block, n_amp)
                A_LMQ_80[:, R0:R1, :] = (A_KLM_75.permute(2, 1, 0)[R0:R1] @ A_KQM_79.permute(2, 0, 1)[R0:R1]).permute(1, 0, 2)
            del A_KQM_79
            A_bLQ_81 = torch.einsum('bM, LMQ->bLQ', t1_xo.T, A_LMQ_80)
            del A_LMQ_80
            A_ibQ_82 = torch.einsum('Li, bLQ->ibQ', xo, A_bLQ_81)
            D_Q[Q0:Q1, o, v] -= 2.0 * A_ibQ_82.permute(2, 0, 1)
            del A_bLQ_81, A_ibQ_82, Boo, Bov, Bvo, Bvv
        del A_NLb_15, A_bNj_62, LT_W, t1_xo, t1_yv, A_aiL_14, A_jLM_20, A_MNK_28, A_Kjb_36, A_Kai_43, A_jMb_44, A_jbK_55, A_iNK_64, A_iNa_70, A_KLM_75


        # Complete the within-pair symmetry after contraction with symmetric RI factors
        D_Q = 0.5 * (D_Q + D_Q.transpose(1, 2))
        return dm1mo, D_Q

    # calculate B_d2
    t_ = time.time()
    print("\n calculating B_d2 ...", flush = True)
    dm1mo, D_Q = make_gradient_rdm(t1, T_KL, l1, L_KL, l2t2_vv, l2t2_oo)
    print(" B_d2 time:   ", f"{time.time() - t_:.6f}", "s", flush = True)

    # ---- RHF Coulomb and exchange response in the MO basis ----
    def gradient_veff(dm1):
        out_veff = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            tmp_B = assemble_bq(Boo, Bov, Bvo, Bvv)
            tmp_trace = torch.einsum('Qpq, pq->Q', tmp_B, dm1)
            out_veff += torch.einsum('Q, Qpq->pq', tmp_trace, tmp_B)
            del tmp_trace
            tmp_Bd = torch.einsum('Qpr, rs->Qps', tmp_B, dm1)
            out_veff -= 0.5 * torch.einsum('Qps, Qqs->pq', tmp_Bd, tmp_B)
            del tmp_B, tmp_Bd
        return out_veff

    def response_matvec(zvo):
        # Avo[a,i,b,j] z[b,j] with Avo = 4 (ai|bj) - (ab|ij) - (aj|bi)
        out_mat = (- Dai) * zvo
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
            tmp_B = assemble_bq(Boo, Bov, Bvo, Bvv)
            trace = torch.einsum('Qia, ai->Q', tmp_B[:, o, v], zvo)
            out_mat += 4.0 * torch.einsum('Q, Qia->ai', trace, tmp_B[:, o, v])
            tmp_U = torch.einsum('Qab, bj->Qaj', tmp_B[:, v, v], zvo)
            out_mat -= torch.einsum('Qij, Qaj->ai', tmp_B[:, o, o], tmp_U)
            del tmp_U
            tmp_U = torch.einsum('Qja, bj->Qba', tmp_B[:, o, v], zvo)
            out_mat -= torch.einsum('Qib, Qba->ai', tmp_B[:, o, v], tmp_U)
            del tmp_B, trace, tmp_U
        return out_mat

    # ---- Z-vector (orbital response) equation ----
    t_ = time.time()

    # response RHS: Imat (2-RDM) plus the 1-RDM veff contribution
    Imat = torch.zeros((nmo, nmo), dtype = dtype, device = device)
    for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
        tmp_B = assemble_bq(Boo, Bov, Bvo, Bvv)
        Imat -= torch.einsum('Qip, Qiq->pq', tmp_B, D_Q[Q0:Q1])
        del tmp_B
    Xvo = 2.0 * gradient_veff(dm1mo)[v, o] + Imat[o, v].T - Imat[v, o]

    diis_device = torch.device('cpu')
    z_all = torch.empty((0, nvir * nocc), dtype = dtype, device = diis_device)
    e_all = torch.empty((0, nvir * nocc), dtype = dtype, device = diis_device)

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    zvo = torch.zeros((nvir, nocc), dtype = dtype, device = device)
    residual = Xvo.clone()
    converged = False

    print("\n starting Z-vector iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"conv: {r_convergence:9.2e}", flush = True)
    title = "  iter      dz       residual "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    for i in range(1, maxiter + 1):
        zvo_old = zvo.clone()
        zvo += residual / Dai
        use_diis = flag_diis and 4 <= i <= maxiter
        if use_diis:
            if i == 4:
                print("  start DIIS", flush = True)
            z_add = torch.empty(nvir * nocc, dtype = dtype, pin_memory = device.type == 'cuda')
            e_add = torch.empty(nvir * nocc, dtype = dtype, pin_memory = device.type == 'cuda')
            z_add.copy_(zvo.reshape(-1))
            e_add.copy_((zvo - zvo_old).reshape(-1))
            z_all = torch.cat([z_all, z_add.unsqueeze(0)], dim = 0)
            e_all = torch.cat([e_all, e_add.unsqueeze(0)], dim = 0)
            z_all, e_all, z_new = diis_cal(z_all, e_all, diis_max_count, dtype, diis_device, dtype2)
            zvo = diis_factor * zvo + (1.0 - diis_factor) * z_new.to(device).reshape(nvir, nocc)
            del z_add, e_add, z_new
        dz = torch.sqrt(torch.mean((zvo - zvo_old) ** 2))
        del zvo_old
        residual = response_matvec(zvo) + Xvo
        response_residual = torch.linalg.vector_norm(residual)
        print("%4d  %12.4e  %10.4e" % (i, dz.item(), response_residual.item()), flush = True)
        if response_residual.item() <= r_convergence:
            converged = True
            break

    print(separator, flush = True)
    del residual, z_all, e_all

    if converged:
        print(" Z-vector equation converged in", i, "iterations!", flush = True)
    else:
        print(" Z-vector equation failed to converge within", maxiter, "iterations!", flush = True)
    print(" Z-vector equation time:   ", f"{time.time() - t_:.6f}", "s", flush = True)

    # Fold the Z-vector into the off-diagonal density blocks
    dm1mo[v, o] = zvo
    dm1mo[o, v] = zvo.T
    z_vector = zvo.clone()
    del zvo

    print("", flush = True)
    print_amplitudes_t1(z_vector, name = "Z")
    if m_print:
        print("\n Z-vector:\n", z_vector.cpu().numpy(), flush = True)
    del z_vector

    # ---- energy-weighted density ----
    Imat[v, o] = Imat[o, v].T.clone()
    zeta = 0.5 * (epsilon[:, None] + epsilon[None, :])
    zeta[v, o] = eo[None, :]
    zeta[o, v] = eo[:, None]
    Wmo = zeta * dm1mo - 0.5 * (Imat + Imat.T)
    del zeta, Imat
    Wmo[o, o] += gradient_veff(2.0 * dm1mo)[o, o]
    Wmo[o, o] += 2.0 * torch.diag(eo)
    Wao = C @ Wmo @ C.T
    del Wmo

    # ---- separable part of the two-particle density ----
    occ_diag = torch.zeros((nmo, nmo), dtype = dtype, device = device)
    occ_diag[o, o] = torch.eye(nocc, dtype = dtype, device = device)
    for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block):
        tmp_B = assemble_bq(Boo, Bov, Bvo, Bvv)
        tr_dm1 = torch.einsum('Qpq, pq->Q', tmp_B, dm1mo)
        tr_occ = tmp_B[:, o, o].diagonal(dim1 = 1, dim2 = 2).sum(dim = 1)
        dm1_B = dm1mo @ tmp_B[:, o, :].transpose(1, 2)
        D_Q[Q0:Q1] += 2.0 * tr_dm1[:, None, None] * occ_diag
        D_Q[Q0:Q1] += 2.0 * tr_occ[:, None, None] * dm1mo
        D_Q[Q0:Q1, :, o] -= dm1_B
        D_Q[Q0:Q1, o, :] -= dm1_B.transpose(1, 2)
        D_Q[Q0:Q1] += 4.0 * tr_occ[:, None, None] * occ_diag
        D_Q[Q0:Q1, o, o] -= 2.0 * tmp_B[:, o, o]
        del tmp_B, tr_dm1, tr_occ, dm1_B
    dm1ao = C @ dm1mo @ C.T + 2.0 * Cocc @ Cocc.T
    del occ_diag

    # ---- auxiliary-space density of the two-particle density ----
    # The two-center metric is ill-conditioned, so the auxiliary transform is done in dtype2
    auxmol = df.addons.make_auxmol(mol, auxbasis = inp.aux_basis)
    metric_np = auxmol.intor('int2c2e')
    metric = torch.tensor(metric_np, dtype = dtype2, device = device)
    Ve, Vu = torch.linalg.eigh(metric)
    if torch.any(Ve <= 0).item():
        raise RuntimeError("The auxiliary metric must be positive definite")
    V_inv_half = (Vu * Ve.pow(-0.5)) @ Vu.T
    del metric, Ve, Vu
    D_P_pq = torch.empty((naux, nmo, nmo), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        D_P_pq[P0:P1] = torch.einsum('PQ, Qpq->Ppq', V_inv_half[P0:P1].to(dtype), D_Q)
    del D_Q
    D_P_uv = torch.empty((naux, norb, norb), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        D_P_uv[P0:P1] = (C @ D_P_pq[P0:P1]) @ C.T
    del D_P_pq

    # ---- RI integral derivatives ----
    mf_grad = mf.nuc_grad_method()

    # BC factors are already whitened, so they directly provide K_P_uv.
    B_Q_ab_work = B_Q_ab.to(dtype)
    M_PQ = torch.zeros((naux, naux), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        K_P_uv = torch.einsum('PQ, Quv->Puv', V_inv_half[P0:P1].to(dtype), B_Q_ab_work)
        M_PQ[P0:P1] = torch.einsum('Puv, Quv->PQ', K_P_uv, D_P_uv)
        del K_P_uv
    M_PQ = 0.5 * (M_PQ + M_PQ.T)
    del B_Q_ab_work, V_inv_half, metric_np

    # Three-center derivatives, streamed over the auxiliary index
    ip1_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e_ip1', aosym = 's1', comp = 3)
    ao_de = torch.zeros((3, norb), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        ip1 = torch.tensor(ip1_np[:, :, :, P0:P1], dtype = dtype, device = device)
        ao_de += - 2.0 * torch.einsum('xuvP, Puv->xu', ip1, D_P_uv[P0:P1])
        del ip1
    del ip1_np
    ip2_np = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e_ip2', aosym = 's1', comp = 3)
    aux_de = torch.zeros((3, naux), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        ip2 = torch.tensor(ip2_np[:, :, :, P0:P1], dtype = dtype, device = device)
        aux_de[:, P0:P1] += - torch.einsum('xuvP, Puv->xP', ip2, D_P_uv[P0:P1])
        del ip2
    del ip2_np, D_P_uv
    metric_ip1 = torch.tensor(auxmol.intor('int2c2e_ip1', comp = 3), dtype = dtype, device = device)
    aux_de += torch.einsum('xPQ, PQ->xP', metric_ip1, M_PQ)
    del metric_ip1, M_PQ

    # ---- electronic and nuclear gradient ----
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = torch.tensor(mf_grad.get_ovlp(mol), dtype = dtype, device = device)
    aoslices = mol.aoslice_by_atom()
    auxslices = auxmol.aoslice_by_atom()
    grad_elec = torch.empty((mol.natm, 3), dtype = dtype, device = device)
    for ia in range(mol.natm):
        p0, p1 = aoslices[ia, 2:]
        q0, q1 = auxslices[ia, 2:]
        h1 = torch.tensor(hcore_deriv(ia), dtype = dtype, device = device)
        grad_elec[ia] = torch.einsum('xuv, vu->x', h1, dm1ao)
        grad_elec[ia] -= 2.0 * torch.einsum('xuv, uv->x', s1[:, p0:p1], Wao[p0:p1])
        grad_elec[ia] += ao_de[:, p0:p1].sum(dim = 1) + aux_de[:, q0:q1].sum(dim = 1)
        del h1
    del s1, Wao, dm1ao, ao_de, aux_de, auxmol
    grad_nuc = torch.tensor(mf_grad.grad_nuc(mol), dtype = dtype, device = device)

    gradient = grad_elec + grad_nuc
    del grad_elec, grad_nuc

    print("\n CCSD gradient (Hartree/Bohr):", flush = True)
    print("  atom           x               y               z", flush = True)
    g = gradient.cpu().numpy()
    for ia, row in enumerate(g):
        print("   %-4s   % .10f   % .10f   % .10f" % (mol.elements[ia], row[0], row[1], row[2]), flush = True)

    # ---- outputs (dataclass) ----
    out = replace(out,
        gradient = gradient,
    )
    # ---- workspace for ... ----
    state = dict(
    )
    return gradient


# =====================================================================
# Memory prediction: CPU/GPU tensor footprints of all enabled solvers.
# =====================================================================

def ground_state_workspace(inp, ninterp, n_amp, nocc, nvir, naux):
    elem2 = torch.empty((), dtype = inp.dtype2).element_size()
    qblk = max(1, min(n_amp, inp.ninterp_block or 64))
    xblk = max(1, min(naux, inp.xchunk or 1))
    ninterp_block_x = max(1, min(ninterp, qblk, int(2.0e8 / (qblk * n_amp * n_amp * elem2)), int(2.0e8 / (ninterp * ninterp * elem2))))
    bridge = (2.0 * n_amp * ninterp + n_amp * nocc * nvir) * elem2
    core = 10.0 * n_amp * n_amp * elem2
    # quartic A6: tmp11 stays full, X-blocked cores plus the vectorized I-block batch
    a6 = (n_amp * nocc * nvir + qblk * n_amp * nocc + qblk * n_amp * nvir
          + qblk * n_amp * n_amp + qblk * nocc * nvir + qblk * n_amp * nocc
          + 2.0 * ninterp_block_x * qblk * n_amp + ninterp_block_x * n_amp * n_amp
          + 2.0 * ninterp_block_x * qblk * n_amp * n_amp) * elem2
    # quartic tmp12: tmp13/tmp14 stay full, X-blocked cores plus the vectorized tmp32 batch
    a7 = (2.0 * n_amp * nocc * nvir + qblk * n_amp * n_amp + qblk * n_amp * nvir
          + 2.0 * ninterp_block_x * ninterp * ninterp + 2.0 * ninterp_block_x * nocc * nvir
          + ninterp_block_x * ninterp * nocc + ninterp_block_x * nvir * ninterp
          + 2.0 * n_amp * ninterp + 2.0 * n_amp * n_amp) * elem2
    # At most 8 live Q x n_amp^2 buffers in qchunk (eager)
    chunk_gpu = 8.0 * xblk * n_amp * n_amp * elem2
    diis_gpu = 4.0 * (inp.diis_max_count + 1) * (nvir * nocc + n_amp * n_amp) * elem2 if inp.flag_diis else 0.0
    cache_build = qblk * n_amp * (ninterp + ninterp_block_x) * elem2
    a1_transfer = 2.0 * qblk * ninterp * n_amp * elem2
    return ninterp_block_x, bridge, core, a6, a7, chunk_gpu, diis_gpu, cache_build, a1_transfer


def estimate_memory_usage(inp, norb, ninterp, n_amp, nocc, nvir, naux,
                          *, mp2_modes, amp_rank_limit, fit_rank, fit_targets, adaptive_thc_rank,
                          rank_ao_block = None, eri_amp_offload = None, ncore = 0):
    # ---- dimensions and storage ----
    if min(norb, ninterp, n_amp, nocc, nvir, naux) <= 0:
        raise ValueError("Invalid orbital, auxiliary or THC dimensions for the memory estimate")
    elem = torch.empty((), dtype = inp.dtype).element_size()
    elem2 = torch.empty((), dtype = inp.dtype2).element_size()
    gb = 1.0e9
    nmo = nocc + nvir
    ov = nocc * nvir
    cuda = inp.device.type == 'cuda'
    offload = cuda and inp.cpu_offload

    qblk = max(1, min(n_amp, inp.ninterp_block or 64))
    auxblk = max(1, min(naux, inp.aux_block or 16))
    xblk = max(1, min(naux, inp.xchunk or 1))
    workspace = ground_state_workspace(inp, ninterp, n_amp, nocc, nvir, naux)
    ninterp_block_x, bridge, core, a6, a7, chunk_gpu, diis_gpu, cache_build, a1_transfer = workspace

    # A1v is a view of A1; eri_amp may reside on a different device.
    if eri_amp_offload is None:
        eri_amp_offload = offload
    amp_cache = ninterp * n_amp * n_amp * elem2
    if eri_amp_offload:
        # The slab path keeps one ERI slab, its contraction tile, and the projected output.
        a6 += max(min(200_000_000, amp_cache), ninterp * n_amp * elem2) + 200_000_000 + n_amp * ov * elem2
    # All persistent RI buffers are dtype after the THC fit; B_l_Q_ov is
    # copied back from dtype2 before the ground-state iterations.
    ri_bytes = naux * (nocc * norb + norb * nvir + nocc * nocc
                       + 2.0 * nocc * nvir + nvir * nvir) * elem
    gs_gpu = bridge + core + max(a6, a7, cache_build, a1_transfer if offload else 0.0) + chunk_gpu + diis_gpu
    gs_cpu = 0.0
    if offload:
        gs_cpu += amp_cache + ri_bytes
    else:
        gs_gpu += amp_cache + ri_bytes
    if eri_amp_offload:
        gs_cpu += amp_cache
    else:
        gs_gpu += amp_cache

    # ---- common-factor fitting ----
    n_mp2 = mp2_modes
    n_fit = fit_targets
    fit_host = ov * n_mp2 * elem2
    cp_work = 0.0
    mp2_columns = ov if ov <= 512 else min(ov, ninterp + amp_rank_limit)
    mp2_work = 3 * ov * mp2_columns * elem2 + (5 * mp2_columns ** 2 + ninterp ** 2) * 8.0
    fit_work = 0.0
    if cuda and ov > 512:
        pair_tile = max(1, min(ov, (128 << 20) // (16 * max(ninterp, amp_rank_limit))))
        mp2_work += (nmo * ninterp + 2 * ov) * elem2 + (3 * pair_tile * ninterp + 2 * ov) * 8.0
        column_work = (nocc * ninterp + ov + 2 * ninterp) * elem2
        spectrum_tile = max(1, min(ov, (128 << 20) // (16 * mp2_columns)))
        spectrum_work = 8 * mp2_columns ** 2 + (16 + elem2) * mp2_columns * spectrum_tile
        fit_work = max(column_work, spectrum_work)
    else:
        mp2_work += ov * ninterp * elem2
    if fit_rank:
        # U_P and its transposed reshape live on the host.
        fit_host += 2 * ov * n_fit * elem2
        fit_budget = max(64 << 20, int(0.10 * torch.cuda.mem_get_info(inp.device)[0])) if cuda else 2 << 30
        fit_wblk = max(1, min(fit_rank, int(fit_budget / (4 * ov * elem2))))
        fit_pblk = max(1, min(n_fit, int(fit_budget / (4 * nocc * max(nvir, fit_rank) * elem2))))
        cp_work = (4 * n_fit * fit_rank + 6 * fit_rank * fit_rank + 2 * ov * fit_wblk
                   + 2 * (ov + nocc * fit_rank) * fit_pblk) * elem2
        # Projection keeps only a mode tile on device when c_amp resides on the host.
        mp2_basis = ov * n_mp2 * elem2
        if cuda:
            cp_work += 2 * min(mp2_basis, max(512 << 20, ov * elem2))
            cp_work += 3 * fit_rank * n_mp2 * elem2
        if cuda or n_fit * ov * elem2 > fit_budget:
            init_work = 4 * n_fit * n_fit
            if cuda and adaptive_thc_rank:
                fit_host += (n_fit * n_fit + fit_rank * nmo) * elem2
            col_block = max(1, min(ov, fit_budget // (4 * n_fit * elem2)))
            rank_batch = max(1, min(fit_rank, 64, fit_budget // (4 * ov * elem2)))
            init_work += max(2 * n_fit * col_block,
                             2 * ov * rank_batch + n_fit * rank_batch + 2 * fit_rank * nmo)
            cp_work += init_work * elem2
        else:
            n_svd = min(n_fit, ov)
            cp_work += (n_fit * n_svd + n_svd * ov + fit_rank * ov) * elem2
        fit_work = max(fit_work, cp_work)
    fit_static = (2 * ninterp * ninterp + 2 * (ninterp + n_amp) * nmo + 4 * nmo * nmo) * elem2
    gap_fit_work = 8.0 * (5 * n_amp * n_amp + n_amp * nmo)
    fit_work = max(fit_work, gap_fit_work) + fit_static

    # The THC target stays on the host while the deterministic halves follow cpu_offload.
    fit_ri_host = naux * ov * elem2
    ri_half = naux * norb * nmo * elem
    half_host = ri_half if offload or not cuda else 0.0
    half_device = ri_half if cuda and not offload else 0.0
    if rank_ao_block is None:
        rank_ao_block = max(1, min(norb, (512 << 20) // (8 * naux * norb)))
    rank_work = rank_ao_block * naux * norb * 8.0 + 5 * naux * naux * 8.0
    raw_ao_host = naux * norb * norb * 8.0
    metric_bytes = naux * naux * elem

    def ao_ri_workspace(coefficient_elem):
        tile_width = rank_ao_block * norb
        row_bytes = elem + 3 * coefficient_elem
        pblk = max(1, min(naux, (128 << 20) // (tile_width * elem)))
        rowblk = max(1, min(naux, (512 << 20) // (tile_width * row_bytes)))
        return tile_width * (pblk * elem + rowblk * row_bytes)

    ri_projection = 2 * auxblk * nocc * (norb + nvir) * elem2
    ri_work = metric_bytes + max(ao_ri_workspace(elem), ao_ri_workspace(elem2), ri_projection)
    ri_fit_half = naux * nocc * norb * elem2
    ri_host = raw_ao_host + fit_ri_host + max(half_host, ri_fit_half)
    if cuda:
        fit_cpu_work = max(fit_host, mp2_work)
        gs_stage_gpu = max(gs_gpu, rank_work, ri_work + half_device, fit_work + half_device)
        gs_stage_cpu = max(gs_cpu, ri_host, fit_cpu_work + fit_ri_host + half_host)
        if not offload or inp.dtype != inp.dtype2:
            gs_stage_cpu = max(gs_stage_cpu, fit_ri_host + (ri_bytes if offload else 0.0))
    else:
        fit_cpu = fit_ri_host + half_host + fit_static + max(mp2_work, cp_work + fit_host, gap_fit_work)
        gs_stage_cpu = max(gs_gpu + gs_cpu, rank_work + raw_ao_host, ri_host + ri_work, fit_cpu)
        if inp.dtype != inp.dtype2:
            gs_stage_cpu = max(gs_stage_cpu, ri_bytes + fit_ri_host)
        gs_stage_gpu = 0.0
    # Bound the earlier ERI block sizes with device capacity instead of current free memory.
    eri_budget = max(64 << 20, torch.cuda.mem_get_info(inp.device)[1] // 10) if cuda else 2 << 30
    eri_q_block = max(1, min(naux, eri_budget // (4 * nocc * max(nvir, ninterp) * elem2)))
    eri_rank_block = max(1, min(ninterp, eri_budget // (4 * ov * elem2)))
    # Old/new factors, the identity and Gram matrices remain live during updates.
    eri_factors = 2 * ninterp * (nmo + naux) + 3 * ninterp * ninterp
    # Bound block staging and layout copies for resident and offloaded RI data.
    eri_q_staging = 2 * eri_q_block * ov
    eri_xy = eri_q_staging + 2 * ov * eri_rank_block
    eri_tau = eri_q_staging + 2 * eri_q_block * nocc * ninterp + naux * ninterp
    eri_solve = 3 * ninterp * ninterp + 2 * ninterp * max(naux, nmo)
    eri_cached_ut = ov * ninterp if eri_rank_block == ninterp else 0
    eri_work = (eri_factors + max(eri_xy, eri_tau, eri_solve + eri_cached_ut)) * elem2
    eri_work += 4 * nmo * nmo * elem2

    # Bound the blocked Gram initializer and its batched projections.
    eri_col = max(1, min(ov, eri_budget // (4 * naux * elem2)))
    eri_batch = max(1, min(ninterp, 64, eri_budget // (4 * ov * elem2)))
    eri_stage = naux * eri_col
    eri_gram = 4 * naux * naux + 2 * eri_stage
    eri_svd = ov + nocc * nocc + nvir * nvir
    eri_projection = naux * ninterp + max(eri_stage + eri_batch * (ov + naux + eri_col), eri_batch * (ov + naux) + eri_svd)
    eri_work = max(eri_work, max(eri_gram, eri_projection) * elem2)

    eri_cpu = fit_ri_host + half_host + (eri_work if not cuda else 0.0)
    eri_gpu = eri_work + half_device if cuda else 0.0
    gs_stage_cpu = max(gs_stage_cpu, eri_cpu)
    gs_stage_gpu = max(gs_stage_gpu, eri_gpu)
    # ---- excited states ----
    eom_stages = []
    output_host = 0.0
    for singlet, enabled in ((True, inp.singlet), (False, inp.triplet)):
        if not enabled or (inp.nroot or 0) <= 0:
            continue
        nguess = min(inp.nroot + (3 if inp.flag_davidson else 0), ov)
        use_tda = inp.flag_cis == 'pyscf' and nmo + ncore <= inp.cis_self_nmo
        pair_guesses = not use_tda and inp.flag_davidson and nguess == ov
        internal_cis = not use_tda and not pair_guesses and ov > 1
        if internal_cis:
            nguess = min(nguess, ov - 1)
        # Use the adaptive rank cap before the response basis is available.
        columns, width, shifts = min(8, ov), min(32, ov) + min(8, ov), 16
        fit_roots = 1 if inp.flag_davidson else max(1, nguess)
        pair_budget = columns * min(nocc, nvir)
        response_products = 2 * max(1, nguess) * pair_budget
        if inp.flag_davidson:
            response_products = max(pair_budget, min(ov, response_products))
        n_core = min(ov, response_products)
        n_products = n_amp if n_amp == ov else n_amp + response_products
        ratio = (n_amp / n_products) ** 2
        eom_qblk = max(1, min(n_products, int(qblk * ratio)))
        eom_iblk = max(1, min(ninterp, eom_qblk, int(2.0e8 / (eom_qblk * n_products ** 2 * elem2)), int(2.0e8 / (ninterp ** 2 * elem2))))
        eom_auxblk = max(1, min(naux, int((inp.xchunk or 1) * ratio)))
        channels = 1 if singlet else 2
        if singlet:
            nphysical = ov + n_core * (n_core + 1) // 2
        else:
            nphysical = min(ov + n_core * (n_core - 1), ov + ov * (ov - 1) // 2 + nocc * (nocc - 1) * nvir * (nvir - 1) // 4)
        nroot = min(inp.nroot, nphysical)
        n_dim = ov + channels * n_core ** 2
        eom_cache = (2 if singlet else 1) * ninterp * n_products ** 2 * elem2
        cubic = 0 if singlet else 6 * n_products ** 3 * elem2
        eom_static = bridge + core + (n_products * nmo + 2 * n_products * ninterp) * elem2
        spectral = 8 * (4 * n_products ** 2 + 3 * n_products * n_core + 4 * n_core ** 2 + n_products * nmo)
        layout = (channels * n_products ** 2 + n_products * ov + 20 * n_products ** 2) * elem2
        ri_tiles = 20 * eom_auxblk * n_products ** 2 + 8 * eom_auxblk * n_products * nmo
        a_tile = 0
        cd_tile = 0
        eri_slab = 0
        if singlet and inp.cpu_offload:
            eri_slab = max(min(200_000_000 // elem2, ninterp * n_products ** 2), ninterp * n_products)
            eri_slab += 200_000_000 // elem2 + n_products * ov
        if not singlet:
            cd_block = max(1, min(eom_qblk, 200_000_000 // (n_products ** 2 * elem2)))
            # Include batched operands, contraction outputs, and an offload tile.
            ri_tiles += cd_block * (4 * eom_auxblk * n_products + 3 * n_products ** 2)
            cd_h = cd_block * n_products ** 2
            cd_batch = 3 * cd_block * n_products
            cd_batch = min(n_products * cd_batch, max(200_000_000 // elem2, cd_batch))
            cd_k_work = max(5 * n_products ** 2 + 4 * n_products * ninterp,
                            4 * n_products ** 2 + 3 * n_products * ninterp + 2 * ninterp ** 2 + cd_block ** 2 * ninterp)
            cd_src = cd_block * n_products
            cd_src = min(min(ninterp, eom_auxblk) * cd_src, max(200_000_000 // elem2, cd_src))
            cd_tile = max(3 * cd_h + cd_batch, max(200_000_000 // elem2, cd_k_work) + cd_src)
            n_response = n_products if n_amp == ov else response_products
            a_pairs = n_response * (n_amp + n_response)
            a_per_column = 2 * a_pairs + n_amp * n_response
            a_block = max(1, min(ninterp, eom_auxblk, 200_000_000 // (a_per_column * elem2)))
            # The final B tile may allow a larger K tile.
            a_exchange = min(a_block * n_response * a_pairs, max(200_000_000 // elem2, a_block * a_pairs))
            a_tile = a_block * a_per_column + a_exchange
            a_l_work = (max(n_amp, n_response) + n_response) * min(n_amp, n_response)
            a_l_block = max(1, min(n_response, eom_qblk, 200_000_000 // (a_l_work * elem2)))
            a_direct = a_l_block * (n_amp * n_response + n_amp + n_response)
            a_direct = min(min(ninterp, eom_auxblk) * a_direct, max(200_000_000 // elem2, a_direct))
            a_tile = max(a_tile, a_direct + 2 * a_l_block * n_amp * n_response,
                         a_l_block * n_response * max(n_amp, n_response)) + 3 * n_response * n_products
        tiles = elem2 * max(
            ri_tiles,
            a_tile,
            cd_tile,
            2 * eom_iblk * eom_qblk * n_products ** 2 + 4 * eom_qblk * n_products * nmo + eri_slab,
            2 * eom_iblk * ninterp ** 2 + 8 * eom_qblk * n_products ** 2,
        )
        pair_workspace = (2 if singlet else 3) * n_products * ov * elem2
        eom_work = layout + max(spectral, tiles + pair_workspace)
        # Triplet eri_amp stays on the compute device.
        eom_gpu_cache = eom_cache if offload and not singlet else 0
        eom_storage = eom_cache + cubic - eom_gpu_cache
        nwork = 1 if inp.flag_davidson else nroot
        solver_host = (6 * n_core ** 2 + (12 * nwork + 8) * n_dim) * elem2
        if inp.flag_davidson:
            max_space = min(max(40, 20 * nwork), n_dim)
            solver_host += (8 * max_space * n_dim + 8 * max_space ** 2) * elem2
            solver_host += 3 * max(0, nroot - 1) * n_dim * elem2
        elif inp.flag_diis:
            solver_host += nroot * (inp.diis_max_count + 1) * n_dim * (4 * elem + 2 * elem2)

        factor_count = nroot if inp.flag_davidson else 1
        result = (nroot * (ov + channels * response_products ** 2 + 1) + factor_count * response_products * nmo) * elem2
        guesses_host = nguess * (2 * ov + 1) * 8
        eom_host = output_host + solver_host + guesses_host + 2 * result
        result_work = nwork * (ov + channels * response_products ** 2) * elem2
        eom_work = max(eom_work, result_work) + eom_gpu_cache
        retained = (nroot - 1) * (ov + channels * response_products ** 2 + response_products * nmo + 1) * elem2 if inp.flag_davidson else 0

        cis_block = max(1, min(auxblk, (128 << 20) // (8 * norb ** 2)))
        unpack_host = cis_block * norb ** 2 * 8
        snapshot = channels * width * ov * 8
        prep_host = guesses_host + unpack_host + retained + (fit_roots * snapshot if offload else 0)
        tile = max(1, min(4, (32 << 20) // (ov * width * elem2)))
        prep_work = ((shifts + (2 * tile + channels + 3) * width) * ov
                     + cis_block * (norb ** 2 + 3 * norb * nocc + nocc ** 2 + 4 * ov + tile * width)) * elem2
        prep_work += max(3 * snapshot + 8 * (nocc ** 2 + nvir ** 2), (24 + elem2) * columns * ov)
        prep_work += 8 * fit_roots * channels * (2 * ov + 2 * n_core)
        prep_work += 0 if offload else fit_roots * snapshot
        prep_work = max(prep_work, 8 * (8 * response_products ** 2 + 2 * response_products * nmo))
        if retained:
            cross_work = (8 * response_products ** 2 + 2 * response_products * nmo) * elem2
            if not singlet:
                # The exchange tile is wider after projection into the current basis.
                limit = 100_000_000 // elem2
                tile = max(response_products ** 2, min(response_products ** 3, limit))
                projected = response_products * (int((response_products * limit) ** 0.5) + 1)
                projected = max(response_products ** 2, min(response_products ** 3, projected))
                cross_work += (3 * tile + 2 * projected) * elem2
            prep_work = max(prep_work, cross_work)

        cis_host = guesses_host
        cis_work = 0
        if internal_cis:
            cis_elements = nocc ** 2 + nvir ** 2 + (ov if singlet else 0)
            cis_ri = naux * cis_elements * elem2
            ncv = min(ov, max(20, 2 * nguess + 1))
            cis_host += max(unpack_host, (ov * (ncv + 4) + ncv * (ncv + 8)) * elem2)
            cis_host += cis_ri if offload else 0
            cis_work = cis_block * (norb ** 2 + norb * nmo + cis_elements) * elem2 + (0 if offload else cis_ri)
        elif pair_guesses:
            cis_host = max(cis_host, 2 * ov ** 2 * elem2)
        elif use_tda:
            cis_host += 8 * nguess * (4 * ov + 3 * norb ** 2)

        # Ground-state RI buffers stay live while the excited-state solver uses a copy of the state.
        if cuda:
            eom_gpu = eom_static + max(cis_work, prep_work, eom_work + (0 if offload else eom_storage))
            eom_gpu += 0 if offload else ri_bytes
            eom_cpu = max(output_host + max(cis_host, prep_host), eom_host + (eom_storage if offload else 0))
            eom_cpu += ri_bytes if offload else 0
        else:
            eom_gpu = 0
            prep_cpu = output_host + max(cis_host + cis_work, prep_host + prep_work)
            eom_cpu = ri_bytes + eom_static + max(prep_cpu, eom_host + eom_work + eom_storage)
        eom_stages.append(('singlet excited state' if singlet else 'triplet excited state', eom_cpu, eom_gpu))
        output_host += result

    # ---- gradient ----
    # BC factors retain dtype and their offload location in the gradient.
    static_host = ri_bytes
    bc_bytes = naux * (nocc * norb + norb * nvir) * elem
    ri_mo = naux * nmo * nmo * elem2
    ri_ao = naux * norb * norb * elem2
    metric = naux * naux * elem2
    aux_work = auxblk * norb * norb * elem2
    aux_mo = auxblk * nmo * nmo * elem2
    # Per-shape maxima of live A_* caches; full rank-three outputs remain cached.
    density_cache = (6 * n_amp ** 3 + n_amp ** 2 * (6 * nocc + 5 * nvir + 3 * auxblk + 2)
                     + n_amp * (4 * nocc ** 2 + 7 * nocc * nvir + 4 * nvir ** 2)
                     + n_amp * auxblk * (3 * nocc + 3 * nvir + 4) + n_amp * nmo
                     + auxblk * (2 * nocc ** 2 + 4 * nocc * nvir + 2 * nvir ** 2 + 2)
                     + 2 * nocc * nvir) * elem2
    # Every rank-four temporary has a blocked axis; bound the other three axes.
    density_shapes = ((n_amp, n_amp, n_amp, nocc), (n_amp, n_amp, n_amp, nvir),
                      (n_amp, n_amp, n_amp, auxblk), (n_amp, n_amp, nocc, auxblk),
                      (n_amp, n_amp, nvir, auxblk), (n_amp, n_amp, nocc, nvir),
                      (n_amp, nocc, nocc, auxblk))
    density_tile = max(d0 * d1 * d2 * d3 // min(d0, d1, d2, d3) for d0, d1, d2, d3 in density_shapes)
    # Two live rank-four tensors plus contraction copies and a rank-three result.
    density_block = (4 * qblk * density_tile + 2 * max(n_amp, nocc, nvir, auxblk) ** 3) * elem2
    grad_static = (12 * n_amp ** 2 + 4 * n_amp * nmo + 12 * nmo ** 2 + 3 * norb * nmo) * elem2
    density_work = density_cache + density_block
    grad_core = grad_static + max(
        2 * ri_mo + ri_ao + density_work,
        4 * ri_mo + ri_ao,
        2 * ri_mo + ri_ao + 4 * aux_mo,
        3 * ri_mo + ri_ao + max(5 * metric, metric + 2 * aux_mo),
        2 * ri_mo + 2 * ri_ao + metric + auxblk * norb * nmo * elem2 + 2 * aux_work,
        ri_mo + 2 * ri_ao + 4 * metric + 3 * aux_work,
    )
    # PySCF derivative arrays are host float64, independently of dtype2/offload.
    grad_host = max(3 * naux * naux, 3 * naux * norb * norb) * 8.0
    if inp.flag_diis:
        grad_host += 2 * inp.diis_max_count * nocc * nvir * elem2
    # Lambda direct/ring diagrams retain cubic tensors in addition to RI chunks.
    lm_direct = (4 * n_amp ** 3 + 6 * n_amp ** 2 * ninterp + 6 * qblk * n_amp ** 2) * elem2
    lm_blocks = 8 * xblk * (qblk + ninterp_block_x) * n_amp * max(nocc, nvir) * elem2
    lm_prefetch = xblk * nmo * nmo * (2 * elem + elem2)
    lm_work = bridge + core + max(a6, a7, lm_direct, lm_blocks) + chunk_gpu + diis_gpu + lm_prefetch
    lm_gpu = 0.0
    lm_cpu = 0.0
    if cuda:
        grad_gpu = grad_core + (0.0 if offload else bc_bytes)
        grad_cpu = grad_host + (bc_bytes if offload else 0.0)
    else:
        grad_gpu = 0.0
        grad_cpu = bc_bytes + grad_core + grad_host
    if not (inp.flag_lambda or inp.flag_gradient):
        lm_gpu = 0.0
        lm_cpu = 0.0
    elif cuda:
        lm_gpu = lm_work
        if offload:
            lm_cpu += static_host
        else:
            lm_gpu += static_host
    else:
        lm_cpu = lm_work + static_host
    if not inp.flag_gradient:
        grad_gpu = 0.0
        grad_cpu = 0.0
    if inp.flag_lambda or inp.flag_gradient:
        lm_cpu += output_host
    if inp.flag_gradient:
        grad_cpu += output_host

    # ---- enabled stages ----
    # PySCF keeps double-precision AO/MO arrays and packed RI factors on the host.
    reference_host = (8 * norb * norb + norb + naux * norb * (norb + 1) / 2) * 8.0
    gs_stage_cpu += reference_host
    stages = [('ground state', gs_stage_cpu, gs_stage_gpu)]
    stages.extend((name, cpu + reference_host, gpu) for name, cpu, gpu in eom_stages)
    if inp.flag_lambda or inp.flag_gradient:
        stages.append(('lambda multiplier', lm_cpu + reference_host, lm_gpu))
    if inp.flag_gradient:
        stages.append(('z-vector + gradient', grad_cpu + reference_host, grad_gpu))

    # ---- memory estimate output ----
    print("\n === memory working-set estimate ===", flush = True)
    print(" GPU:", "Yes" if cuda else "No", flush = True)
    print(" dtype bytes: %d / %d, CPU offload: %s" % (elem, elem2, offload), flush = True)
    for name, cpu, gpu in stages:
        line = " %-23s GPU %6.2f GB   CPU %6.2f GB" % (name + ':', gpu / gb, cpu / gb)
        print(line, flush = True)
    print(" (approximate live tensors; excludes CUDA context and allocator/backend caches)", flush = True)
    if cuda:
        free, total = torch.cuda.mem_get_info(inp.device)
        print("  (device total %.2f GB, currently free %.2f GB)" % (total / gb, free / gb), flush = True)
    print("", flush = True)


# =====
# Main
# =====

def solve_thc_ccsd(inp):
    """
    Run the ground-state THC-CCSD (pure THC + RI) calculation.
    inp (CCSDInput) -> out (CCSDOutput).
    """
    t_start = time.time()
    if inp.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(inp.device)
    print(" device:", inp.device, flush = True)
    print(" basis:", inp.basis, flush = True)
    print(" atom:", flush = True)
    for line in inp.atom.strip().splitlines():
        z, x, y, c = line.split()
        print(f"    {z:>2s} {float(x):12.6f} {float(y):12.6f} {float(c):12.6f}", flush = True)

    ### ground state energy ###
    out, state = solve_ground_state(inp)

    # excited-state energy
    if inp.nroot is not None and inp.nroot > 0 and (inp.singlet or inp.triplet):
        if inp.singlet:
            out = solve_singlet_excited_states(inp, out, state.copy())
            del state['A1'], state['A1v']
        if inp.triplet:
            out = solve_triplet_excited_states(inp, out, state.copy())

    ### ground state lagrangian multiplier ###
    if inp.flag_lambda or inp.flag_gradient:
        out, state = solve_ground_state_multiplier(inp, out, state)
    else:
        state.clear()

    ### z-vector equation and gradient solution ###
    if inp.flag_gradient:
        out.gradient = solve_ground_state_grad(inp, out, state)
        state.clear()

    if inp.device.type == "cuda":
        torch.cuda.synchronize(inp.device)
        peak_alloc = torch.cuda.max_memory_allocated(inp.device) / 1.0e9
        peak_reserved = torch.cuda.max_memory_reserved(inp.device) / 1.0e9
        total_memory = torch.cuda.get_device_properties(inp.device).total_memory / 1.0e9
        print("\n [CUDA] peak GPU memory: allocated %.3f GB, reserved %.3f GB (device total %.3f GB)" % (
            peak_alloc, peak_reserved, total_memory), flush = True)
    print("\n total_elapsed_seconds: %.6f s" % (time.time() - t_start), flush = True)
    return out, state

# ---- build the input (from test.py) and run the calculation ----
inp = CCSDInput(**inp_kwargs)
out, state = solve_thc_ccsd(inp)
