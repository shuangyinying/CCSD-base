# =====================================================================
# CCSD program: RI
# =====================================================================

import time
import numpy as np
import torch
from pyscf import gto, scf, df, cc, tdscf, lib, symm
import warnings
from dataclasses import dataclass, replace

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
np.set_printoptions(precision = 4, linewidth = 200, suppress = False) # suppress control numpy.matrix output format
np.set_printoptions(threshold = np.inf) # printout all

# =====================================================================
# CCSD input dataclass: everything the calculation needs as an input,
# i.e. the molecular geometry/basis and the convergence settings.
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

    # --- block ---
    vir_block: int = None
    occ_block: int = None
    aux_block: int = None

    # --- DIIS ---
    flag_diis: bool = True
    diis_max_count: int = 6
    diis_factor: float = 0.1
    diis_device: torch.device = torch.device('cpu')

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
    flag_davidson: bool = True

    # --- Lagrangian multiplier and analytic gradient ---
    flag_lambda: bool = False
    flag_gradient: bool = False

    # --- CCSD(T) ---
    flag_ccsd_t: bool = False

    # --- platform / debugging ---
    cpu_offload: bool = True
    use_compile: bool = False
    dtype: torch.dtype = torch.float32
    dtype2: torch.dtype = torch.float64
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_print: int = 0
    m_debug: int = 0

    # --- optional EOM symmetry targets ---
    singlet_target: str = None
    triplet_target: str = None

    @property
    def use_eom_davidson(self):
        return self.flag_davidson or (self.nroot or 0) > 1

# =====================
# CCSD output dataclass
# =====================

@dataclass
class CCSDOutput:
    # --- ground-state energy ---
    e_scf: float
    t1: torch.Tensor
    t2: torch.Tensor
    e_ccsd: float

    # --- perturbative triples ---
    ec_ccsd_t: float = None
    e_ccsd_t: float = None

    # --- singlet excited-state energy ---
    e_exc_s: torch.Tensor = None
    r1_s: torch.Tensor = None
    r2_s: torch.Tensor = None

    # --- triplet excited-state energy ---
    e_exc_t: torch.Tensor = None
    r1_t: torch.Tensor = None
    r2_t: torch.Tensor = None # (root, channel [+,-], K, L).

    # --- ground-state lagrangian multiplier ---
    l1: torch.Tensor = None
    l2: torch.Tensor = None

    # --- ground-state analytic gradient ---
    gradient: torch.Tensor = None

    # --- EOM convergence, in excitation-energy order ---
    ex_converged_s: torch.Tensor = None
    ex_converged_t: torch.Tensor = None
    ex_residual_s: torch.Tensor = None
    ex_residual_t: torch.Tensor = None

def print_amplitudes_t1(t1, name = "T", n = 5):
    t1_cpu = t1.cpu().numpy()
    t1_args = np.abs(t1_cpu).ravel().argsort()[::-1][:n]

    print(" largest", name, "1 amplitudes", flush = True)
    for pos in t1_args:
        value = t1_cpu.flat[pos]
        inds = np.unravel_index(pos, t1_cpu.shape)
        print("%4d  %4d            |   %18.12f" %(inds[0], inds[1], value), flush = True)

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

# =====================================================================
# Streamed CPU chunks with one-block lookahead
# =====================================================================

_PREFETCH_POOLS = {}

class _PrefetchPool:
    __slots__ = ('stream', 'events')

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
    __slots__ = ('bufs', 'size', 'block', 'device', 'stream', 'events', 'offload')

    def __init__(self, bufs, size, block, device):
        self.bufs = bufs
        self.size = size
        self.block = max(1, block)
        self.device = device
        self.offload = device.type == 'cuda'
        if self.offload:
            pool = _prefetch_pool(device)
            self.stream = pool.stream
            self.events = pool.events
        else:
            self.stream = None
            self.events = None

    def fetch(self, start, end, index):
        if not self.offload:
            return tuple(buf[start:end] for buf in self.bufs)
        with torch.cuda.stream(self.stream):
            chunk = tuple(buf[start:end].to(self.device, non_blocking = True) for buf in self.bufs)
        self.events[index].record(self.stream)
        return chunk

    def __iter__(self):
        start, end = 0, min(self.block, self.size)
        cur = self.fetch(start, end, 0)
        while start < self.size:
            next_start, next_end = end, min(end + self.block, self.size)
            nxt = self.fetch(next_start, next_end, 1) if next_start < self.size else None
            if self.offload:
                torch.cuda.current_stream(self.device).wait_event(self.events[0])
            yield start, end, *cur
            if self.offload:
                main = torch.cuda.current_stream(self.device)
                for tensor in cur:
                    tensor.record_stream(main)
            start, end, cur = next_start, next_end, nxt
            if start >= self.size:
                break
            if self.offload:
                self.events[0], self.events[1] = self.events[1], self.events[0]

# =====================================================================
# Frozen-core helpers: number of core electrons per element (by period),
# used to derive the frozen core orbitals automatically for molecules
# containing atoms from different periods.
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

def get_frozen_core_count(mol):
    n_core_e = sum(_CORE_ELECTRONS_BY_Z[z] for z in mol.atom_charges())
    return n_core_e // 2

def configure_blocks(inp, norb, naux, nocc, nvir):
    given = (inp.vir_block, inp.occ_block, inp.aux_block)
    vals = [v if v is not None and v > 0 else 16 for v in given]
    vals[0] = min(nvir, vals[0])
    if inp.device.type != "cuda":
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    b = torch.empty((), dtype = inp.dtype).element_size()
    # The streamed RI transform can hold multiple AO and MO tiles at once.
    bytes_per_aux = (4 * norb * norb + 2 * norb * max(nocc, nvir)) * b
    aux_limit = max(1, min(naux, (4 << 30) // bytes_per_aux))
    vals[2] = min(vals[2], aux_limit)
    if all(v is not None and v > 0 for v in given):
        inp.vir_block, inp.occ_block, inp.aux_block = vals
        return

    free, _ = torch.cuda.mem_get_info(inp.device)

    def choose(dim, need, budget):
        low, high, block = 1, dim, 1
        while low <= high:
            trial = (low + high) // 2
            if need(trial) <= budget:
                block = trial
                low = trial + 1
            else:
                high = trial - 1
        return block

    if inp.vir_block is None or inp.vir_block <= 0:
        vals[0] = choose(nvir, lambda x: x * (nvir ** 3 + 3.0 * nocc * nocc * nvir + 2.0 * nocc * nvir) * b, 0.05 * free)
    if inp.occ_block is None or inp.occ_block <= 0:
        tmp_vir_block = min(nvir, vals[0])
        vals[1] = choose(nocc, lambda x: max(6.0 * x * nocc * nvir * nvir + 2.0 * tmp_vir_block * nocc * nvir * x, x * nocc ** 3 + x * nocc * nvir * nvir) * b, 0.05 * free)
    if inp.aux_block is None or inp.aux_block <= 0:
        vals[2] = min(choose(naux, lambda x: x * (3.0 * norb * norb + norb * max(nocc, nvir)) * b, 0.10 * free), aux_limit)
    inp.vir_block, inp.occ_block, inp.aux_block = vals
    print(" auto blocks: vir = %d occ = %d aux = %d (free GPU memory %.2f GB)" % (*vals, free / 1e9), flush = True)

    inp.vir_block = max(1, min(nvir, inp.vir_block))
    inp.occ_block = max(1, min(nocc, inp.occ_block))
    inp.aux_block = max(1, min(naux, inp.aux_block))

# =====================================================================
# Ground-state solver: CCSDInput->(partial CCSDOutput, internal state).
# =====================================================================

def solve_ground_state(inp):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
    m_print = inp.m_print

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
        if isinstance(inp.hf_threads, bool) or not isinstance(inp.hf_threads, (int, np.integer)) or inp.hf_threads <= 0:
            raise ValueError("hf_threads must be a positive integer or None")
        with lib.with_omp_threads(int(inp.hf_threads)):
            print(" HF OpenMP threads:", lib.num_threads(), flush = True)
            e_scf = mf.kernel()
    print(" HF energy:", f"{e_scf:.6f}", "a.u.", flush = True)
    print(" HF time:  ", f"{time.time() - t_:.6f}", "s", flush = True)

    # coefficient and orbital energy
    C = torch.tensor(mf.mo_coeff, dtype = dtype, device = device)
    epsilon = torch.tensor(mf.mo_energy, dtype = dtype, device = device)

    nmo = C.shape[1]
    nocc = mol.nelectron // 2
    nvir = nmo - nocc
    norb = C.shape[0]
    use_cpu_t2 = inp.cpu_offload
    print("\n nmo =", nmo, "nvir =", nvir, "nocc =", nocc, flush = True)
    print(" tmp_T2 storage:", "CPU" if use_cpu_t2 or device.type == "cpu" else "GPU", flush = True)

    ncore = get_frozen_core_count(mol) if inp.auto_frozen_core else 0
    nocc_act = nocc - ncore
    if ncore:
        print(" frozen core: ncore =", ncore, " active occupied =", nocc_act, flush = True)
        if ncore > nocc:
            raise ValueError("frozen core ncore = %d exceeds occupied orbitals %d; check basis / ECP" % (ncore, nocc))

    # canonicalize MO ordering by energy: with symmetry = True PySCF groups
    idx = torch.cat([torch.argsort(epsilon[:nocc]), nocc + torch.argsort(epsilon[nocc:])])
    C = C[:, idx]
    epsilon = epsilon[idx]

    idx_np = idx.cpu().numpy()
    mf.mo_coeff = mf.mo_coeff[:, idx_np]
    mf.mo_energy = mf.mo_energy[idx_np]
    del idx, idx_np

    # slices for active occupied and virtual orbitals (frozen core excluded)
    o = slice(ncore, nocc)
    v = slice(nocc, nmo)

    Cvir = C[:, v]
    Cocc = C[:, o]

    # orbital energy
    eo = epsilon[ncore:nocc]
    ev = epsilon[nocc:]
    #print("\n eo:\n", eo.cpu().numpy(), flush = True)
    #print("\n ev:\n", ev.cpu().numpy(), flush = True)

    # nocc denotes the number of ACTIVE occupied orbitals (frozen-core orbitals excluded)
    nocc = nocc_act

    # orbital energy differences
    Dai = eo[None, :] - ev[:, None] # (a, i), e[i] - e[a]

    # ---- RI ----
    t_ = time.time()
    auxmol = df.addons.make_auxmol(mol, auxbasis = inp.aux_basis)
    naux = auxmol.nao_nr()
    configure_blocks(inp, norb, naux, nocc, nvir)
    aux_block = inp.aux_block
    vir_block = inp.vir_block
    occ_block = inp.occ_block
    print(" blocks: vir = %d occ = %d aux = %d" % (inp.vir_block, inp.occ_block, inp.aux_block), flush = True)

    # (alpha, beta | A)
    A_ab = df.incore.aux_e2(mol, auxmol, intor = 'int3c2e')
    A_ab = torch.tensor(A_ab.transpose(2, 0, 1), dtype = dtype)
    if device.type == 'cuda':
        A_ab = A_ab.pin_memory()

    # (Q|R)
    V_np = auxmol.intor('int2c2e')
    V = torch.tensor(V_np, dtype = dtype, device = device)
    del V_np, auxmol
    # diagonalize
    Ve, Vu = torch.linalg.eigh(V)

    # V^-1/2
    V_inv_half = ((Vu * (Ve ** -0.5)) @ Vu.T).to(dtype)
    del V, Ve, Vu

    # get the occupied-virtual RI factor
    B_Q_ab = torch.empty((naux, norb, norb), dtype = dtype, device = 'cpu', pin_memory = device.type == 'cuda')
    for Q0 in range(0, naux, aux_block):
        Q1 = min(Q0 + aux_block, naux)
        B_Q_block = torch.zeros((Q1 - Q0, norb, norb), dtype = dtype, device = device)
        for P0, P1, A_block in Prefetch((A_ab,), naux, aux_block, device):
            B_Q_block += torch.einsum('QP, Pab->Qab', V_inv_half[Q0:Q1, P0:P1], A_block)
        B_Q_ab[Q0:Q1].copy_(B_Q_block, non_blocking = device.type == 'cuda')
        del B_Q_block
    if device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()
    del A_ab, V_inv_half

    B_Q_ov = torch.empty((naux, nocc, nvir), dtype = dtype, device = device)
    for Q0 in range(0, naux, aux_block):
        Q1 = min(Q0 + aux_block, naux)
        B_Q_aq = torch.einsum('Qab, bj->Qaj', B_Q_ab[Q0:Q1].to(device, non_blocking = True), Cvir)
        B_Q_ov[Q0:Q1] = torch.einsum('Qaj, ai->Qij', B_Q_aq, Cocc)
        del B_Q_aq

    print(" naux =", naux, flush = True)
    print("\n RI matrix time:", f"{time.time() - t_:.6f}", "s", flush = True)
    print("", flush = True)

    # ---- initial integrals and amplitudes ----
    # T1-transformed
    t1 = torch.zeros((nvir, nocc), dtype = dtype, device = device)
    if use_cpu_t2:
        t2_cpu = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            t2_a = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            for Q0 in range(0, naux, aux_block):
                Q1 = min(Q0 + aux_block, naux)
                t2_a += torch.einsum('Qia, Qjb->aibj', B_Q_ov[Q0:Q1, :, a0:a1], B_Q_ov[Q0:Q1])
            denominator = (eo[None, :, None, None] + eo[None, None, None, :]
                           - ev[a0:a1, None, None, None] - ev[None, None, :, None])
            t2_cpu[a0:a1].copy_(t2_a / denominator)
            del t2_a, denominator
        t2 = t2_cpu
    else:
        t2 = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
        for Q0 in range(0, naux, aux_block):
            Q1 = min(Q0 + aux_block, naux)
            t2 += torch.einsum('Qia, Qjb->aibj', B_Q_ov[Q0:Q1], B_Q_ov[Q0:Q1])
        t2 /= eo[None, :, None, None] + eo[None, None, None, :] \
            - ev[:, None, None, None] - ev[None, None, :, None]

    def load_t2(key):
        if use_cpu_t2:
            return t2[key].to(device, non_blocking = True)
        return t2[key]

    # ---- update equations (closures over the intermediates above) ----
    def compute_correlation_body(t1, t2_a, B_Q_ov, a0, a1):
        amp = t2_a + torch.einsum('ai, bj->aibj', t1[a0:a1], t1)
        EJ = torch.zeros((), dtype = dtype, device = device)
        EK = torch.zeros((), dtype = dtype, device = device)
        for Q0 in range(0, naux, aux_block):
            Q1 = min(Q0 + aux_block, naux)
            B_Q_block = B_Q_ov[Q0:Q1]
            tmp_qbj = torch.einsum('aibj, Qia->Qbj', amp, B_Q_block[:, :, a0:a1])
            tmp_qaj = torch.einsum('aibj, Qib->Qaj', amp, B_Q_block)
            EJ += torch.einsum('Qbj, Qjb->', tmp_qbj, B_Q_block)
            EK += torch.einsum('Qaj, Qja->', tmp_qaj, B_Q_block[:, :, a0:a1])
            del B_Q_block, tmp_qbj, tmp_qaj
        return 2.0 * EJ - EK

    def compute_correlation_energy(t1, t2, dtype, device):
        if not use_cpu_t2:
            amp = t2 + torch.einsum('ai, bj->aibj', t1, t1)
            EJ = torch.zeros((), dtype = dtype, device = device)
            EK = torch.zeros((), dtype = dtype, device = device)
            for Q0 in range(0, naux, aux_block):
                Q1 = min(Q0 + aux_block, naux)
                B_Q_block = B_Q_ov[Q0:Q1]
                tmp_qbj = torch.einsum('aibj, Qia->Qbj', amp, B_Q_block)
                tmp_qaj = torch.einsum('aibj, Qib->Qaj', amp, B_Q_block)
                EJ += torch.einsum('Qbj, Qjb->', tmp_qbj, B_Q_block)
                EK += torch.einsum('Qaj, Qja->', tmp_qaj, B_Q_block)
                del B_Q_block, tmp_qbj, tmp_qaj
            return 2.0 * EJ - EK
        ec = torch.zeros((), dtype = dtype, device = device)
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            t2_a = load_t2(slice(a0, a1))
            ec += compute_correlation_body(t1, t2_a, B_Q_ov, a0, a1)
            del t2_a
        return ec

    def update_t1(t1, t2, B_l_Q_oo, B_l_Q_ov, B_l_Q_vv, Fov_hat, Fvo_hat, dtype, device):
        rhs = torch.empty((nvir, nocc), dtype = dtype, device = device)
        omega_G = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        omega_H = torch.zeros((nvir, nocc), dtype = dtype, device = device)

        for _, _, Bov, Bvv, Boo in Prefetch((B_l_Q_ov, B_l_Q_vv, B_l_Q_oo), naux, aux_block, device):
            dG, dH = update_t1_body(t2, Bov, Bvv, Boo)
            omega_G += dG
            omega_H += dH
            del Bov, Bvv, Boo, dG, dH

        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            t2_a = load_t2(slice(a0, a1))
            t2l_a = 2.0 * t2_a - t2_a.permute(0, 3, 2, 1)
            # omega_I
            omega_I = torch.einsum('aick, kc->ai', t2l_a, Fov_hat)
            # omega_J
            omega_J = Fvo_hat[a0:a1, :]
            rhs[a0:a1, :] = omega_G[a0:a1, :] + omega_H[a0:a1, :] + omega_I + omega_J
            if use_cpu_t2:
                del t2_a
            del t2l_a

        if m_print:
            print("\n omega_G:\n", omega_G.cpu().numpy(), flush = True)
            print("\n omega_H:\n", omega_H.cpu().numpy(), flush = True)
            print("\n omega_I:\n", omega_I.cpu().numpy(), flush = True)
            print("\n omega_J:\n", omega_J.cpu().numpy(), flush = True)
            print("\n omega:\n", rhs.cpu().numpy(), flush = True)
            print("\n t1_update:\n", (t1 + rhs / Dai).cpu().numpy(), flush = True)
            print("", flush = True)

        t1new = t1 + rhs / Dai
        return t1new, rhs

    def compute_F_hat_add():
        Fvv_hat_add = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        Foo_hat_add = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        for _, _, Bov in Prefetch((B_Q_ov,), naux, aux_block, device):
            qblock = Bov.size(0)
            T_A = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                t2n = load_t2((slice(None), slice(None), slice(None), slice(j0, j1)))
                T_A += 2.0 * torch.einsum('dlfn, Qnf->Qdl', t2n, Bov[:, j0:j1, :])
                T_A -= torch.einsum('fldn, Qnf->Qdl', t2n, Bov[:, j0:j1, :])
                del t2n
            Fvv_hat_add -= torch.einsum('Qcm, Qma->ca', T_A, Bov)
            Foo_hat_add += torch.einsum('Qek, Qie->ik', T_A, Bov)
            del T_A, Bov
        return Fvv_hat_add, Foo_hat_add

    def update_t2(t2, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, Foo_hat, Fvv_hat, e_add, dtype, device):
        if use_cpu_t2:
            t2new = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
            t2new.zero_()
        else:
            t2new = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
        dt2_norm_sq = torch.zeros((), dtype = dtype, device = device)

        def add_block(key, value):
            if use_cpu_t2:
                tmp_block = t2new[key].to(device, non_blocking = True)
                tmp_block += value
                t2new[key].copy_(tmp_block)
                del tmp_block
            else:
                t2new[key] += value

        Fvv_hat_add, Foo_hat_add = compute_F_hat_add()

        if m_print:
            print("\n Foo_hat_add:\n", Foo_hat_add.cpu().numpy(), flush = True)
            print("\n Fvv_hat_add:\n", Fvv_hat_add.cpu().numpy(), flush = True)

        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            w_oooo_block = torch.zeros((k1 - k0, nocc, nocc, nocc), dtype = dtype, device = device)
            for Q0, Q1, Boo in Prefetch((B_l_Q_oo,), naux, aux_block, device):
                Bov_q = B_Q_ov[Q0:Q1]
                w_oooo_block = update_t2_woooo_body(w_oooo_block, Boo, Bov_q, t2, k0, k1)
                del Boo, Bov_q
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                # omega_A
                t2_a = load_t2((slice(a0, a1), slice(k0, k1)))
                add_block((slice(a0, a1), slice(None), slice(None), slice(None)), torch.einsum('akbl, kilj->aibj', t2_a, w_oooo_block))
                del t2_a
            del w_oooo_block

        Fvv_eff = Fvv_hat + Fvv_hat_add
        Foo_eff = Foo_hat + Foo_hat_add
        del Fvv_hat_add, Foo_hat_add
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            rhs = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            cde = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            eris_vvvv = torch.zeros((a1 - a0, nvir, nvir, nvir), dtype = dtype, device = device)
            for _, _, Bvv in Prefetch((B_l_Q_vv,), naux, aux_block, device):
                eris_vvvv = update_t2_eris_vvvv_body(eris_vvvv, Bvv, a0, a1)
                del Bvv
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                t2_c = load_t2(slice(c0, c1))
                rhs += torch.einsum('cidj, acbd->aibj', t2_c, eris_vvvv[:, c0:c1])
                del t2_c
            del eris_vvvv

            eris_vovo = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            for _, _, Bvo in Prefetch((B_l_Q_vo,), naux, aux_block, device):
                eris_vovo = update_t2_eris_vovo_body(eris_vovo, Bvo, a0, a1)
                del Bvo
            rhs += eris_vovo
            del eris_vovo

            eris_oovv = torch.zeros((nocc, nocc, a1 - a0, nvir), dtype = dtype, device = device)
            for _, _, Boo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_vv), naux, aux_block, device):
                eris_oovv = update_t2_eris_oovv_body(eris_oovv, Boo, Bvv, a0, a1)
                del Boo, Bvv
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                t2_c = load_t2(slice(c0, c1))
                cde_direct = torch.einsum('cjbk, kiac->aibj', t2_c, eris_oovv[:, :, :, c0:c1])
                cde -= 0.5 * cde_direct
                cde -= cde_direct.permute(0, 3, 2, 1)
                del t2_c, cde_direct
            for b0 in range(0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                t2_b = load_t2(slice(b0, b1))
                t2l_b = 2.0 * t2_b - t2_b.permute(0, 3, 2, 1)
                cde[:, :, b0:b1, :] -= 0.5 * torch.einsum('bjck, kiac->aibj', t2l_b, eris_oovv)
                del t2_b, t2l_b
            del eris_oovv

            eris_ovvo = torch.zeros((nocc, nvir, a1 - a0, nocc), dtype = dtype, device = device)
            for Q0, Q1, Bvo in Prefetch((B_l_Q_vo,), naux, aux_block, device):
                Bov_q = B_Q_ov[Q0:Q1]
                eris_ovvo = update_t2_eris_ovvo_body(eris_ovvo, Bov_q, Bvo, a0, a1)
                del Bvo, Bov_q
            for b0 in range(0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                t2_b = load_t2(slice(b0, b1))
                t2l_b = 2.0 * t2_b - t2_b.permute(0, 3, 2, 1)
                cde[:, :, b0:b1, :] += torch.einsum('bjck, kcai->aibj', t2l_b, eris_ovvo)
                del t2_b, t2l_b
            del eris_ovvo

            t2_a = load_t2(slice(a0, a1))
            cde += torch.einsum('aicj, bc->aibj', t2_a, Fvv_eff)
            cde -= torch.einsum('aibk, kj->aibj', t2_a, Foo_eff)
            rhs += cde
            add_block((slice(a0, a1), slice(None), slice(None), slice(None)), rhs)
            add_block((slice(None), slice(None), slice(a0, a1), slice(None)), cde.permute(2, 3, 0, 1))
            del rhs, cde, t2_a

        del Fvv_eff, Foo_eff

        # Nonlinear T2*T2 contributions (the cde_nl terms in CCSD.py).
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            ovov_k = torch.einsum('Qkc, Qld->kcld', B_Q_ov[:, k0:k1, :], B_Q_ov)
            t2_b_k = load_t2((slice(None), slice(None), slice(None), slice(k0, k1)))
            t2l_b_k = 2.0 * t2_b_k - t2_b_k.permute(2, 1, 0, 3)
            ovov_spin = 0.5 * ovov_k
            ovov_spin.add_(ovov_k.permute(0, 3, 2, 1), alpha = -0.25)
            for p0 in range(0, nocc, occ_block):
                p1 = min(p0 + occ_block, nocc)
                tmp_jbld_1 = torch.einsum('cjbk, kdlc->jbld', t2_b_k[:, p0:p1, :, :], ovov_k)
                tmp_jbld_spin = torch.einsum('bjck, kcld->jbld', t2l_b_k[:, p0:p1, :, :], ovov_spin)
                for a0 in range(0, nvir, vir_block):
                    a1 = min(a0 + vir_block, nvir)
                    t2_a = load_t2(slice(a0, a1))
                    t2l_a = 2.0 * t2_a - t2_a.permute(0, 3, 2, 1)
                    cde_j = torch.einsum('aldi, jbld->aibj', t2_a, tmp_jbld_1)
                    # Materialize the occupied-exchange contribution before mutating cde_j.
                    cde_i = 0.5 * cde_j.permute(0, 3, 2, 1)
                    cde_j.mul_(0.25)
                    cde_j.add_(torch.einsum('aidl, jbld->aibj', t2l_a, tmp_jbld_spin))
                    add_block((slice(a0, a1), slice(None), slice(None), slice(p0, p1)), cde_j)
                    add_block((slice(None), slice(p0, p1), slice(a0, a1), slice(None)), cde_j.permute(2, 3, 0, 1))
                    add_block((slice(a0, a1), slice(p0, p1), slice(None), slice(None)), cde_i)
                    add_block((slice(None), slice(None), slice(a0, a1), slice(p0, p1)), cde_i.permute(2, 3, 0, 1))
                    del cde_j, cde_i, t2_a, t2l_a
                del tmp_jbld_1, tmp_jbld_spin
            del ovov_k, ovov_spin, t2_b_k, t2l_b_k

        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            denominator = (eo[None, :, None, None] + eo[None, None, None, :]
                           - ev[a0:a1, None, None, None] - ev[None, None, :, None])
            t2_a = load_t2(slice(a0, a1))
            if use_cpu_t2:
                t2new_a = t2new[a0:a1].to(device, non_blocking = True)
            else:
                t2new_a = t2new[a0:a1]
            t2new_a = t2_a + t2new_a / denominator
            t2new[a0:a1].copy_(t2new_a)
            delta = t2new_a - t2_a
            dt2_norm_sq += torch.sum(delta.pow(2))
            if e_add is not None:
                start = nvir * nocc + a0 * nocc * nvir * nocc
                end = nvir * nocc + a1 * nocc * nvir * nocc
                e_add[start:end].copy_(delta.reshape(-1))
            del t2_a, t2new_a, delta

        return t2new, dt2_norm_sq

    def compute_transformed_integrals(t1, dtype, device):
        # integral transform
        X_v = Cvir - Cocc @ t1.T
        Y_o = Cocc + Cvir @ t1

        # B_hat
        B_l_Q_oo = torch.empty((naux, nocc, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        B_l_Q_ov = torch.empty((naux, nocc, nvir), dtype = dtype, pin_memory = device.type == 'cuda')
        B_l_Q_vo = torch.empty((naux, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        B_l_Q_vv = torch.empty((naux, nvir, nvir), dtype = dtype, pin_memory = device.type == 'cuda')
        Foo_hat = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        Fov_hat = torch.zeros((nocc, nvir), dtype = dtype, device = device)
        Fvo_hat = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        Fvv_hat = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        for Q0 in range(0, naux, aux_block):
            Q1 = min(Q0 + aux_block, naux)
            B_Q_ab_Q = B_Q_ab[Q0:Q1].to(device, non_blocking = True)
            tmp1 = torch.einsum('up, Quv->Qpv', Cocc, B_Q_ab_Q)
            Boo = torch.einsum('vj, Qpv->Qpj', Y_o, tmp1)
            Bov = torch.einsum('vj, Qpv->Qpj', Cvir, tmp1)
            B_l_Q_oo[Q0:Q1].copy_(Boo)
            B_l_Q_ov[Q0:Q1].copy_(Bov)
            del tmp1
            tmp1 = torch.einsum('up, Quv->Qpv', X_v, B_Q_ab_Q)
            Bvo = torch.einsum('vj, Qpv->Qpj', Y_o, tmp1)
            Bvv = torch.einsum('vj, Qpv->Qpj', Cvir, tmp1)
            B_l_Q_vo[Q0:Q1].copy_(Bvo)
            B_l_Q_vv[Q0:Q1].copy_(Bvv)
            del B_Q_ab_Q, tmp1

            tmp_q = torch.einsum('Qkc, ck->Q', Bov, t1)
            Foo_hat += 2.0 * torch.einsum('Qij, Q->ij', Boo, tmp_q)
            Fov_hat += 2.0 * torch.einsum('Qia, Q->ia', Bov, tmp_q)
            Fvo_hat += 2.0 * torch.einsum('Qai, Q->ai', Bvo, tmp_q)
            Fvv_hat += 2.0 * torch.einsum('Qab, Q->ab', Bvv, tmp_q)
            tmp_ov = torch.einsum('Qic, ck->Qik', Bov, t1)
            Foo_hat -= torch.einsum('Qik, Qkj->ij', tmp_ov, Boo)
            Fov_hat -= torch.einsum('Qik, Qka->ia', tmp_ov, Bov)
            tmp_vv = torch.einsum('Qac, ck->Qak', Bvv, t1)
            Fvo_hat -= torch.einsum('Qak, Qki->ai', tmp_vv, Boo)
            Fvv_hat -= torch.einsum('Qak, Qkb->ab', tmp_vv, Bov)
            del Boo, Bov, Bvo, Bvv, tmp_q, tmp_ov, tmp_vv
        del X_v, Y_o

        Foo_hat += torch.diag(eo)
        Fvo_hat -= Dai * t1
        Fvv_hat += torch.diag(ev)

        if m_print:
            print("\n Foo_hat:\n", Foo_hat.cpu().numpy(), flush = True)
            print("\n Fov_hat:\n", Fov_hat.cpu().numpy(), flush = True)
            print("\n Fvo_hat:\n", Fvo_hat.cpu().numpy(), flush = True)
            print("\n Fvv_hat:\n", Fvv_hat.cpu().numpy(), flush = True)
            print("", flush = True)

        return Foo_hat, Fov_hat, Fvo_hat, Fvv_hat, B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv

    def update_t1_body(t2, Bov, Bvv, Boo):
        if not use_cpu_t2:
            tmp_ai = torch.einsum('aick, Qkc->Qai', t2, Bov)
            tmp_id = torch.einsum('cidk, Qkc->Qid', t2, Bov)
            tmp_al = torch.einsum('akdl, Qkd->Qal', t2, Bov)
        else:
            qblock = Bov.size(0)
            tmp_ai = torch.empty((qblock, nvir, nocc), dtype = dtype, device = device)
            tmp_id = torch.empty((qblock, nocc, nvir), dtype = dtype, device = device)
            tmp_al = torch.empty((qblock, nvir, nocc), dtype = dtype, device = device)
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                t2_a = load_t2(slice(a0, a1))
                tmp_ai[:, a0:a1, :] = torch.einsum('aick, Qkc->Qai', t2_a, Bov)
                tmp_al[:, a0:a1, :] = torch.einsum('akdl, Qkd->Qal', t2_a, Bov)
                del t2_a
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                t2_i = load_t2((slice(None), slice(i0, i1)))
                tmp_id[:, i0:i1] = torch.einsum('cidk, Qkc->Qid', t2_i, Bov)
                del t2_i
        # The three contraction outputs own separate storage. Form H before reusing G's input.
        tmp_al.add_(tmp_ai, alpha = -2.0)
        tmp_ai.mul_(2.0).sub_(tmp_id.transpose(1, 2))
        del tmp_id
        omega_G = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        omega_H = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            B_vv_block = Bvv[:, a0:a1, :]
            omega_G[a0:a1, :] += torch.einsum('Qci, Qac->ai', tmp_ai, B_vv_block)
            omega_H[a0:a1, :] += torch.einsum('Qal, Qli->ai', tmp_al[:, a0:a1, :], Boo)
        return omega_G, omega_H

    def update_t2_woooo_body(w_oooo_block, Boo, Bov_q, t2, k0, k1):
        w_oooo_block += torch.einsum('Qki, Qlj->kilj', Boo[:, k0:k1, :], Boo)
        ovov_k = torch.einsum('Qkc, Qld->kcld', Bov_q[:, k0:k1, :], Bov_q)
        for c0 in range(0, nvir, vir_block):
            c1 = min(c0 + vir_block, nvir)
            t2_c = t2[c0:c1] if not use_cpu_t2 else t2[c0:c1].to(device, non_blocking = True)
            w_oooo_block += torch.einsum('cidj, kcld->kilj', t2_c, ovov_k[:, c0:c1, :, :])
            del t2_c
        del ovov_k
        return w_oooo_block

    def update_t2_eris_vvvv_body(eris, Bvv, a0, a1):
        eris += torch.einsum('Qac, Qbd->acbd', Bvv[:, a0:a1, :], Bvv)
        return eris

    def update_t2_eris_vovo_body(eris, Bvo, a0, a1):
        eris += torch.einsum('Qai, Qbj->aibj', Bvo[:, a0:a1, :], Bvo)
        return eris

    def update_t2_eris_oovv_body(eris, Boo, Bvv, a0, a1):
        eris += torch.einsum('Qki, Qac->kiac', Boo, Bvv[:, a0:a1, :])
        return eris

    def update_t2_eris_ovvo_body(eris, B_Qov, Bvo, a0, a1):
        eris += torch.einsum('Qkc, Qai->kcai', B_Qov, Bvo[:, a0:a1, :])
        return eris

    if inp.use_compile and inp.device.type == "cuda" and hasattr(torch, "compile"):
        try:
            compute_correlation_body = torch.compile(compute_correlation_body)
            update_t1_body = torch.compile(update_t1_body)
            update_t2_woooo_body = torch.compile(update_t2_woooo_body)
            update_t2_eris_vvvv_body = torch.compile(update_t2_eris_vvvv_body)
            update_t2_eris_vovo_body = torch.compile(update_t2_eris_vovo_body)
            update_t2_eris_oovv_body = torch.compile(update_t2_eris_oovv_body)
            update_t2_eris_ovvo_body = torch.compile(update_t2_eris_ovvo_body)
        except Exception:
            pass

    # ---- MP2 ----
    t_ = time.time()
    ec = compute_correlation_energy(t1, t2, dtype, device)
    ec_ccsd = ec
    print(" ec: %.6f a.u." % ec.item(), flush = True)
    print(" MP2 time:  %.6f s" % (time.time() - t_), flush = True)

    # ---- CCSD iterations ----
    t_ = time.time()

    n_dim = nvir * nocc + nvir * nocc * nvir * nocc
    diis_device = inp.diis_device
    t_all = torch.empty((0, n_dim), dtype = dtype, device = diis_device)
    e_all = torch.empty((0, n_dim), dtype = dtype, device = diis_device)

    converged = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    e_convergence = inp.e_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting CCSD iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"e_conv: {e_convergence:9.2e}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
    title = "  iter       E          dE         dT   "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    for i in range(1, maxiter + 1):
        # integral transform
        Foo_hat, Fov_hat, Fvo_hat, Fvv_hat, B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv = compute_transformed_integrals(t1, dtype, device)

        # update t1 and t2
        t1, dt1 = update_t1(t1, t2, B_l_Q_oo, B_l_Q_ov, B_l_Q_vv, Fov_hat, Fvo_hat, dtype, device)
        use_diis = flag_diis and 4 <= i <= maxiter
        if use_diis:
            e_add = torch.empty(n_dim, dtype = dtype, pin_memory = device.type == 'cuda')
            e_add[:nvir * nocc].copy_((dt1 / Dai).reshape(-1))
        else:
            e_add = None
        t2, dt2_norm_sq = update_t2(t2, B_l_Q_oo, B_l_Q_vo, B_l_Q_vv, Foo_hat, Fvv_hat, e_add, dtype, device)
        # Iteration-only data; final response/lambda workspaces are rebuilt below.
        del Foo_hat, Fov_hat, Fvo_hat, Fvv_hat, B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv

        ec_ccsd = compute_correlation_energy(t1, t2, dtype, device)
        delta_e = ec_ccsd - ec

        if flag_diis:
            if i == 4:
                print("  start DIIS", flush = True)
            if use_diis:
                t_add = torch.empty(n_dim, dtype = dtype, pin_memory = device.type == 'cuda')
                t_add[:nvir * nocc].copy_(t1.reshape(-1))
                t_add[nvir * nocc:].copy_(t2.reshape(-1))
                t_all = torch.cat([t_all, t_add.to(diis_device).unsqueeze(0)], dim = 0)
                e_all = torch.cat([e_all, e_add.to(diis_device).unsqueeze(0)], dim = 0)

                t_all, e_all, t_new = diis_cal(t_all, e_all, diis_max_count, dtype, diis_device, dtype2)
                t1_new = t_new[:nvir * nocc].to(device).reshape(nvir, nocc)
                t2_new = t_new[nvir * nocc:].reshape(nvir, nocc, nvir, nocc)
                t1 = diis_factor * t1 + (1.0 - diis_factor) * t1_new
                if use_cpu_t2:
                    t2_mix = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
                    t2_mix.copy_(diis_factor * t2 + (1.0 - diis_factor) * t2_new.cpu())
                    t2 = t2_mix
                    del t2_mix
                else:
                    t2 = diis_factor * t2 + (1.0 - diis_factor) * t2_new.to(device)
                del t_add, e_add, t_new, t1_new, t2_new

        if m_print:
            print("\n t1_diis:\n", t1.cpu().numpy(), flush = True)

        dt = torch.sqrt((torch.sum(dt1.pow(2)) + dt2_norm_sq) / n_dim)
        print("%4d  %11.6f %12.4e  %10.4e" %(i, ec_ccsd.item(), delta_e.item(), dt.item()), flush = True)

        if torch.abs(delta_e) < e_convergence and dt.item() < r_convergence:
            converged = True
            break
        ec = ec_ccsd

    print(separator, flush = True)
    del t_all, e_all

    if converged:
        print(" CCSD equations converged in", i, "iterations!", flush = True)
    else:
        print(" CCSD equations failed to converge within", maxiter, "iterations!", flush = True)

    e_ccsd = ec_ccsd + e_scf
    print("\n CCSD correlation energy: ", f"{ec_ccsd.item():.6f}", "a.u.", flush = True)
    print(" total CCSD energy:       ", f"{e_ccsd.item():.6f}", "a.u.", flush = True)
    print(" CCSD equation time:      ", f"{time.time() - t_:.6f}", "s", flush = True)

    print("", flush = True)
    print_amplitudes_t1(t1, name = "T")
    if m_print:
        print("\n t1:\n", t1, flush = True)

    # CCSD(T) test
    ec_ccsd_t = None
    if inp.flag_ccsd_t:
        def compute_ccsd_t(t1, t2):
            t2 = t2.to(device)
            B_Q_oo = torch.empty((naux, nocc, nocc), dtype = dtype, device = device)
            B_Q_vv = torch.empty((naux, nvir, nvir), dtype = dtype, device = device)
            for Q0 in range(0, naux, aux_block):
                Q1 = min(Q0 + aux_block, naux)
                B_Q_block = B_Q_ab[Q0:Q1].to(device, non_blocking = True)
                B_Q_oo_tmp = torch.einsum('Qpq, pi->Qiq', B_Q_block, Cocc)
                B_Q_oo[Q0:Q1] = torch.einsum('Qiq, qj->Qij', B_Q_oo_tmp, Cocc)
                B_Q_vv_tmp = torch.einsum('Qpq, pa->Qaq', B_Q_block, Cvir)
                B_Q_vv[Q0:Q1] = torch.einsum('Qaq, qb->Qab', B_Q_vv_tmp, Cvir)
                del B_Q_block, B_Q_oo_tmp, B_Q_vv_tmp
            eris_ovvv = None
            eris_ovoo = None
            eris_ovov = None
            for Q0 in range(0, naux, aux_block):
                Q1 = min(Q0 + aux_block, naux)
                eris_ovvv_block = torch.einsum('Qia, Qbc->iabc', B_Q_ov[Q0:Q1], B_Q_vv[Q0:Q1])
                eris_ovoo_block = torch.einsum('Qia, Qjk->iajk', B_Q_ov[Q0:Q1], B_Q_oo[Q0:Q1])
                eris_ovov_block = torch.einsum('Qia, Qjb->iajb', B_Q_ov[Q0:Q1], B_Q_ov[Q0:Q1])
                if eris_ovvv is None:
                    eris_ovvv = eris_ovvv_block
                    eris_ovoo = eris_ovoo_block
                    eris_ovov = eris_ovov_block
                else:
                    eris_ovvv += eris_ovvv_block
                    eris_ovoo += eris_ovoo_block
                    eris_ovov += eris_ovov_block
                del eris_ovvv_block, eris_ovoo_block, eris_ovov_block
            eris_vvov = eris_ovvv.permute(1, 3, 0, 2)
            eris_vooo = eris_ovoo.permute(1, 0, 2, 3)
            eris_vvoo = eris_ovov.permute(1, 3, 0, 2)
            t1T = t1
            t2T = t2.permute(0, 2, 1, 3)
            fvo = torch.zeros((nvir, nocc), dtype = dtype, device = device)
            eijk = eo[:, None, None] + eo[None, :, None] + eo[None, None, :]

            def get_w(a, b, c):
                w = torch.einsum('if, fkj->ijk', eris_vvov[a, b], t2T[c])
                w -= torch.einsum('ijm, mk->ijk', eris_vooo[a], t2T[b, c])
                return w

            def get_v(a, b, c):
                v = torch.einsum('ij, k->ijk', eris_vvoo[a, b], t1T[c])
                v += torch.einsum('ij, k->ijk', t2T[a, b], fvo[c])
                return v

            def r3(w):
                return (4.0 * w + w.permute(1, 2, 0) + w.permute(2, 0, 1)
                        - 2.0 * w.permute(2, 1, 0) - 2.0 * w.permute(0, 2, 1)
                        - 2.0 * w.permute(1, 0, 2))

            et = torch.zeros((), dtype = dtype, device = device)
            for a in range(nvir):
                for b in range(a + 1):
                    for c in range(b + 1):
                        d3 = eijk - ev[a] - ev[b] - ev[c]
                        if a == c:
                            d3 = d3 * 6.0
                        elif a == b or b == c:
                            d3 = d3 * 2.0
                        wabc = get_w(a, b, c)
                        wacb = get_w(a, c, b)
                        wbac = get_w(b, a, c)
                        wbca = get_w(b, c, a)
                        wcab = get_w(c, a, b)
                        wcba = get_w(c, b, a)
                        zabc = r3(wabc + 0.5 * get_v(a, b, c)) / d3
                        zacb = r3(wacb + 0.5 * get_v(a, c, b)) / d3
                        zbac = r3(wbac + 0.5 * get_v(b, a, c)) / d3
                        zbca = r3(wbca + 0.5 * get_v(b, c, a)) / d3
                        zcab = r3(wcab + 0.5 * get_v(c, a, b)) / d3
                        zcba = r3(wcba + 0.5 * get_v(c, b, a)) / d3
                        p021 = (0, 2, 1)
                        p102, p120 = (1, 0, 2), (2, 0, 1)
                        p201, p210 = (1, 2, 0), (2, 1, 0)
                        et += torch.sum((wabc + wacb.permute(*p021) + wbac.permute(*p102)
                                        + wbca.permute(*p120) + wcab.permute(*p201)
                                        + wcba.permute(*p210)) * zabc)
                        et += torch.sum((wacb + wabc.permute(*p021) + wcab.permute(*p102)
                                        + wcba.permute(*p120) + wbac.permute(*p201)
                                        + wbca.permute(*p210)) * zacb)
                        et += torch.sum((wbac + wbca.permute(*p021) + wabc.permute(*p102)
                                        + wacb.permute(*p120) + wcba.permute(*p201)
                                        + wcab.permute(*p210)) * zbac)
                        et += torch.sum((wbca + wbac.permute(*p021) + wcba.permute(*p102)
                                        + wcab.permute(*p120) + wabc.permute(*p201)
                                        + wacb.permute(*p210)) * zbca)
                        et += torch.sum((wcab + wcba.permute(*p021) + wacb.permute(*p102)
                                        + wabc.permute(*p120) + wbca.permute(*p201)
                                        + wbac.permute(*p210)) * zcab)
                        et += torch.sum((wcba + wcab.permute(*p021) + wbca.permute(*p102)
                                        + wbac.permute(*p120) + wacb.permute(*p201)
                                        + wabc.permute(*p210)) * zcba)
                        del wabc, wacb, wbac, wbca, wcab, wcba
                        del zabc, zacb, zbac, zbca, zcab, zcba
            del B_Q_oo, B_Q_vv, eris_ovvv, eris_ovoo, eris_ovov
            return 2.0 * et

        t_t = time.time()
        ec_ccsd_t = compute_ccsd_t(t1, t2).item()
        print("\n (T) correlation:            ", f"{ec_ccsd_t:.6f}", "a.u.", flush = True)
        print(" CCSD(T) correlation energy:  %.6f a.u." % (ec_ccsd.item() + ec_ccsd_t), flush = True)
        print(" total CCSD(T) energy:       ", f"{ec_ccsd.item() + ec_ccsd_t:.6f}", "a.u.", flush = True)
        print(" CCSD(T) correction time:    ", f"{time.time() - t_t:.6f}", "s", flush = True)

        # debug
        pyscf_ccsd_t = False
        if pyscf_ccsd_t:
            ec_ccsd_t_1 = compute_ccsd_t(torch.zeros(t1.shape, dtype = t1.dtype, device = t1.device), t2).item()
            print("\n CCSD(T) A: ", f"{ec_ccsd_t_1:.6f}", "a.u.", flush = True)
            print(" CCSD(T) B: ", f"{ec_ccsd_t - ec_ccsd_t_1:.6f}", "a.u.\n", flush = True)

            t_t = time.time()
            cc_ref = cc.CCSD(mf)
            cc_ref.conv_tol = min(inp.e_convergence, 1.0e-9)
            cc_ref.max_cycle = inp.maxiter
            cc_ref.kernel()
            ec_pyscf_t = float(cc_ref.ccsd_t())
            print(" PySCF (T) correction:                  ", f"{ec_pyscf_t:.6f}", "a.u.", flush = True)
            print(" PySCF CCSD(T) correlation energy:      ", f"{cc_ref.e_corr + ec_pyscf_t:.6f}", "a.u.", flush = True)
            print(" CCSD(T) correction time:               ", f"{time.time() - t_t:.6f}", "s", flush = True)

            from pyscf.cc import ccsd_t_slow
            ec_pyscf_t_slow_ours = float(ccsd_t_slow.kernel(cc_ref, cc_ref.ao2mo(), t1 = t1.detach().cpu().numpy().T, t2 = t2.permute(1, 3, 0, 2).detach().cpu().numpy(), verbose = 0))
            print(" PySCF slow (T) with CCSD amplitudes:", f"{ec_pyscf_t_slow_ours:.6f}", "a.u.", flush = True)
            print(" CCSD(T) difference:                 ", f"{ec_ccsd_t - ec_pyscf_t:.6f}", "a.u.", flush = True)

    # ---- converged T1-transformed integrals for the multiplier ----
    Foo_hat, Fov_hat, Fvo_hat, Fvv_hat, B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv = compute_transformed_integrals(t1, dtype, device)
    del Fvo_hat
    # Refresh with the final amplitudes after the last update and DIIS.
    Fvv_hat_add, Foo_hat_add = compute_F_hat_add()

    # ---- outputs (dataclass) ----
    out = CCSDOutput(
        e_scf = e_scf,
        t1 = t1,
        t2 = t2,
        e_ccsd = e_ccsd.item(),
        ec_ccsd_t = ec_ccsd_t,
        e_ccsd_t = None if ec_ccsd_t is None else e_ccsd.item() + ec_ccsd_t,
    )

    # ---- workspace for the multiplier/gradient solver ----
    state = dict(
        mf = mf, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore, naux = naux,
        C = C, Cocc = Cocc, Cvir = Cvir, Dai = Dai, eo = eo, ev = ev, epsilon = epsilon,
        t1 = t1, t2 = t2,
        Foo_hat = Foo_hat, Fov_hat = Fov_hat, Fvv_hat = Fvv_hat,
        Foo_hat_add = Foo_hat_add, Fvv_hat_add = Fvv_hat_add,
        B_l_Q_oo = B_l_Q_oo, B_l_Q_ov = B_l_Q_ov, B_l_Q_vo = B_l_Q_vo, B_l_Q_vv = B_l_Q_vv,
        B_Q_ab = B_Q_ab, use_cpu_t2 = use_cpu_t2,
    )
    return out, state


# ==============================================================================
# Singlet excited-state solver: CCSDInput->(partial CCSDOutput, internal state).
# ==============================================================================

def eom_cis_guesses(inp, state, nroot, singlet):
    mf = state['mf']
    nocc, nvir, ncore = state['nocc'], state['nvir'], state['ncore']
    nov = nocc * nvir
    mol = mf.mol
    target = inp.singlet_target if singlet else inp.triplet_target
    gaps = -state['Dai'].detach().cpu().numpy().reshape(nov)
    use_davidson = inp.use_eom_davidson
    nguess = min(nroot + (3 if use_davidson else 0), nov)
    irreps = None
    target_irrep = None
    single_mask = double_mask = None
    if target is not None and not mol.symmetry:
        raise ValueError("EOM symmetry targets require molecular symmetry")
    if mol.symmetry and (use_davidson or target is not None):
        # Match the Abelian subgroup used by PySCF TDA.
        labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff) % 10
        occupied = ncore + nocc
        irreps = (labels[occupied:, None] ^ labels[None, ncore:occupied]).reshape(nov)
        if target is not None:
            target_irrep = symm.irrep_name2id(mol.groupname, target) % 10
            single_mask = irreps == target_irrep
            double_mask = (irreps[:, None] ^ irreps[None, :]) == target_irrep
            nguess = min(nguess, np.count_nonzero(single_mask))
    if inp.flag_cis not in ('pyscf', 'self'):
        raise ValueError("flag_cis must be 'pyscf' or 'self'")
    if not nguess:
        return [], single_mask, double_mask, 0

    cover_symmetry = use_davidson and target is None and irreps is not None and np.unique(irreps).size > 1
    sorted_singles = np.argsort(gaps)
    representatives = []
    if cover_symmetry:
        _, first = np.unique(irreps[sorted_singles], return_index = True)
        representatives = sorted_singles[np.sort(first)]

    if inp.flag_cis == 'pyscf' and state['nmo'] <= inp.cis_self_nmo:
        cis = tdscf.TDA(mf)
        cis.singlet = singlet
        cis.frozen = ncore
        cis.nstates = nguess
        cis.positive_eig_threshold = - np.inf
        cis.wfnsym = target
        if cover_symmetry:
            # Put a seed for every occupied-virtual irrep before the gap-ordered seeds.
            order = list(dict.fromkeys([*representatives, *sorted_singles[:2 * nguess]]))
            a, i = np.divmod(order, nocc)
            x0 = np.zeros((len(order), nov))
            x0[np.arange(len(order)), i * nvir + a] = 1.0
            cis.kernel(x0 = x0)
        else:
            cis.kernel()
        guesses = [x.T.reshape(nov).copy() for x, _ in cis.xy]
    else:
        from scipy.sparse.linalg import LinearOperator, eigsh

        active = np.flatnonzero(single_mask) if single_mask is not None else np.arange(nov)
        if nguess >= len(active):
            guesses = []
            for index in active:
                guess = np.zeros(nov)
                guess[index] = 1.0
                guesses.append(guess)
        else:
            Dai, t1 = state['Dai'], state['t1']
            factors = (state['B_l_Q_oo'], state['B_l_Q_ov'], state['B_l_Q_vv'])

            def cis_matvec(vector):
                full = np.zeros(nov)
                full[active] = vector
                x = torch.as_tensor(full, dtype = inp.dtype, device = inp.device).reshape(nvir, nocc)
                result = - Dai * x
                for _, _, Boo, Bov, Bvv in Prefetch(factors, state['naux'], inp.aux_block, inp.device):
                    Boo = Boo - torch.einsum('Qic, cj->Qij', Bov, t1)
                    Bvv = Bvv + torch.einsum('ai, Qib->Qab', t1, Bov)
                    tmp = torch.einsum('Qij, bj->Qib', Boo, x)
                    result -= 0.5 * torch.einsum('Qib, Qab->ai', tmp, Bvv)
                    del tmp
                    tmp = torch.einsum('Qji, bj->Qib', Boo, x)
                    result -= 0.5 * torch.einsum('Qib, Qba->ai', tmp, Bvv)
                    del tmp
                    if singlet:
                        tmp = torch.einsum('Qjb, bj->Q', Bov, x)
                        result += 2.0 * torch.einsum('Qia, Q->ai', Bov, tmp)
                        del tmp
                    del Boo, Bov, Bvv
                return result.detach().cpu().numpy().reshape(nov)[active].astype(np.float64)

            operator = LinearOperator((len(active), len(active)), matvec = cis_matvec, dtype = np.float64)
            tolerance = max(0.1 * inp.r_convergence, 10.0 * torch.finfo(inp.dtype).eps)
            start = np.random.default_rng(0).normal(size = len(active))
            _, vectors = eigsh(operator, k = nguess, which = 'SA', tol = tolerance, maxiter = max(100, inp.maxiter * len(active)), v0 = start)
            guesses = []
            for column in vectors.T:
                guess = np.zeros(nov)
                guess[active] = column
                guesses.append(guess)
    if cover_symmetry:
        covered = {irreps[np.argmax(np.abs(guess))] for guess in guesses}
        for index in representatives:
            if irreps[index] not in covered:
                guess = np.zeros(nov)
                guess[index] = 1.0
                guesses.append(guess)
    return guesses, single_mask, double_mask, len(guesses) if cover_symmetry else 0


def eom_convergence(energies, vectors, residuals, tolerance):
    converged = np.isfinite(energies) & (residuals < tolerance)
    for root in range(1, len(energies)):
        if not converged[root]:
            continue
        for previous in range(root):
            if not converged[previous] or abs(energies[root] - energies[previous]) >= 10.0 * tolerance:
                continue
            overlap = abs(np.dot(vectors[root], vectors[previous]))
            if overlap > 1.0 - min(10.0 * tolerance, 1.0e-4):
                converged[root] = False
                warnings.warn(f"EE-EOM-CCSD roots {previous + 1} and {root + 1} converged to the same state.", RuntimeWarning)
                break
    return converged


def solve_singlet_excited_states(inp, out, state):
    dtype = inp.dtype
    dtype2 = torch.float64 if inp.use_eom_davidson else inp.dtype2
    device = inp.device
    m_print = inp.m_print

    # unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    naux = state['naux']
    Dai = state['Dai']
    t1 = state['t1']
    t2 = state['t2']
    Foo_hat = state['Foo_hat']
    Fov_hat = state['Fov_hat']
    Fvv_hat = state['Fvv_hat']
    Foo_hat_add = state['Foo_hat_add']
    Fvv_hat_add = state['Fvv_hat_add']
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    use_cpu_t2 = state['use_cpu_t2']

    nov = nvir * nocc
    nphysical = nov + nov * (nov + 1) // 2
    nroot = min(inp.nroot, nphysical)
    if nroot < 1:
        raise ValueError("No active singlet excitations are available")
    cis_guesses, single_mask, double_mask, search_roots = eom_cis_guesses(inp, state, nroot, singlet = True)

    state.clear()

    aux_block = inp.aux_block
    vir_block = inp.vir_block
    occ_block = inp.occ_block

    if use_cpu_t2:
        def load_t2(key):
            return t2[key].to(device, non_blocking = True)

        def load_r2(r2, key):
            return r2[key].to(device, non_blocking = True)
    else:
        def load_t2(key):
            return t2[key]

        def load_r2(r2, key):
            return r2[key]

    # ---- excitation vectors ----
    n_dim = nov + nov * nov

    def vector_to_amplitudes(vector):
        r1 = torch.as_tensor(vector[:nov].copy(), dtype = dtype, device = device).reshape(nvir, nocc)
        r2 = torch.as_tensor(vector[nov:].copy(), dtype = dtype).reshape(nvir, nocc, nvir, nocc)
        if use_cpu_t2:
            if device.type == 'cuda':
                r2 = r2.pin_memory()
        else:
            r2 = r2.to(device)
        return r1, r2

    def amplitudes_to_vector(r1, r2):
        vector = torch.empty(n_dim, dtype = dtype2).numpy()
        vector[:nov] = r1.detach().cpu().numpy().reshape(-1)
        vector[nov:] = r2.detach().cpu().numpy().reshape(-1)
        return vector

    # ---- response intermediates and update equations ----
    Foo = Foo_hat + Foo_hat_add
    Fvv = Fvv_hat + Fvv_hat_add

    def compute_B_bar(r1, Boo, Bov, Bvv):
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
        Bvo_bar = torch.einsum('Qac, ci->Qai', Bvv, r1) - torch.einsum('ak, Qki->Qai', r1, Boo)
        return Boo_bar, Bvo_bar, Bvv_bar

    def compute_F_bar(r1):
        Foo_bar = Fov_hat @ r1
        Fov_bar = torch.zeros((nocc, nvir), dtype = dtype, device = device)
        Fvo_bar = Fvv_hat @ r1 - r1 @ Foo_hat
        Fvv_bar = - r1 @ Fov_hat
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
            Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar_body(r1, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Boo, Bov, Bvo, Bvv)
            del Boo, Bov, Bvo, Bvv
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def update_r1_body(r2, Boo, Bov, Bvv, Boo_bar, Bvv_bar):
        dr1 = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        Foo_bar_add = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        Fvv_bar_add = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        for c0 in range(0, nvir, vir_block):
            c1 = min(c0 + vir_block, nvir)
            t2c = load_t2(slice(c0, c1))
            T_A = 2.0 * torch.einsum('cidk, Qkd->Qci', t2c, Bov)
            T_A -= torch.einsum('ckdi, Qkd->Qci', t2c, Bov)
            del t2c
            r2c = load_r2(r2, slice(c0, c1))
            R_A = 2.0 * torch.einsum('cidk, Qkd->Qci', r2c, Bov)
            R_A -= torch.einsum('ckdi, Qkd->Qci', r2c, Bov)
            del r2c
            # rho_G and rho_H share the spin-adapted amplitude contractions.
            dr1 += torch.einsum('Qci, Qac->ai', T_A, Bvv_bar[:, :, c0:c1])
            dr1 += torch.einsum('Qci, Qac->ai', R_A, Bvv[:, :, c0:c1])
            dr1[c0:c1] -= torch.einsum('Qck, Qki->ci', T_A, Boo_bar)
            dr1[c0:c1] -= torch.einsum('Qck, Qki->ci', R_A, Boo)
            # The doubles Fock response uses the same R_A.
            Fvv_bar_add[c0:c1] -= torch.einsum('Qcm, Qmb->cb', R_A, Bov)
            Foo_bar_add += torch.einsum('Qcj, Qkc->kj', R_A, Bov[:, :, c0:c1])
            del T_A, R_A
        return dr1, Foo_bar_add, Fvv_bar_add

    def update_r1(r1, r2, Fov_bar, Fvo_bar):
        rhs1 = Fvo_bar.clone()
        Foo_bar_add = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        Fvv_bar_add = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
            Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
            Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
            dr1, dFoo, dFvv = update_r1_body(r2, Boo, Bov, Bvv, Boo_bar, Bvv_bar)
            rhs1 += dr1
            Foo_bar_add += dFoo
            Fvv_bar_add += dFvv
            del Boo, Bov, Bvv, Boo_bar, Bvv_bar, dr1, dFoo, dFvv
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            t2a = load_t2(slice(a0, a1))
            t2l_a = 2.0 * t2a - t2a.permute(0, 3, 2, 1)
            del t2a
            r2a = load_r2(r2, slice(a0, a1))
            r2l_a = 2.0 * r2a - r2a.permute(0, 3, 2, 1)
            del r2a
            # rho_I
            rhs1[a0:a1] += torch.einsum('aick, kc->ai', t2l_a, Fov_bar)
            rhs1[a0:a1] += torch.einsum('aick, kc->ai', r2l_a, Fov_hat)
            del t2l_a, r2l_a
        return rhs1, Foo_bar_add, Fvv_bar_add

    def update_r2(r1, r2, Foo_bar, Fvv_bar):
        def add_block(key, value):
            if use_cpu_t2:
                tmp_block = rhs2[key].to(device, non_blocking = True)
                tmp_block += value
                rhs2[key].copy_(tmp_block)
                del tmp_block
            else:
                rhs2[key] += value

        if use_cpu_t2:
            rhs2 = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
            cde = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        else:
            rhs2 = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
            cde = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
        rhs2.zero_()
        # rho_A is independent of the output virtual block.
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            w_oooo = torch.zeros((k1 - k0, nocc, nocc, nocc), dtype = dtype, device = device)
            w_oooo_bar = torch.zeros((k1 - k0, nocc, nocc, nocc), dtype = dtype, device = device)
            for _, _, Boo, Bov in Prefetch((B_l_Q_oo, B_l_Q_ov), naux, aux_block, device):
                w_oooo, w_oooo_bar = update_r2_woooo_body(w_oooo, w_oooo_bar, r1, r2, Boo, Bov, k0, k1)
                del Boo, Bov
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                t2a = load_t2((slice(a0, a1), slice(k0, k1)))
                r2a = load_r2(r2, (slice(a0, a1), slice(k0, k1)))
                rho_a = torch.einsum('akbl, kilj->aibj', r2a, w_oooo)
                rho_a += torch.einsum('akbl, kilj->aibj', t2a, w_oooo_bar)
                add_block(slice(a0, a1), rho_a)
                del t2a, r2a, rho_a
            del w_oooo, w_oooo_bar
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            t2a = load_t2(slice(a0, a1))
            t2l_a = 2.0 * t2a - t2a.permute(0, 3, 2, 1)

            r2a = load_r2(r2, slice(a0, a1))
            r2l_a = 2.0 * r2a - r2a.permute(0, 3, 2, 1)

            rho_a = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            # rho_E
            cde_a = torch.einsum('aicj, bc->aibj', r2a, Fvv) - torch.einsum('aibk, kj->aibj', r2a, Foo)
            cde_a += torch.einsum('aicj, bc->aibj', t2a, Fvv_bar) - torch.einsum('aibk, kj->aibj', t2a, Foo_bar)
            for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
                Boo_bar, Bvo_bar, Bvv_bar = compute_B_bar(r1, Boo, Bov, Bvv)
                # rho_F
                rho_a = update_r2_eris_vovo_body(rho_a, Bvo, Bvo_bar, a0, a1)
                # Accumulate the internal c sum before the final rho_B contraction.
                rho_a = update_r2_eris_vvvv_body(rho_a, r2, Bov, Bvv, Bvv_bar, a0, a1)
                del Boo, Bov, Bvo, Bvv, Boo_bar, Bvo_bar, Bvv_bar

            # Sum auxiliary blocks before the rho_C amplitude contractions.
            eris_oovv = torch.zeros((nocc, nocc, a1 - a0, nvir), dtype = dtype, device = device)
            eris_oovv_bar = torch.zeros((nocc, nocc, a1 - a0, nvir), dtype = dtype, device = device)
            for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
                eris_oovv, eris_oovv_bar = update_r2_eris_oovv_body(eris_oovv, eris_oovv_bar, r1, t2a, r2a, Boo, Bov, Bvv, a0, a1)
                del Boo, Bov, Bvv
            rho_C = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                t2c = load_t2(slice(c0, c1))
                r2c = load_r2(r2, slice(c0, c1))
                # rho_C
                rho_C -= torch.einsum('cjbk, kiac->aibj', r2c, eris_oovv[:, :, :, c0:c1])
                rho_C -= torch.einsum('cjbk, kiac->aibj', t2c, eris_oovv_bar[:, :, :, c0:c1])
                del t2c, r2c
            cde_a += 0.5 * rho_C + rho_C.permute(0, 3, 2, 1)
            del eris_oovv, eris_oovv_bar, rho_C

            # Release the rho_C intermediates before constructing rho_D.
            eris_ovvo = torch.zeros((nocc, nvir, a1 - a0, nocc), dtype = dtype, device = device)
            eris_ovvo_bar = torch.zeros((nocc, nvir, a1 - a0, nocc), dtype = dtype, device = device)
            for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
                eris_ovvo, eris_ovvo_bar = update_r2_eris_ovvo_body(eris_ovvo, eris_ovvo_bar, r1, t2l_a, r2l_a, Boo, Bov, Bvo, Bvv, a0, a1)
                del Boo, Bov, Bvo, Bvv
            for b0 in range(0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                t2b = load_t2(slice(b0, b1))
                t2l_b = 2.0 * t2b - t2b.permute(0, 3, 2, 1)
                del t2b
                r2b = load_r2(r2, slice(b0, b1))
                r2l_b = 2.0 * r2b - r2b.permute(0, 3, 2, 1)
                del r2b
                cde_a[:, :, b0:b1] += 0.5 * torch.einsum('bjck, kcai->aibj', r2l_b, eris_ovvo)
                cde_a[:, :, b0:b1] += 0.5 * torch.einsum('bjck, kcai->aibj', t2l_b, eris_ovvo_bar)
                del t2l_b, r2l_b
            del eris_ovvo, eris_ovvo_bar
            add_block(slice(a0, a1), rho_a)
            cde[a0:a1].copy_(cde_a)
            del t2a, r2a, t2l_a, r2l_a, rho_a, cde_a
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            cde_a = cde[a0:a1].to(device, non_blocking = True)
            cde_b = cde[:, :, a0:a1].to(device, non_blocking = True)
            add_block(slice(a0, a1), cde_a + cde_b.permute(2, 3, 0, 1))
            del cde_a, cde_b
        del cde
        # Keep the full-vector action in the pair-symmetric excitation space.
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            for b0 in range(a0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                rhs_ab = rhs2[a0:a1, :, b0:b1].to(device, non_blocking = True)
                rhs_ba = rhs2[b0:b1, :, a0:a1].to(device, non_blocking = True)
                tmp_ab = 0.5 * (rhs_ab + rhs_ba.permute(2, 3, 0, 1))
                rhs2[a0:a1, :, b0:b1].copy_(tmp_ab)
                rhs2[b0:b1, :, a0:a1].copy_(tmp_ab.permute(2, 3, 0, 1))
                del rhs_ab, rhs_ba, tmp_ab
        return rhs2

    def compute_F_bar_body(r1, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Boo, Bov, Bvo, Bvv):
        tmp_q = torch.einsum('Qkc, ck->Q', Bov, r1)
        tmp_oo = torch.einsum('Qic, ck->Qik', Bov, r1)
        tmp_vo = torch.einsum('Qac, ck->Qak', Bvv, r1)
        Foo_bar += 2.0 * torch.einsum('Qij, Q->ij', Boo, tmp_q) - torch.einsum('Qik, Qkj->ij', tmp_oo, Boo)
        Fov_bar += 2.0 * torch.einsum('Qia, Q->ia', Bov, tmp_q) - torch.einsum('Qik, Qka->ia', tmp_oo, Bov)
        Fvo_bar += 2.0 * torch.einsum('Qai, Q->ai', Bvo, tmp_q) - torch.einsum('Qak, Qki->ai', tmp_vo, Boo)
        Fvv_bar += 2.0 * torch.einsum('Qab, Q->ab', Bvv, tmp_q) - torch.einsum('Qak, Qkb->ab', tmp_vo, Bov)
        del Boo, Bov, Bvo, Bvv, tmp_q, tmp_oo, tmp_vo
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def update_r2_woooo_body(w_oooo, w_oooo_bar, r1, r2, Boo, Bov, k0, k1):
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        w_oooo += torch.einsum('Qki, Qlj->kilj', Boo[:, k0:k1], Boo)
        w_oooo_bar += torch.einsum('Qki, Qlj->kilj', Boo_bar[:, k0:k1], Boo)
        w_oooo_bar += torch.einsum('Qki, Qlj->kilj', Boo[:, k0:k1], Boo_bar)
        for q in range(Bov.size(0)):
            tmp_kidj = torch.zeros((k1 - k0, nocc, nvir, nocc), dtype = dtype, device = device)
            tmp_kidj_bar = torch.zeros((k1 - k0, nocc, nvir, nocc), dtype = dtype, device = device)
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                t2c = load_t2(slice(c0, c1))
                r2c = load_r2(r2, slice(c0, c1))
                tmp_kidj += torch.einsum('cidj, kc->kidj', t2c, Bov[q, k0:k1, c0:c1])
                tmp_kidj_bar += torch.einsum('cidj, kc->kidj', r2c, Bov[q, k0:k1, c0:c1])
                del t2c, r2c
            w_oooo += torch.einsum('kidj, ld->kilj', tmp_kidj, Bov[q])
            w_oooo_bar += torch.einsum('kidj, ld->kilj', tmp_kidj_bar, Bov[q])
            del tmp_kidj, tmp_kidj_bar
        del Boo, Bov, Boo_bar
        return w_oooo, w_oooo_bar

    def update_r2_eris_vovo_body(rho_a, Bvo, Bvo_bar, a0, a1):
        rho_a += torch.einsum('Qai, Qbj->aibj', Bvo_bar[:, a0:a1], Bvo)
        rho_a += torch.einsum('Qai, Qbj->aibj', Bvo[:, a0:a1], Bvo_bar)
        return rho_a

    def update_r2_eris_vvvv_body(rho_a, r2, Bov, Bvv, Bvv_bar, a0, a1):
        for q in range(Bov.size(0)):
            tmp_aidj = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            tmp_aidj_bar = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                t2c = load_t2(slice(c0, c1))
                r2c = load_r2(r2, slice(c0, c1))
                tmp_aidj += torch.einsum('cidj, ac->aidj', t2c, Bvv[q, a0:a1, c0:c1])
                tmp_aidj_bar += torch.einsum('cidj, ac->aidj', r2c, Bvv[q, a0:a1, c0:c1])
                tmp_aidj_bar += torch.einsum('cidj, ac->aidj', t2c, Bvv_bar[q, a0:a1, c0:c1])
                del t2c, r2c
            rho_a += torch.einsum('aidj, bd->aibj', tmp_aidj_bar, Bvv[q])
            rho_a += torch.einsum('aidj, bd->aibj', tmp_aidj, Bvv_bar[q])
            del tmp_aidj, tmp_aidj_bar
        return rho_a

    def update_r2_eris_oovv_body(eris_oovv, eris_oovv_bar, r1, t2a, r2a, Boo, Bov, Bvv, a0, a1):
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
        # rho_C intermediates
        eris_oovv += torch.einsum('Qki, Qac->kiac', Boo, Bvv[:, a0:a1])
        for q in range(Bov.size(0)):
            tmp_akli = torch.einsum('aldi, kd->akli', t2a, Bov[q])
            eris_oovv -= 0.5 * torch.einsum('akli, lc->kiac', tmp_akli, Bov[q])
            del tmp_akli
        eris_oovv_bar += torch.einsum('Qki, Qac->kiac', Boo_bar, Bvv[:, a0:a1])
        eris_oovv_bar += torch.einsum('Qki, Qac->kiac', Boo, Bvv_bar[:, a0:a1])
        for q in range(Bov.size(0)):
            tmp_akli = torch.einsum('aldi, kd->akli', r2a, Bov[q])
            eris_oovv_bar -= 0.5 * torch.einsum('akli, lc->kiac', tmp_akli, Bov[q])
            del tmp_akli
        del Boo, Bov, Bvv, Boo_bar, Bvv_bar
        return eris_oovv, eris_oovv_bar

    def update_r2_eris_ovvo_body(eris_ovvo, eris_ovvo_bar, r1, t2l_a, r2l_a, Boo, Bov, Bvo, Bvv, a0, a1):
        Boo_bar, Bvo_bar, Bvv_bar = compute_B_bar(r1, Boo, Bov, Bvv)
        # rho_D intermediates
        eris_ovvo += 2.0 * torch.einsum('Qkc, Qai->kcai', Bov, Bvo[:, a0:a1])
        eris_ovvo -= torch.einsum('Qki, Qac->kcai', Boo, Bvv[:, a0:a1])
        tmp_qai = torch.einsum('aidl, Qld->Qai', t2l_a, Bov)
        eris_ovvo += torch.einsum('Qai, Qkc->kcai', tmp_qai, Bov)
        del tmp_qai
        for q in range(Bov.size(0)):
            tmp_aikl = torch.einsum('aidl, kd->aikl', t2l_a, Bov[q])
            eris_ovvo -= 0.5 * torch.einsum('aikl, lc->kcai', tmp_aikl, Bov[q])
            del tmp_aikl
        eris_ovvo_bar += 2.0 * torch.einsum('Qkc, Qai->kcai', Bov, Bvo_bar[:, a0:a1])
        eris_ovvo_bar -= torch.einsum('Qki, Qac->kcai', Boo_bar, Bvv[:, a0:a1])
        eris_ovvo_bar -= torch.einsum('Qki, Qac->kcai', Boo, Bvv_bar[:, a0:a1])
        tmp_qai = torch.einsum('aidl, Qld->Qai', r2l_a, Bov)
        eris_ovvo_bar += torch.einsum('Qai, Qkc->kcai', tmp_qai, Bov)
        del tmp_qai
        for q in range(Bov.size(0)):
            tmp_aikl = torch.einsum('aidl, kd->aikl', r2l_a, Bov[q])
            eris_ovvo_bar -= 0.5 * torch.einsum('aikl, lc->kcai', tmp_aikl, Bov[q])
            del tmp_aikl
        del Boo, Bov, Bvo, Bvv, Boo_bar, Bvo_bar, Bvv_bar
        return eris_ovvo, eris_ovvo_bar

    if inp.use_compile and inp.device.type == "cuda" and hasattr(torch, "compile"):
        try:
            compute_B_bar = torch.compile(compute_B_bar)
            compute_F_bar_body = torch.compile(compute_F_bar_body)
            update_r1_body = torch.compile(update_r1_body)
            update_r2_woooo_body = torch.compile(update_r2_woooo_body)
            update_r2_eris_vvvv_body = torch.compile(update_r2_eris_vvvv_body)
            update_r2_eris_vovo_body = torch.compile(update_r2_eris_vovo_body)
            update_r2_eris_oovv_body = torch.compile(update_r2_eris_oovv_body)
            update_r2_eris_ovvo_body = torch.compile(update_r2_eris_ovvo_body)
        except Exception:
            pass

    # ---- right Jacobian action ----
    def matvec(vector):
        r1, r2 = vector_to_amplitudes(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1, Foo_bar_add, Fvv_bar_add = update_r1(r1, r2, Fov_bar, Fvo_bar)
        rho2 = update_r2(r1, r2, Foo_bar + Foo_bar_add, Fvv_bar + Fvv_bar_add)
        if m_print:
            print("\n rho1:\n", rho1.cpu().numpy(), flush = True)
        vector = amplitudes_to_vector(rho1, rho2)
        del r1, r2, rho1, rho2, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Foo_bar_add, Fvv_bar_add
        return vector

    # ---- singlet excitation guesses and preconditioner ----
    diagonal = torch.empty(n_dim, dtype = dtype2).numpy()
    Dai_cpu = Dai.detach().cpu()
    diagonal[:nov] = - Dai_cpu.numpy().reshape(-1)
    for a0 in range(0, nvir, vir_block):
        a1 = min(a0 + vir_block, nvir)
        start = nov + a0 * nocc * nov
        end = nov + a1 * nocc * nov
        denominator = Dai_cpu[a0:a1, :, None, None] + Dai_cpu[None, None, :, :]
        diagonal[start:end] = - denominator.detach().cpu().numpy().reshape(-1)
        del denominator
    del Dai_cpu

    guesses = []
    for singles in cis_guesses:
        vector = np.zeros(n_dim, dtype = diagonal.dtype)
        vector[:nov] = singles
        guesses.append(vector / np.linalg.norm(vector))
    del cis_guesses
    if len(guesses) < nroot:
        if single_mask is None:
            sorted_indices = np.argsort(diagonal)
        else:
            allowed = np.concatenate((single_mask, double_mask.reshape(-1)))
            sorted_indices = np.flatnonzero(allowed)
            sorted_indices = sorted_indices[np.argsort(diagonal[sorted_indices])]
            del allowed
        for index in sorted_indices:
            if len(guesses) >= nroot:
                break
            vector = torch.zeros(n_dim, dtype = dtype2).numpy()
            vector[index] = 1.0
            # Keep double-excitation guesses in the pair-symmetric subspace.
            if index >= nov:
                r2 = vector[nov:].reshape(nvir, nocc, nvir, nocc)
                r2[:] = 0.5 * (r2 + r2.transpose(2, 3, 0, 1))
            for guess in guesses:
                vector -= np.dot(vector, guess) * guess
            norm = np.linalg.norm(vector)
            if norm > 1.0e-10:
                guesses.append(vector / norm)

        del sorted_indices
    if len(guesses) < nroot:
        raise ValueError("The selected singlet excitation space has fewer directions than requested roots")

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence

    if inp.use_eom_davidson:
        print("\n starting CCSD singlet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"  conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "  ave_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        max_space = max(32, 10 * nroot, 3 * search_roots)
        lindep = max(10.0 * torch.finfo(dtype2).eps, 1.0e-12)
        diagonal_t = torch.as_tensor(diagonal, dtype = dtype2)
        basis = []
        sigma_basis = []

        single_excluded = torch.from_numpy(~ single_mask) if single_mask is not None else None
        double_excluded = torch.from_numpy(~ double_mask.reshape(-1)) if double_mask is not None else None

        def orthogonalize(vector, basis_vectors):
            if single_mask is not None:
                vector[:nov].masked_fill_(single_excluded, 0.0)
                vector[nov:].masked_fill_(double_excluded, 0.0)
            norm = torch.linalg.vector_norm(vector)
            if not torch.isfinite(norm) or norm < torch.finfo(dtype2).tiny:
                return None
            vector = vector / norm
            # Two passes keep the trial space orthogonal near convergence.
            for _ in range(2):
                for previous in basis_vectors:
                    vector -= torch.dot(previous, vector) * previous
            norm = torch.linalg.vector_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            return vector / norm

        for guess in guesses:
            vector = orthogonalize(torch.as_tensor(guess, dtype = dtype2).clone(), basis)
            if vector is not None:
                basis.append(vector)
                sigma_basis.append(torch.as_tensor(matvec(vector.numpy()), dtype = dtype2))
        del guesses, guess
        if len(basis) < nroot:
            raise RuntimeError("Davidson initial vectors are linearly dependent")

        for davidson_i in range(1, maxiter + 1):
            V = torch.stack(basis, dim = 1)
            AV = torch.stack(sigma_basis, dim = 1)
            h_sub = V.T @ AV
            eigenvalues, coefficients = torch.linalg.eig(h_sub)
            real_roots = torch.abs(eigenvalues.imag) < 1.0e-7 + 1.0e-5 * torch.abs(eigenvalues.real)
            indices = torch.where(real_roots)[0]
            indices = indices[torch.argsort(eigenvalues.real[indices])]
            if len(indices) < nroot:
                raise RuntimeError("Davidson subspace has too few real excitation roots")
            # Expand the seeded symmetry sectors before concentrating on the lowest roots.
            active_roots = min(len(indices), max(nroot, search_roots)) if davidson_i <= 6 else nroot
            keep = indices[:min(max(2 * nroot, active_roots), len(indices))]
            ritz_vectors = V @ coefficients[:, keep].real
            norms = torch.linalg.vector_norm(ritz_vectors, dim = 0)
            ritz_vectors /= norms
            ritz_sigma = AV @ coefficients[:, keep].real
            ritz_sigma /= norms
            omega = eigenvalues.real[keep[:active_roots]]
            residual = ritz_sigma[:, :active_roots] - ritz_vectors[:, :active_roots] * omega
            residual_norm = torch.linalg.vector_norm(residual, dim = 0)
            # Validate converged roots against the actual orbital contractions.
            refresh_sigma = False
            verified = torch.all(residual_norm < r_convergence).item() or davidson_i == maxiter
            if verified:
                for root in range(active_roots):
                    sigma = torch.as_tensor(matvec(ritz_vectors[:, root].numpy()), dtype = dtype2)
                    residual[:, root] = sigma - omega[root] * ritz_vectors[:, root]
                    residual_norm[root] = torch.linalg.vector_norm(residual[:, root])
                    del sigma
                refresh_sigma = not torch.all(residual_norm < r_convergence).item()
            e_exc = omega[:nroot].numpy().copy()
            vectors = [ritz_vectors[:, root].numpy().copy() for root in range(nroot)]
            final_residual = residual_norm[:nroot].numpy().copy() if verified else None
            print(f"{davidson_i:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            print(f"   {residual_norm[:nroot].mean().item():10.4e}", flush = True)
            if torch.all(residual_norm < r_convergence) or davidson_i == maxiter:
                break

            corrections = []
            for root in range(active_roots):
                if residual_norm[root] < r_convergence:
                    continue
                denominator = omega[root] - diagonal_t
                negative = denominator < 0
                denominator = torch.clamp(torch.abs(denominator), min = 1.0e-8)
                denominator[negative] *= -1.0
                correction = residual[:, root] / denominator
                vector = orthogonalize(correction, basis + corrections)
                if vector is not None:
                    corrections.append(vector)
                del denominator, negative, correction
            if not corrections and not refresh_sigma:
                warnings.warn("Davidson subspace cannot be expanded further.", RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis, sigma_basis = [], []
                for root in range(len(keep)):
                    vector = ritz_vectors[:, root].clone()
                    sigma = torch.as_tensor(matvec(vector.numpy()), dtype = dtype2) if refresh_sigma else ritz_sigma[:, root].clone()
                    # Apply every basis transformation to its cached sigma partner.
                    for _ in range(2):
                        for previous, previous_sigma in zip(basis, sigma_basis):
                            coefficient = torch.dot(previous, vector)
                            vector -= coefficient * previous
                            sigma -= coefficient * previous_sigma
                    norm = torch.linalg.vector_norm(vector)
                    if torch.isfinite(norm) and norm >= lindep:
                        basis.append(vector / norm)
                        sigma_basis.append(sigma / norm)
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
            del V, AV, h_sub, eigenvalues, coefficients, real_roots, indices, keep, ritz_vectors, norms, ritz_sigma, omega, residual, residual_norm, corrections
        del basis, sigma_basis, diagonal_t, V, AV, h_sub, eigenvalues, coefficients, real_roots, indices, keep, ritz_vectors, norms, ritz_sigma, omega, residual, residual_norm
        if final_residual is None:
            final_residual = np.asarray([np.linalg.norm(matvec(vector) - energy * vector) for energy, vector in zip(e_exc, vectors)])
        converged = eom_convergence(e_exc, vectors, final_residual, r_convergence)
        print(separator, flush = True)
        if np.all(converged):
            print(" CCSD Davidson solver converged in", davidson_i, "iterations!", flush = True)
        else:
            print(" CCSD Davidson solver did not converge after", davidson_i, "iterations!", flush = True)

    else:
        flag_diis = inp.flag_diis
        diis_max_count = inp.diis_max_count
        diis_factor = inp.diis_factor
        diis_device = inp.diis_device

        # ---- fixed-point iterations with DIIS ----
        vectors = guesses
        e_exc = torch.empty(nroot, dtype = dtype2).numpy()
        dr_tot = torch.empty(nroot, dtype = dtype2).numpy()
        residual_tot = torch.empty(nroot, dtype = dtype2).numpy()
        converged = np.zeros(nroot, dtype = bool)
        r_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        e_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        print("\n starting CCSD singlet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        for i in range(1, maxiter + 1):
            max_dE = 0.0
            use_diis = flag_diis and 4 <= i <= maxiter
            if use_diis and i == 4:
                print("  start DIIS", flush = True)
            for root in range(nroot):
                if converged[root]:
                    continue
                vector = vectors[root]
                sigma = matvec(vector)
                energy = np.dot(vector, sigma)
                error = sigma - energy * vector
                residual = np.linalg.norm(error)
                denominator = energy - diagonal
                denominator = np.where(abs(denominator) < 1.0e-8, -1.0e-8, denominator)
                correction = error / denominator
                dr = np.linalg.norm(correction)
                dE = abs(energy - e_exc[root]) if i > 1 else float('inf')
                e_exc[root] = energy
                max_dE = max(max_dE, dE)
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
                    if single_mask is not None:
                        trial[:nov][~ single_mask] = 0.0
                        trial[nov:].reshape(-1, nov * nov)[:, ~ double_mask.reshape(-1)] = 0.0
                    vectors[root] = trial / np.linalg.norm(trial)
                del sigma, error, denominator, correction
            print("%4d" % i, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            if i == 1:
                print("  " + "-".center(11), end = "")
            else:
                print("  %11.4e" % max_dE, end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_tot)), flush = True)
            if np.all(converged):
                break
        print(separator, flush = True)
        for root, vector in enumerate(vectors):
            sigma = matvec(vector)
            e_exc[root] = np.dot(vector, sigma)
            residual_tot[root] = np.linalg.norm(sigma - e_exc[root] * vector)
        final_residual = residual_tot
        converged = eom_convergence(e_exc, vectors, final_residual, r_convergence)
        del r_all, e_all, sigma, dr_tot, residual_tot
        if np.all(converged):
            print(" CCSD right-hand excitation equations converged in", i, "iterations!", flush = True)
        else:
            print(" CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)
    result_r1 = torch.empty((nroot, nvir, nocc), dtype = dtype)
    result_r2 = torch.empty((nroot, nvir, nocc, nvir, nocc), dtype = dtype)
    for root, vector in enumerate(vectors):
        result_r1[root].copy_(torch.from_numpy(vector[:nov].reshape(nvir, nocc)))
        result_r2[root].copy_(torch.from_numpy(vector[nov:].reshape(nvir, nocc, nvir, nocc)))

    print("\n exci_r: ", np.array2string(np.asarray(e_exc), formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(np.asarray(e_exc) * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s  residual = %.4e" % (root + 1, converged[root], final_residual[root]), flush = True)
        print_amplitudes_t1(result_r1[root], name = "R")
    if not np.all(converged):
        warnings.warn("Some EE-EOM-CCSD roots did not converge.", RuntimeWarning)

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_s = torch.as_tensor(np.asarray(e_exc), dtype = inp.dtype2),
        r1_s = result_r1,
        r2_s = result_r2,
        ex_converged_s = torch.as_tensor(converged, dtype = torch.bool),
        ex_residual_s = torch.as_tensor(final_residual, dtype = dtype2),
    )

    return out


# ==============================================================================
# Triplet excited-state solver: CCSDInput->(partial CCSDOutput, internal state).
# ==============================================================================

def solve_triplet_excited_states(inp, out, state):
    dtype = inp.dtype
    dtype2 = torch.float64 if inp.use_eom_davidson else inp.dtype2
    device = inp.device
    m_print = inp.m_print

    # unpack the workspace
    nocc = state['nocc']
    nvir = state['nvir']
    naux = state['naux']
    Dai = state['Dai']
    t1 = state['t1']
    t2 = state['t2']
    Foo_hat = state['Foo_hat']
    Fov_hat = state['Fov_hat']
    Fvv_hat = state['Fvv_hat']
    Foo_hat_add = state['Foo_hat_add']
    Fvv_hat_add = state['Fvv_hat_add']
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    use_cpu_t2 = state['use_cpu_t2']

    nov = nvir * nocc
    nphysical = nov + nvir * (nvir - 1) * nocc * (nocc - 1) // 4 + nov * (nov - 1) // 2
    nroot = min(inp.nroot, nphysical)
    if nroot < 1:
        raise ValueError("No active triplet excitations are available")
    cis_guesses, single_mask, double_mask, search_roots = eom_cis_guesses(inp, state, nroot, singlet = False)

    state.clear()

    aux_block = inp.aux_block
    vir_block = inp.vir_block
    occ_block = inp.occ_block

    if use_cpu_t2:
        def load_t2(key):
            return t2[key].to(device, non_blocking = True)

        def load_r2(r2, key):
            return r2[key].to(device, non_blocking = True)
    else:
        def load_t2(key):
            return t2[key]

        def load_r2(r2, key):
            return r2[key]

    # ---- independent positive and negative channels ----
    ndouble = nov * nov
    n_dim = nov + 2 * ndouble
    doubles_device = torch.device('cpu') if use_cpu_t2 else device

    def project_channels(rp, rm):
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            block = 0.5 * (rp[a0:a1] - rp[a0:a1].permute(0, 3, 2, 1))
            rp[a0:a1].copy_(block)
            del block
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            for b0 in range(a0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                block = 0.5 * (rp[a0:a1, :, b0:b1] + rp[b0:b1, :, a0:a1].permute(2, 3, 0, 1))
                rp[a0:a1, :, b0:b1].copy_(block)
                rp[b0:b1, :, a0:a1].copy_(block.permute(2, 3, 0, 1))
                del block
                block = 0.5 * (rm[a0:a1, :, b0:b1] - rm[b0:b1, :, a0:a1].permute(2, 3, 0, 1))
                rm[a0:a1, :, b0:b1].copy_(block)
                rm[b0:b1, :, a0:a1].copy_(- block.permute(2, 3, 0, 1))
                del block
        return rp, rm

    def vector_to_amplitudes(vector):
        r1 = torch.as_tensor(vector[:nov].copy(), dtype = dtype, device = device).reshape(nvir, nocc)
        rp = torch.as_tensor(vector[nov:nov + ndouble].copy(), dtype = dtype, device = doubles_device).reshape(nvir, nocc, nvir, nocc)
        rm = torch.as_tensor(vector[nov + ndouble:].copy(), dtype = dtype, device = doubles_device).reshape(nvir, nocc, nvir, nocc)
        if use_cpu_t2 and device.type == 'cuda':
            rp, rm = rp.pin_memory(), rm.pin_memory()
        return r1, rp, rm

    def amplitudes_to_vector(r1, rp, rm):
        vector = torch.empty(n_dim, dtype = dtype2).numpy()
        vector[:nov] = r1.detach().cpu().numpy().reshape(-1)
        vector[nov:nov + ndouble] = rp.detach().cpu().numpy().reshape(-1)
        vector[nov + ndouble:] = rm.detach().cpu().numpy().reshape(-1)
        return vector

    Foo = Foo_hat + Foo_hat_add
    Fvv = Fvv_hat + Fvv_hat_add

    def compute_F_bar(r1):
        Foo_bar = Fov_hat @ r1
        Fov_bar = torch.zeros((nocc, nvir), dtype = dtype, device = device)
        Fvo_bar = Fvv_hat @ r1 - r1 @ Foo_hat
        Fvv_bar = - r1 @ Fov_hat
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
            Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar_body(r1, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Boo, Bov, Bvv)
            del Boo, Bov, Bvv
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def update_r1(r1, rp, rm, Fov_bar, Fvo_bar):
        rhs1 = Fvo_bar.clone()
        dFoo = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        dFvv = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
            rhs1, dFoo, dFvv = update_r1_body(r1, rp, rm, rhs1, dFoo, dFvv, Boo, Bov, Bvv)
            del Boo, Bov, Bvv
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            ta = load_t2(slice(a0, a1))
            pa = load_r2(rp, slice(a0, a1))
            ma = load_r2(rm, slice(a0, a1))
            rhs1[a0:a1] -= torch.einsum('akci, kc->ai', ta, Fov_bar)
            rhs1[a0:a1] += 2.0 * torch.einsum('aick, kc->ai', pa + ma, Fov_hat)
            del ta, pa, ma
        return rhs1, dFoo, dFvv

    def update_r2(r1, rp, rm, Foo_bar, Fvv_bar):
        def add_block(target, key, value):
            if use_cpu_t2:
                block = target[key].to(device, non_blocking = True) + value
                target[key].copy_(block)
            else:
                target[key] += value

        hp = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = doubles_device, pin_memory = use_cpu_t2 and device.type == 'cuda')
        hm = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = doubles_device, pin_memory = use_cpu_t2 and device.type == 'cuda')
        cp = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, device = doubles_device, pin_memory = use_cpu_t2 and device.type == 'cuda')
        cm = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, device = doubles_device, pin_memory = use_cpu_t2 and device.type == 'cuda')
        # rho_A: retain each occupied block while summing all auxiliary blocks.
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            w_oooo = torch.zeros((k1 - k0, nocc, nocc, nocc), dtype = dtype, device = device)
            w_oooo_p, w_oooo_m = w_oooo.clone(), w_oooo.clone()
            for _, _, Boo, Bov in Prefetch((B_l_Q_oo, B_l_Q_ov), naux, aux_block, device):
                w_oooo, w_oooo_p, w_oooo_m = update_r2_woooo_body(w_oooo, w_oooo_p, w_oooo_m, r1, rp, rm, Boo, Bov, k0, k1)
                del Boo, Bov
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                key = (slice(a0, a1), slice(k0, k1))
                ta, pa, ma = load_t2(key), load_r2(rp, key), load_r2(rm, key)
                value = torch.einsum('akbl, kilj->aibj', pa, w_oooo) + torch.einsum('akbl, kilj->aibj', ta, w_oooo_p)
                add_block(hp, slice(a0, a1), 0.5 * (value - value.permute(0, 3, 2, 1)))
                value = - torch.einsum('akbl, kilj->aibj', ma, w_oooo) + torch.einsum('akbl, kilj->aibj', ta, w_oooo_m)
                add_block(hm, slice(a0, a1), value)
                del ta, pa, ma, value
            del w_oooo, w_oooo_p, w_oooo_m
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            ta, pa, ma = load_t2(slice(a0, a1)), load_r2(rp, slice(a0, a1)), load_r2(rm, slice(a0, a1))
            # rho_E, including the common response Fock terms.
            common = 0.5 * (torch.einsum('aicj, bc->aibj', ta, Fvv_bar) - torch.einsum('aibk, kj->aibj', ta, Foo_bar))
            vp = 0.5 * (torch.einsum('aicj, bc->aibj', pa, Fvv) - torch.einsum('aibk, kj->aibj', pa, Foo))
            vm = - torch.einsum('aicj, bc->aibj', ma, Fvv) + torch.einsum('aibk, kj->aibj', ma, Foo)
            del pa, ma
            w_ovvo = torch.zeros((nocc, nvir, a1 - a0, nocc), dtype = dtype, device = device)
            for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
                Bh = torch.einsum('Qac, ci->Qai', Bvv, r1)
                Bp = - torch.einsum('ak, Qki->Qai', r1, Boo)
                Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
                # rho_F and the common rho_F.
                rho_f_p, rho_f_m = update_r2_eris_vovo_body(Bvo, Bh, a0, a1)
                add_block(hp, slice(a0, a1), 0.5 * (rho_f_p - rho_f_p.permute(0, 3, 2, 1)))
                add_block(hm, slice(a0, a1), rho_f_m)
                del rho_f_p, rho_f_m
                common += 0.5 * torch.einsum('Qai, Qbj->aibj', Bvo[:, a0:a1], Bp)
                # rho_B: the common part bars only the second particle factor.
                for q in range(Bov.size(0)):
                    rho_b_p, rho_b_m, rho_b_t = update_r2_eris_vvvv_body(rp, rm, Bvv[q], Bvv_bar[q], a0, a1)
                    add_block(hp, slice(a0, a1), 0.5 * (rho_b_p - rho_b_p.permute(0, 3, 2, 1)))
                    add_block(hm, slice(a0, a1), - rho_b_m)
                    common += 0.5 * rho_b_t
                    del rho_b_p, rho_b_m, rho_b_t
                # Common rho_D from singly barred integrals.
                common, w_ovvo = update_r2_eris_ovvo_body(common, w_ovvo, ta, r1, Boo, Bov, Bvo, Bvv, Bh, Bp, Bvv_bar, a0, a1)
                del Boo, Bov, Bvo, Bvv, Bh, Bp, Bvv_bar
            for b0 in range(0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                pb, mb = load_r2(rp, slice(b0, b1)), load_r2(rm, slice(b0, b1))
                common[:, :, b0:b1] += torch.einsum('bjck, kcai->aibj', pb + mb, w_ovvo)
                del pb, mb
            del w_ovvo
            # rho_C: sum all integral blocks before contracting the amplitudes.
            w_oovv = torch.zeros((nocc, nocc, a1 - a0, nvir), dtype = dtype, device = device)
            w_oovv_p, w_oovv_h = w_oovv.clone(), w_oovv.clone()
            for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
                w_oovv, w_oovv_p, w_oovv_h = update_r2_eris_oovv_body(w_oovv, w_oovv_p, w_oovv_h, ta, r1, Boo, Bov, Bvv, a0, a1)
                del Boo, Bov, Bvv
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                pc, mc = load_r2(rp, slice(c0, c1)), load_r2(rm, slice(c0, c1))
                tc = load_t2(slice(c0, c1))
                vp -= torch.einsum('bjck, kiac->aibj', pc.permute(2, 3, 0, 1), w_oovv[:, :, :, c0:c1])
                value = torch.einsum('bjck, kiac->aibj', mc.permute(2, 3, 0, 1), w_oovv[:, :, :, c0:c1])
                vm += torch.einsum('cibk, kjac->aibj', mc, w_oovv[:, :, :, c0:c1]) + value
                del pc, mc, value
                value_p = -0.5 * torch.einsum('cibk, kjac->aibj', tc, w_oovv_p[:, :, :, c0:c1])
                value_h = 0.5 * torch.einsum('cibk, kjac->aibj', tc, w_oovv_h[:, :, :, c0:c1])
                vp += value_p - value_h
                vm -= value_p + value_h
                del tc, value_p, value_h
            del w_oovv, w_oovv_p, w_oovv_h
            cp[a0:a1].copy_(vp + common)
            cm[a0:a1].copy_(vm + common)
            del ta, common, vp, vm
        # Channel antisymmetrizers act after all C, E and common terms.
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            ca = cp[a0:a1].to(device, non_blocking = True)
            cb = cp[:, :, a0:a1].to(device, non_blocking = True).permute(2, 1, 0, 3)
            value = ca - ca.permute(0, 3, 2, 1) - cb + cb.permute(0, 3, 2, 1)
            add_block(hp, slice(a0, a1), value)
            ca = cm[a0:a1].to(device, non_blocking = True)
            cb = cm[:, :, a0:a1].to(device, non_blocking = True).permute(2, 3, 0, 1)
            add_block(hm, slice(a0, a1), ca - cb)
            del ca, cb, value
        del cp, cm
        # Remove roundoff outside the physical triplet channels.
        hp, hm = project_channels(hp, hm)
        # The negative-channel overall sign belongs to the Jacobian action.
        hm.neg_()
        return hp, hm

    def compute_F_bar_body(r1, Foo_bar, Fov_bar, Fvo_bar, Fvv_bar, Boo, Bov, Bvv):
        tmp_oo = torch.einsum('Qic, ck->Qik', Bov, r1)
        tmp_vo = torch.einsum('Qac, ck->Qak', Bvv, r1)
        Foo_bar -= torch.einsum('Qik, Qkj->ij', tmp_oo, Boo)
        Fov_bar -= torch.einsum('Qik, Qka->ia', tmp_oo, Bov)
        Fvo_bar -= torch.einsum('Qak, Qki->ai', tmp_vo, Boo)
        Fvv_bar -= torch.einsum('Qak, Qkb->ab', tmp_vo, Bov)
        del Boo, Bov, Bvv, tmp_oo, tmp_vo
        return Foo_bar, Fov_bar, Fvo_bar, Fvv_bar

    def update_r1_body(r1, rp, rm, rhs1, dFoo, dFvv, Boo, Bov, Bvv):
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
        for c0 in range(0, nvir, vir_block):
            c1 = min(c0 + vir_block, nvir)
            tc = load_t2(slice(c0, c1))
            T_A = 2.0 * torch.einsum('cidk, Qkd->Qci', tc, Bov) - torch.einsum('ckdi, Qkd->Qci', tc, Bov)
            del tc
            pc = load_r2(rp, slice(c0, c1))
            mc = load_r2(rm, slice(c0, c1))
            R_A = 2.0 * torch.einsum('cidk, Qkd->Qci', pc + mc, Bov)
            del pc, mc
            rhs1 += torch.einsum('Qci, Qac->ai', T_A, Bvv_bar[:, :, c0:c1])
            rhs1 += torch.einsum('Qci, Qac->ai', R_A, Bvv[:, :, c0:c1])
            rhs1[c0:c1] -= torch.einsum('Qck, Qki->ci', T_A, Boo_bar)
            rhs1[c0:c1] -= torch.einsum('Qck, Qki->ci', R_A, Boo)
            dFvv[c0:c1] -= torch.einsum('Qcm, Qmb->cb', R_A, Bov)
            dFoo += torch.einsum('Qcj, Qkc->kj', R_A, Bov[:, :, c0:c1])
            del T_A, R_A
        del Boo, Bov, Bvv, Boo_bar, Bvv_bar
        return rhs1, dFoo, dFvv

    def update_r2_woooo_body(w_oooo, w_oooo_p, w_oooo_m, r1, rp, rm, Boo, Bov, k0, k1):
        Bh = torch.einsum('Qic, cj->Qij', Bov, r1)
        w_oooo += torch.einsum('Qki, Qlj->kilj', Boo[:, k0:k1], Boo)
        tmp_oooo = torch.einsum('Qki, Qlj->kilj', Boo[:, k0:k1], Bh)
        w_oooo_p += tmp_oooo
        w_oooo_m += 0.5 * tmp_oooo
        del tmp_oooo
        tmp_oooo = torch.einsum('Qki, Qlj->kilj', Bh[:, k0:k1], Boo)
        w_oooo_p += tmp_oooo
        w_oooo_m -= 0.5 * tmp_oooo
        del tmp_oooo
        for q in range(Bov.size(0)):
            tmp = torch.zeros((k1 - k0, nocc, nvir, nocc), dtype = dtype, device = device)
            tmp_p, tmp_m = tmp.clone(), tmp.clone()
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                tc = load_t2(slice(c0, c1))
                pc = load_r2(rp, slice(c0, c1))
                mc = load_r2(rm, slice(c0, c1))
                tmp += torch.einsum('cidj, kc->kidj', tc, Bov[q, k0:k1, c0:c1])
                tmp_p += torch.einsum('cidj, kc->kidj', pc, Bov[q, k0:k1, c0:c1])
                tmp_m += torch.einsum('cidj, kc->kidj', mc, Bov[q, k0:k1, c0:c1])
                del tc, pc, mc
            w_oooo += torch.einsum('kidj, ld->kilj', tmp, Bov[q])
            w_oooo_p += torch.einsum('kidj, ld->kilj', tmp_p, Bov[q])
            w_oooo_m -= torch.einsum('kidj, ld->kilj', tmp_m, Bov[q])
            del tmp, tmp_p, tmp_m
        del Boo, Bov, Bh
        return w_oooo, w_oooo_p, w_oooo_m

    def update_r2_eris_vovo_body(Bvo, Bh, a0, a1):
        rho_f_1 = torch.einsum('Qai, Qbj->aibj', Bvo[:, a0:a1], Bh)
        rho_f_2 = torch.einsum('Qai, Qbj->aibj', Bh[:, a0:a1], Bvo)
        return rho_f_1 + rho_f_2, 0.5 * (rho_f_1 - rho_f_2)

    def update_r2_eris_vvvv_body(rp, rm, Bvv_q, Bvv_bar_q, a0, a1):
        tmp_p = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
        tmp_m, tmp_t = tmp_p.clone(), tmp_p.clone()
        for c0 in range(0, nvir, vir_block):
            c1 = min(c0 + vir_block, nvir)
            pc, mc = load_r2(rp, slice(c0, c1)), load_r2(rm, slice(c0, c1))
            tc = load_t2(slice(c0, c1))
            tmp_p += torch.einsum('cidj, ac->aidj', pc, Bvv_q[a0:a1, c0:c1])
            tmp_m += torch.einsum('cidj, ac->aidj', mc, Bvv_q[a0:a1, c0:c1])
            tmp_t += torch.einsum('cidj, ac->aidj', tc, Bvv_q[a0:a1, c0:c1])
            del pc, mc, tc
        rho_b_p = torch.einsum('aidj, bd->aibj', tmp_p, Bvv_q)
        rho_b_m = torch.einsum('aidj, bd->aibj', tmp_m, Bvv_q)
        rho_b_t = torch.einsum('aidj, bd->aibj', tmp_t, Bvv_bar_q)
        return rho_b_p, rho_b_m, rho_b_t

    def update_r2_eris_ovvo_body(common, w_ovvo, ta, r1, Boo, Bov, Bvo, Bvv, Bh, Bp, Bvv_bar, a0, a1):
        T_A = 2.0 * torch.einsum('aick, Qkc->Qai', ta, Bov) - torch.einsum('akci, Qkc->Qai', ta, Bov)
        Bvo_bar = Bp + Bh
        common += 0.5 * torch.einsum('Qai, Qbj->aibj', T_A, Bvo_bar)
        w_ovvo += torch.einsum('Qkc, Qai->kcai', Bov, Bvo[:, a0:a1])
        w_ovvo += torch.einsum('Qai, Qkc->kcai', T_A, Bov)
        del T_A, Bvo_bar
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        for q in range(Bov.size(0)):
            tmp = torch.einsum('aick, bc->aibk', ta, Bvv_bar[q])
            common -= 0.5 * torch.einsum('aibk, kj->aibj', tmp, Boo[q])
            del tmp
            tmp = torch.einsum('aick, bc->aibk', ta, Bvv[q])
            common -= 0.5 * torch.einsum('aibk, kj->aibj', tmp, Boo_bar[q])
            del tmp
            tmp = torch.einsum('aidl, kd->aikl', ta, Bov[q])
            w_ovvo -= torch.einsum('aikl, lc->kcai', tmp, Bov[q])
            del tmp
        del Boo, Bov, Bvo, Bvv, Bh, Bp, Bvv_bar, Boo_bar
        return common, w_ovvo

    def update_r2_eris_oovv_body(w_oovv, w_oovv_p, w_oovv_h, ta, r1, Boo, Bov, Bvv, a0, a1):
        Bvv_bar = - torch.einsum('ai, Qib->Qab', r1, Bov)
        Boo_bar = torch.einsum('Qic, cj->Qij', Bov, r1)
        w_oovv += torch.einsum('Qki, Qac->kiac', Boo, Bvv[:, a0:a1])
        w_oovv_p += torch.einsum('Qki, Qac->kiac', Boo, Bvv_bar[:, a0:a1])
        w_oovv_h += torch.einsum('Qki, Qac->kiac', Boo_bar, Bvv[:, a0:a1])
        for q in range(Bov.size(0)):
            tmp = torch.einsum('aldi, kd->akli', ta, Bov[q])
            w_oovv -= torch.einsum('akli, lc->kiac', tmp, Bov[q])
            del tmp
        del Boo, Bov, Bvv, Bvv_bar, Boo_bar
        return w_oovv, w_oovv_p, w_oovv_h

    if inp.use_compile and inp.device.type == "cuda" and hasattr(torch, "compile"):
        try:
            compute_F_bar_body = torch.compile(compute_F_bar_body)
            update_r1_body = torch.compile(update_r1_body)
            update_r2_woooo_body = torch.compile(update_r2_woooo_body)
            update_r2_eris_vvvv_body = torch.compile(update_r2_eris_vvvv_body)
            update_r2_eris_vovo_body = torch.compile(update_r2_eris_vovo_body)
            update_r2_eris_oovv_body = torch.compile(update_r2_eris_oovv_body)
            update_r2_eris_ovvo_body = torch.compile(update_r2_eris_ovvo_body)
        except Exception:
            pass

    def matvec(vector):
        r1, rp, rm = vector_to_amplitudes(vector)
        Foo_bar, Fov_bar, Fvo_bar, Fvv_bar = compute_F_bar(r1)
        rho1, dFoo, dFvv = update_r1(r1, rp, rm, Fov_bar, Fvo_bar)
        rhop, rhom = update_r2(r1, rp, rm, Foo_bar + dFoo, Fvv_bar + dFvv)
        if m_print:
            print("\n rho1:\n", rho1.cpu().numpy(), flush = True)
        return amplitudes_to_vector(rho1, rhop, rhom)

    # ---- triplet excitation guesses and preconditioner ----
    diagonal = torch.empty(n_dim, dtype = dtype2).numpy()
    Dai_cpu = Dai.detach().cpu()
    diagonal[:nov] = - Dai_cpu.numpy().reshape(-1)
    for a0 in range(0, nvir, vir_block):
        a1 = min(a0 + vir_block, nvir)
        denominator = - (Dai_cpu[a0:a1, :, None, None] + Dai_cpu[None, None, :, :])
        for offset in (nov, nov + ndouble):
            diagonal[offset + a0 * nocc * nov:offset + a1 * nocc * nov] = denominator.detach().cpu().numpy().reshape(-1)
        del denominator
    del Dai_cpu
    guesses = []
    for singles in cis_guesses:
        vector = np.zeros(n_dim, dtype = diagonal.dtype)
        vector[:nov] = singles
        guesses.append(vector / np.linalg.norm(vector))
    del cis_guesses
    if len(guesses) < nroot:
        if single_mask is None:
            sorted_indices = np.argsort(diagonal)
        else:
            allowed = np.concatenate((single_mask, double_mask.reshape(-1), double_mask.reshape(-1)))
            sorted_indices = np.flatnonzero(allowed)
            sorted_indices = sorted_indices[np.argsort(diagonal[sorted_indices])]
            del allowed
        for index in sorted_indices:
            if len(guesses) >= nroot:
                break
            vector = np.zeros(n_dim, dtype = diagonal.dtype)
            vector[index] = 1.0
            r1, rp, rm = vector_to_amplitudes(vector)
            rp, rm = project_channels(rp, rm)
            vector = amplitudes_to_vector(r1, rp, rm)
            for guess in guesses:
                vector -= np.dot(vector, guess) * guess
            norm = np.linalg.norm(vector)
            if norm > 1.0e-10:
                guesses.append(vector / norm)

        del sorted_indices
    if len(guesses) < nroot:
        raise ValueError("The selected triplet excitation space has fewer directions than requested roots")

    # ---- excitation-energy iterations ----
    t_ = time.time()

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence

    if inp.use_eom_davidson:
        print("\n starting CCSD triplet Davidson solver", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"  conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "  ave_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        max_space = max(32, 10 * nroot, 3 * search_roots)
        lindep = max(10.0 * torch.finfo(dtype2).eps, 1.0e-12)
        diagonal_t = torch.as_tensor(diagonal, dtype = dtype2)
        basis = []
        sigma_basis = []

        single_excluded = torch.from_numpy(~ single_mask) if single_mask is not None else None
        double_excluded = torch.from_numpy(~ double_mask.reshape(-1)) if double_mask is not None else None

        def orthogonalize(vector, basis_vectors):
            if single_mask is not None:
                vector[:nov].masked_fill_(single_excluded, 0.0)
                vector[nov:].reshape(2, ndouble).masked_fill_(double_excluded, 0.0)
            # The full vector also contains nonphysical zero-eigenvalue directions.
            project_channels(vector[nov:nov + ndouble].reshape(nvir, nocc, nvir, nocc), vector[nov + ndouble:].reshape(nvir, nocc, nvir, nocc))
            norm = torch.linalg.vector_norm(vector)
            if not torch.isfinite(norm) or norm < torch.finfo(dtype2).tiny:
                return None
            vector = vector / norm
            # Two passes keep the trial space orthogonal near convergence.
            for _ in range(2):
                for previous in basis_vectors:
                    vector -= torch.dot(previous, vector) * previous
            project_channels(vector[nov:nov + ndouble].reshape(nvir, nocc, nvir, nocc), vector[nov + ndouble:].reshape(nvir, nocc, nvir, nocc))
            norm = torch.linalg.vector_norm(vector)
            if not torch.isfinite(norm) or norm < lindep:
                return None
            return vector / norm

        for guess in guesses:
            vector = orthogonalize(torch.as_tensor(guess, dtype = dtype2).clone(), basis)
            if vector is not None:
                basis.append(vector)
                sigma_basis.append(torch.as_tensor(matvec(vector.numpy()), dtype = dtype2))
        del guesses, guess
        if len(basis) < nroot:
            raise RuntimeError("Davidson initial vectors are linearly dependent")

        for davidson_i in range(1, maxiter + 1):
            V = torch.stack(basis, dim = 1)
            AV = torch.stack(sigma_basis, dim = 1)
            h_sub = V.T @ AV
            eigenvalues, coefficients = torch.linalg.eig(h_sub)
            real_roots = torch.abs(eigenvalues.imag) < 1.0e-7 + 1.0e-5 * torch.abs(eigenvalues.real)
            indices = torch.where(real_roots)[0]
            indices = indices[torch.argsort(eigenvalues.real[indices])]
            if len(indices) < nroot:
                raise RuntimeError("Davidson subspace has too few real excitation roots")
            # Expand the seeded symmetry sectors before concentrating on the lowest roots.
            active_roots = min(len(indices), max(nroot, search_roots)) if davidson_i <= 6 else nroot
            keep = indices[:min(max(2 * nroot, active_roots), len(indices))]
            ritz_vectors = V @ coefficients[:, keep].real
            norms = torch.linalg.vector_norm(ritz_vectors, dim = 0)
            ritz_vectors /= norms
            ritz_sigma = AV @ coefficients[:, keep].real
            ritz_sigma /= norms
            omega = eigenvalues.real[keep[:active_roots]]
            residual = ritz_sigma[:, :active_roots] - ritz_vectors[:, :active_roots] * omega
            residual_norm = torch.linalg.vector_norm(residual, dim = 0)
            # Validate converged roots against the actual orbital contractions.
            refresh_sigma = False
            verified = torch.all(residual_norm < r_convergence).item() or davidson_i == maxiter
            if verified:
                for root in range(active_roots):
                    sigma = torch.as_tensor(matvec(ritz_vectors[:, root].numpy()), dtype = dtype2)
                    residual[:, root] = sigma - omega[root] * ritz_vectors[:, root]
                    residual_norm[root] = torch.linalg.vector_norm(residual[:, root])
                    del sigma
                refresh_sigma = not torch.all(residual_norm < r_convergence).item()
            e_exc = omega[:nroot].numpy().copy()
            vectors = [ritz_vectors[:, root].numpy().copy() for root in range(nroot)]
            final_residual = residual_norm[:nroot].numpy().copy() if verified else None
            print(f"{davidson_i:4d}", end = "")
            for energy in e_exc:
                print(f"  {energy:11.8f}", end = "")
            print(f"   {residual_norm[:nroot].mean().item():10.4e}", flush = True)
            if torch.all(residual_norm < r_convergence) or davidson_i == maxiter:
                break

            corrections = []
            for root in range(active_roots):
                if residual_norm[root] < r_convergence:
                    continue
                denominator = omega[root] - diagonal_t
                negative = denominator < 0
                denominator = torch.clamp(torch.abs(denominator), min = 1.0e-8)
                denominator[negative] *= -1.0
                correction = residual[:, root] / denominator
                vector = orthogonalize(correction, basis + corrections)
                if vector is not None:
                    corrections.append(vector)
                del denominator, negative, correction
            if not corrections and not refresh_sigma:
                warnings.warn("Davidson subspace cannot be expanded further.", RuntimeWarning)
                break
            if refresh_sigma or len(basis) + len(corrections) > max_space:
                basis, sigma_basis = [], []
                for root in range(len(keep)):
                    vector = ritz_vectors[:, root].clone()
                    sigma = torch.as_tensor(matvec(vector.numpy()), dtype = dtype2) if refresh_sigma else ritz_sigma[:, root].clone()
                    # Apply every basis transformation to its cached sigma partner.
                    for _ in range(2):
                        for previous, previous_sigma in zip(basis, sigma_basis):
                            coefficient = torch.dot(previous, vector)
                            vector -= coefficient * previous
                            sigma -= coefficient * previous_sigma
                    norm = torch.linalg.vector_norm(vector)
                    if torch.isfinite(norm) and norm >= lindep:
                        basis.append(vector / norm)
                        sigma_basis.append(sigma / norm)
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
            del V, AV, h_sub, eigenvalues, coefficients, real_roots, indices, keep, ritz_vectors, norms, ritz_sigma, omega, residual, residual_norm, corrections
        del basis, sigma_basis, diagonal_t, V, AV, h_sub, eigenvalues, coefficients, real_roots, indices, keep, ritz_vectors, norms, ritz_sigma, omega, residual, residual_norm
        if final_residual is None:
            final_residual = np.asarray([np.linalg.norm(matvec(vector) - energy * vector) for energy, vector in zip(e_exc, vectors)])
        converged = eom_convergence(e_exc, vectors, final_residual, r_convergence)
        print(separator, flush = True)
        if np.all(converged):
            print(" CCSD Davidson solver converged in", davidson_i, "iterations!", flush = True)
        else:
            print(" CCSD Davidson solver did not converge after", davidson_i, "iterations!", flush = True)

    else:
        flag_diis = inp.flag_diis
        diis_max_count = inp.diis_max_count
        diis_factor = inp.diis_factor
        diis_device = inp.diis_device

        # ---- fixed-point iterations with DIIS ----
        vectors = guesses
        e_exc = torch.empty(nroot, dtype = dtype2).numpy()
        dr_tot = torch.empty(nroot, dtype = dtype2).numpy()
        residual_tot = torch.empty(nroot, dtype = dtype2).numpy()
        converged = np.zeros(nroot, dtype = bool)
        r_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        e_all = [torch.empty((0, n_dim), dtype = dtype, device = diis_device) for _ in range(nroot)]
        print("\n starting CCSD triplet right-hand excitation iterations", flush = True)
        print(f" maxiter: {maxiter:4d}  ", f"r_conv: {r_convergence:9.2e}", flush = True)
        title = "  iter"
        for root in range(nroot):
            title += "     E%-2d     " % (root + 1)
        title += "   max_dE       max_dr      max_res "
        separator = "-" * (len(title) + 2)
        print(separator, flush = True)
        print(title, flush = True)
        print(separator, flush = True)
        for i in range(1, maxiter + 1):
            max_dE = 0.0
            use_diis = flag_diis and 4 <= i <= maxiter
            if use_diis and i == 4:
                print("  start DIIS", flush = True)
            for root in range(nroot):
                if converged[root]:
                    continue
                vector = vectors[root]
                sigma = matvec(vector)
                energy = np.dot(vector, sigma)
                error = sigma - energy * vector
                residual = np.linalg.norm(error)
                denominator = energy - diagonal
                denominator = np.where(abs(denominator) < 1.0e-8, -1.0e-8, denominator)
                correction = error / denominator
                dr = np.linalg.norm(correction)
                dE = abs(energy - e_exc[root]) if i > 1 else float('inf')
                e_exc[root] = energy
                max_dE = max(max_dE, dE)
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
                    if single_mask is not None:
                        trial[:nov][~ single_mask] = 0.0
                        trial[nov:].reshape(-1, nov * nov)[:, ~ double_mask.reshape(-1)] = 0.0
                    vectors[root] = trial / np.linalg.norm(trial)
                del sigma, error, denominator, correction
            print("%4d" % i, end = "")
            for energy in e_exc:
                print("  %11.8f" % energy, end = "")
            if i == 1:
                print("  " + "-".center(11), end = "")
            else:
                print("  %11.4e" % max_dE, end = "")
            print("  %11.4e  %11.4e" % (np.max(dr_tot), np.max(residual_tot)), flush = True)
            if np.all(converged):
                break
        print(separator, flush = True)
        for root, vector in enumerate(vectors):
            sigma = matvec(vector)
            e_exc[root] = np.dot(vector, sigma)
            residual_tot[root] = np.linalg.norm(sigma - e_exc[root] * vector)
        final_residual = residual_tot
        converged = eom_convergence(e_exc, vectors, final_residual, r_convergence)
        del r_all, e_all, sigma, dr_tot, residual_tot
        if np.all(converged):
            print(" CCSD right-hand excitation equations converged in", i, "iterations!", flush = True)
        else:
            print(" CCSD right-hand excitation equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" CCSD right-hand excitation equation time: ", f"{time.time() - t_:.6f}", "s", flush = True)
    result_r1 = torch.empty((nroot, nvir, nocc), dtype = dtype)
    result_r2 = torch.empty((nroot, 2, nvir, nocc, nvir, nocc), dtype = dtype)
    for root, vector in enumerate(vectors):
        result_r1[root].copy_(torch.from_numpy(vector[:nov].reshape(nvir, nocc)))
        result_r2[root].copy_(torch.from_numpy(vector[nov:].reshape(2, nvir, nocc, nvir, nocc)))

    print("\n exci_r: ", np.array2string(np.asarray(e_exc), formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in hartree", flush = True)
    print("         ", np.array2string(np.asarray(e_exc) * 27.211386245988, formatter = {'float_kind': lambda x: f'{x:.6f}'}), "in eV", flush = True)
    for root in range(nroot):
        print("\n root %d converged = %s  residual = %.4e" % (root + 1, converged[root], final_residual[root]), flush = True)
        print_amplitudes_t1(result_r1[root], name = "R")
    if not np.all(converged):
        warnings.warn("Some EE-EOM-CCSD roots did not converge.", RuntimeWarning)

    # ---- outputs (dataclass) ----
    out = replace(out,
        e_exc_t = torch.as_tensor(np.asarray(e_exc), dtype = inp.dtype2),
        r1_t = result_r1,
        r2_t = result_r2,
        ex_converged_t = torch.as_tensor(converged, dtype = torch.bool),
        ex_residual_t = torch.as_tensor(final_residual, dtype = dtype2),
    )

    return out


# =====================================================================
# Ground-state Lagrangian multiplier: solve the Lambda equations with the
# converged T1-transformed integrals of the ground-state calculation.
# =====================================================================

def solve_ground_state_multiplier(inp, out, state):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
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
    C = state['C']
    Cocc = state['Cocc']
    Cvir = state['Cvir']
    Dai = state['Dai']
    eo = state['eo']
    ev = state['ev']
    epsilon = state['epsilon']
    t1 = state['t1']
    t2 = state['t2']
    Foo_hat = state['Foo_hat']
    Fov_hat = state['Fov_hat']
    Fvv_hat = state['Fvv_hat']
    Foo_hat_add = state['Foo_hat_add']
    Fvv_hat_add = state['Fvv_hat_add']
    B_l_Q_oo = state['B_l_Q_oo']
    B_l_Q_ov = state['B_l_Q_ov']
    B_l_Q_vo = state['B_l_Q_vo']
    B_l_Q_vv = state['B_l_Q_vv']
    B_Q_ab = state['B_Q_ab']
    use_cpu_t2 = state['use_cpu_t2']

    state.clear()

    aux_block = inp.aux_block
    vir_block = inp.vir_block
    occ_block = inp.occ_block

    if use_cpu_t2:
        def load_t2(key):
            return t2[key].to(device, non_blocking = True)

        def load_l2(key):
            return l2[key].to(device, non_blocking = True)
    else:
        def load_t2(key):
            return t2[key]

        def load_l2(key):
            return l2[key]

    def compute_F_bar(l1):
        Fvo_bar = Fvv_hat.T @ l1 - l1 @ Foo_hat.T
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
            tmp_q = torch.einsum('bj, Qbj->Q', l1, Bvo)
            Fvo_bar += 2.0 * torch.einsum('Q, Qia->ai', tmp_q, Bov)
            tmp_qbi = torch.einsum('bj, Qij->Qbi', l1, Boo)
            Fvo_bar -= torch.einsum('Qbi, Qba->ai', tmp_qbi, Bvv)
            del tmp_q, tmp_qbi
        return Fvo_bar

    def update_l1(l1, l2, Fvo_bar):
        l2t2_vv = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        l2t2_oo = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        for j0 in range(0, nocc, occ_block):
            j1 = min(j0 + occ_block, nocc)
            l2j = load_l2((slice(None), slice(j0, j1)))
            t2j = load_t2((slice(None), slice(j0, j1)))
            l2l_j = 2.0 * l2j - l2j.permute(2, 1, 0, 3)
            del l2j
            l2t2_vv += torch.einsum('bjck, ejck->be', l2l_j, t2j)
            del t2j
            for b0 in range(0, nvir, vir_block):
                b1 = min(b0 + vir_block, nvir)
                t2b = load_t2(slice(b0, b1))
                l2jb = l2l_j[slice(b0, b1)]
                l2t2_oo[:, j0:j1] += torch.einsum('bjck, bmck->mj', l2jb, t2b)
                del t2b, l2jb
            del l2l_j
        l1t2_vo = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        for b0 in range(0, nvir, vir_block):
            b1 = min(b0 + vir_block, nvir)
            l1b = l1[slice(b0, b1)]
            t2b = load_t2(slice(b0, b1))
            t2l_b = 2.0 * t2b - t2b.permute(0, 3, 2, 1)
            del t2b
            l1t2_vo += torch.einsum('bj, bjem->em', l1b, t2l_b)
            del t2l_b, l1b

        rhs1 = Fov_hat.T.clone() + Fvo_bar
        rhs1 += Fvv_hat_add.T @ l1
        rhs1 -= l1 @ Foo_hat_add.T
        # The transposed partners differ only by the antisymmetric part of l2t2_*
        rhs1 -= l2t2_vv @ Fov_hat.T
        rhs1 -= Fov_hat.T @ l2t2_oo

        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
            rhs1 += update_l1_body(l1, l2, l2t2_vv, l2t2_oo, l1t2_vo, Boo, Bov, Bvo, Bvv)

        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            l2a = load_l2(slice(a0, a1))
            l2a2 = load_l2((slice(None), slice(None), slice(a0, a1), slice(None)))
            l2l_a = 2.0 * l2a - l2a2.permute(2, 1, 0, 3)
            l2m_a = 2.0 * l2a2 - l2a.permute(2, 1, 0, 3)
            del l2a, l2a2
            tmp_aecf = torch.zeros((a1 - a0, nvir, nvir, nvir), dtype = dtype, device = device)
            tmp_akem_1 = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            tmp_akem_2 = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            tmp_akem_3 = torch.zeros((a1 - a0, nocc, nvir, nocc), dtype = dtype, device = device)
            for k0 in range(0, nocc, occ_block):
                k1 = min(k0 + occ_block, nocc)
                t2k = load_t2((slice(None), slice(None), slice(None), slice(k0, k1)))
                tmp_aecf += torch.einsum('ajck, ejfk->aecf', l2l_a[:, :, :, k0:k1], t2k)
                del t2k
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                t2j = load_t2((slice(None), slice(j0, j1)))
                tmp_akem_1 -= torch.einsum('bjak, bjem->akem', l2m_a[:, j0:j1], t2j)
                tmp_akem_2 -= torch.einsum('bjak, ejbm->akem', l2m_a[:, j0:j1], t2j)
                tmp_akem_3 += torch.einsum('ajbk, ejbm->akem', l2l_a[:, j0:j1], t2j)
                del t2j
            del l2l_a, l2m_a
            for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
                for q in range(Boo.size(0)):
                    # sum_mnak G^{mn}_{ak} (2 l2 - l2^T)[b,i,c,k] t2[(b, m, c, n)]
                    tmp_abcn = torch.zeros((a1 - a0, nvir, nvir, nocc), dtype = dtype, device = device)
                    for m0 in range(0, nocc, occ_block):
                        m1 = min(m0 + occ_block, nocc)
                        t2m = load_t2((slice(None), slice(m0, m1)))
                        tmp_abcn += torch.einsum('bmcn, ma->abcn', t2m, Bov[q, m0:m1, a0:a1])
                        del t2m
                    tmp_aikn = torch.zeros((a1 - a0, nocc, nocc, nocc), dtype = dtype, device = device)
                    for i0 in range(0, nocc, occ_block):
                        i1 = min(i0 + occ_block, nocc)
                        l2i = load_l2((slice(None), slice(i0, i1)))
                        l2l_i = 2.0 * l2i - l2i.permute(2, 1, 0, 3)
                        del l2i
                        tmp_aikn[:, i0:i1] = torch.einsum('bick, abcn->aikn', l2l_i, tmp_abcn)
                        del l2l_i
                    del tmp_abcn
                    rhs1[a0:a1] += torch.einsum('aikn, nk->ai', tmp_aikn, Boo[q])
                    del tmp_aikn
                    # -sum_icef G^{ic}_{ef} (2 l2 - l2^T)[a,j,c,k] t2[(e, j, f, k)]
                    tmp_ae = torch.einsum('cf, aecf->ae', Bvv[q], tmp_aecf)
                    rhs1[a0:a1] -= tmp_ae @ Bov[q].T
                    del tmp_ae
                    # 2 sum G^{mc}_{ea} (-l2 + 2 l2^T)[b,i,c,j] t2[(b, j, e, m)] + sum G^{mc}_{ea} (l2 - 2 l2^T)[b,i,c,j] t2[(e, j, b, m)]
                    tmp_bj_c = torch.zeros((nvir, nocc), dtype = dtype, device = device)
                    for m0 in range(0, nocc, occ_block):
                        m1 = min(m0 + occ_block, nocc)
                        t2m = load_t2((slice(None), slice(None), slice(None), slice(m0, m1)))
                        tmp_bj_c += torch.einsum('bjem, me->bj', t2m, Bov[q, m0:m1, :])
                        del t2m
                    tmp_ic_c = torch.zeros((nocc, nvir), dtype = dtype, device = device)
                    for j0 in range(0, nocc, occ_block):
                        j1 = min(j0 + occ_block, nocc)
                        l2j = load_l2((slice(None), slice(None), slice(None), slice(j0, j1)))
                        l2l_j = 2.0 * l2j - l2j.permute(2, 1, 0, 3)
                        del l2j
                        tmp_ic_c += torch.einsum('bicj, bj->ic', l2l_j.permute(2, 1, 0, 3), tmp_bj_c[:, j0:j1])
                        del l2l_j
                    rhs1[a0:a1] += 2.0 * (Bvv[q, :, a0:a1].T @ tmp_ic_c.T)
                    del tmp_ic_c, tmp_bj_c
                    tmp_bj_m = torch.zeros((nvir, nocc), dtype = dtype, device = device)
                    for m0 in range(0, nocc, occ_block):
                        m1 = min(m0 + occ_block, nocc)
                        t2m = load_t2((slice(None), slice(None), slice(None), slice(m0, m1)))
                        tmp_bj_m += torch.einsum('ejbm, me->bj', t2m, Bov[q, m0:m1, :])
                        del t2m
                    tmp_ic_m = torch.zeros((nocc, nvir), dtype = dtype, device = device)
                    for j0 in range(0, nocc, occ_block):
                        j1 = min(j0 + occ_block, nocc)
                        l2j = load_l2((slice(None), slice(None), slice(None), slice(j0, j1)))
                        l2l_j = 2.0 * l2j - l2j.permute(2, 1, 0, 3)
                        del l2j
                        tmp_ic_m -= torch.einsum('bicj, bj->ic', l2l_j.permute(2, 1, 0, 3), tmp_bj_m[:, j0:j1])
                        del l2l_j
                    rhs1[a0:a1] += Bvv[q, :, a0:a1].T @ tmp_ic_m.T
                    del tmp_ic_m, tmp_bj_m
                    # 2 sum G^{mi}_{ek} (l2 - 2 l2^T)[b,j,a,k] t2[(b, j, e, m)] - sum same t2[(e, j, b, m)]
                    tmp_ak = torch.einsum('me, akem->ak', Bov[q], tmp_akem_1)
                    rhs1[a0:a1] += 2.0 * (tmp_ak @ Boo[q].T)
                    del tmp_ak
                    tmp_ak = torch.einsum('me, akem->ak', Bov[q], tmp_akem_2)
                    rhs1[a0:a1] -= tmp_ak @ Boo[q].T
                    del tmp_ak
                    # -sum G^{mi}_{ke} (l2 - 2 l2^T)[b,j,a,k] t2[(b, j, e, m)] + sum same (2 l2 - l2^T) t2[(e, j, b, m)]
                    tmp_ae = torch.einsum('mk, akem->ae', Boo[q], tmp_akem_1)
                    rhs1[a0:a1] -= tmp_ae @ Bov[q].T
                    del tmp_ae
                    tmp_ae = torch.einsum('mk, akem->ae', Boo[q], tmp_akem_3)
                    rhs1[a0:a1] += tmp_ae @ Bov[q].T
                    del tmp_ae
            del tmp_aecf, tmp_akem_1, tmp_akem_2, tmp_akem_3

        # ---- pass 2b: sum G^{mc}_{ae} with a blocked output-occupied index ----
        for i0 in range(0, nocc, occ_block):
            i1 = min(i0 + occ_block, nocc)
            l2i = load_l2((slice(None), slice(i0, i1)))
            l2l_i = 2.0 * l2i - l2i.permute(2, 1, 0, 3)
            del l2i
            tmp_icem_1 = torch.zeros((i1 - i0, nvir, nvir, nocc), dtype = dtype, device = device)
            tmp_icem_2 = torch.zeros((i1 - i0, nvir, nvir, nocc), dtype = dtype, device = device)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                t2j = load_t2((slice(None), slice(j0, j1)))
                tmp_icem_1 -= torch.einsum('cibj, bjem->icem', l2l_i[:, :, :, j0:j1], t2j)
                tmp_icem_2 += torch.einsum('bicj, ejbm->icem', l2l_i[:, :, :, j0:j1], t2j)
                del t2j
            del l2l_i
            tmp_icem = tmp_icem_1 - tmp_icem_2
            del tmp_icem_1, tmp_icem_2
            for _, _, Boo, Bov, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vv), naux, aux_block, device):
                for q in range(Boo.size(0)):
                    # sum G^{mc}_{ae} (l2 - 2 l2^T)[b,i,c,j] t2[(b, j, e, m)] - sum same (2 l2 - l2^T) t2[(e, j, b, m)]
                    tmp_im = torch.einsum('icem, ce->im', tmp_icem, Bvv[q])
                    rhs1[:, i0:i1] += Bov[q].T @ tmp_im.T
                    del tmp_im
            del tmp_icem

        dl1 = rhs1 / Dai
        return l1 + dl1, torch.sum(dl1 * dl1), torch.sum(rhs1 * rhs1), l2t2_vv, l2t2_oo

    def update_l1_body(l1, l2, l2t2_vv, l2t2_oo, l1t2_vo, Boo, Bov, Bvo, Bvv):
        # Contribution of one auxiliary vir_block to the singles-multiplier residual
        dr1 = torch.zeros((nvir, nocc), dtype = dtype, device = device)
        # sum_jbme l1[b,j] (2 G^{mi}_{ea} - G^{mi}_{ae}) (2 t2 - t2^T)[b,j,e,m]
        tmp_q = torch.einsum('em, Qme->Q', l1t2_vo, Bov)
        dr1 += 2.0 * torch.einsum('Q, Qia->ai', tmp_q, Bov)
        tmp_qea = torch.einsum('em, Qma->Qea', l1t2_vo, Bov)
        dr1 -= torch.einsum('Qea, Qie->ai', tmp_qea, Bov)
        qblock = Bov.size(0)
        # 0.5 sum (2 l2 - l2^T)[b,i,c,k] G^{bc}_{ak} - 0.5 sum (l2 - 2 l2^T)[b,i,c,k] G^{bc}_{ka}
        tmp_qbi = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
        tmp_qci = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            l2k = load_l2((slice(None), slice(None), slice(None), slice(k0, k1)))
            l2l_k = 2.0 * l2k - l2k.permute(2, 1, 0, 3)
            del l2k
            tmp_qbi += torch.einsum('bick, Qck->Qbi', l2l_k, Bvo[:, :, k0:k1])
            tmp_qci -= torch.einsum('cibk, Qbk->Qci', l2l_k, Bvo[:, :, k0:k1])
            del l2l_k
        dr1 += 0.5 * torch.einsum('Qbi, Qba->ai', tmp_qbi, Bvv)
        dr1 -= 0.5 * torch.einsum('Qci, Qca->ai', tmp_qci, Bvv)
        # 0.5 sum (2 G^{bi}_{ea} - G^{bi}_{ae}) (2 l2 - l2^T)[b,j,c,k] t2[(e, j, c, k)] and the partner
        tmp_q = torch.einsum('be, Qbe->Q', l2t2_vv, Bvv)
        dr1 += torch.einsum('Q, Qia->ai', tmp_q, Bov)
        tmp_qea = torch.einsum('be, Qba->Qea', l2t2_vv, Bvv)
        dr1 -= 0.5 * torch.einsum('Qea, Qie->ai', tmp_qea, Bov)
        tmp_q = torch.einsum('eb, Qbe->Q', l2t2_vv, Bvv)
        dr1 += torch.einsum('Q, Qia->ai', tmp_q, Bov)
        tmp_qea = torch.einsum('eb, Qba->Qea', l2t2_vv, Bvv)
        dr1 -= 0.5 * torch.einsum('Qea, Qie->ai', tmp_qea, Bov)
        # -0.5 sum (2 G^{mi}_{ja} - G^{mi}_{aj}) (2 l2 - l2^T)[b,j,c,k] t2[(b, m, c, k)] and the partner
        tmp_q = torch.einsum('mj, Qmj->Q', l2t2_oo, Boo)
        dr1 -= torch.einsum('Q, Qia->ai', tmp_q, Bov)
        tmp_qim = torch.einsum('mj, Qij->Qim', l2t2_oo, Boo)
        dr1 += 0.5 * torch.einsum('Qim, Qma->ai', tmp_qim, Bov)
        tmp_q = torch.einsum('jm, Qmj->Q', l2t2_oo, Boo)
        dr1 -= torch.einsum('Q, Qia->ai', tmp_q, Bov)
        tmp_qim = torch.einsum('jm, Qij->Qim', l2t2_oo, Boo)
        dr1 += 0.5 * torch.einsum('Qim, Qma->ai', tmp_qim, Bov)
        # -0.5 sum (2 l2 - l2^T)[a,j,c,k] G^{ic}_{jk} + 0.5 sum (l2 - 2 l2^T)[a,j,c,k] G^{ic}_{kj}
        tmp_qaj = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
        tmp_qak = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            l2k = load_l2((slice(None), slice(None), slice(None), slice(k0, k1)))
            l2l_k = 2.0 * l2k - l2k.permute(2, 1, 0, 3)
            del l2k
            tmp_qaj += torch.einsum('ajck, Qck->Qaj', l2l_k, Bvo[:, :, k0:k1])
            del l2l_k
        for j0 in range(0, nocc, occ_block):
            j1 = min(j0 + occ_block, nocc)
            l2j = load_l2((slice(None), slice(j0, j1)))
            l2l_j = 2.0 * l2j - l2j.permute(2, 1, 0, 3)
            del l2j
            tmp_qak -= torch.einsum('cjak, Qcj->Qak', l2l_j, Bvo[:, :, j0:j1])
            del l2l_j
        dr1 -= 0.5 * torch.einsum('Qaj, Qij->ai', tmp_qaj, Boo)
        dr1 += 0.5 * torch.einsum('Qak, Qik->ai', tmp_qak, Boo)
        del tmp_q, tmp_qbi, tmp_qea, tmp_qci, tmp_qim, tmp_qaj, tmp_qak
        return dr1

    def update_l2_eris_oovv_body(eris, Boo, Bvv, a0, a1):
        # eris[l, j, x, c] = sum_Q B_l_Q_oo[Q, j, l] B_l_Q_vv[Q, x, c] with c in the vir_block
        eris += torch.einsum('Qjl, Qxc->ljxc', Boo, Bvv[:, :, a0:a1])
        return eris

    def update_l2_eris_vvvv_body(eris, Bvv, a0, a1):
        # eris[a, c, d, b] = sum_Q B_l_Q_vv[Q, c, a] B_l_Q_vv[Q, d, b] with a in the vir_block
        eris += torch.einsum('Qca, Qdb->acdb', Bvv[:, :, a0:a1], Bvv)
        return eris

    def update_l2_eris_ovov_body(eris, Bov, a0, a1):
        # eris[f, n, j, a] = sum_Q B_l_Q_ov[Q, j, f] B_l_Q_ov[Q, n, a] with a in the vir_block
        eris += torch.einsum('Qjf, Qna->fnja', Bov, Bov[:, :, a0:a1])
        return eris

    def update_l2_eris_ovov_pair_body(eris_mn, eris_nm, Bov, m0, m1, n0, n1):
        # eris_mn[m, n, a, b] = sum_Q B_l_Q_ov[Q, m, a] B_l_Q_ov[Q, n, b], and the same
        # vir_block with the two occupied indices exchanged for the G2 term
        eris_mn += torch.einsum('Qma, Qnb->mnab', Bov[:, m0:m1], Bov[:, n0:n1])
        eris_nm += torch.einsum('Qna, Qmb->nmab', Bov[:, n0:n1], Bov[:, m0:m1])
        return eris_mn, eris_nm

    def update_l2_eris_ovov_ij_body(eris, Bov, i0, i1, j0, j1):
        # eris[x, y, i, j] = sum_Q B_l_Q_ov[Q, i, x] B_l_Q_ov[Q, j, y] with i, j in the vir_block
        eris += torch.einsum('Qix, Qjy->xyij', Bov[:, i0:i1], Bov[:, j0:j1])
        return eris

    def update_l2_eris_oooo_body(eris, Boo, i0, i1, j0, j1):
        # eris[m, n, i, j] = sum_Q B_l_Q_oo[Q, i, m] B_l_Q_oo[Q, j, n] with i, j in the vir_block
        eris += torch.einsum('Qim, Qjn->mnij', Boo[:, i0:i1], Boo[:, j0:j1])
        return eris

    def update_l2(l1, l2, l2t2_vv, l2t2_oo, e_add):
        def ring_vector(Boo, Bov, Bvo, Bvv, T_A, T_A2):
            # Terms whose auxiliary factor carries one virtual index
            tmp_U = torch.einsum('ci, Qca->Qai', l1, Bvv)
            tmp_U -= torch.einsum('ak, Qik->Qai', l1, Boo)
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                l2i = load_l2((slice(None), slice(i0, i1)))
                l2l_i = 2.0 * l2i - l2i.permute(2, 1, 0, 3)
                del l2i
                tmp_U[:, :, i0:i1] += torch.einsum('aidl, Qdl->Qai', l2l_i, Bvo)
                del l2l_i
            tmp_U -= torch.einsum('ae, Qie->Qai', l2t2_vv, Bov)
            tmp_U -= torch.einsum('mi, Qma->Qai', l2t2_oo, Bov)
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                l2i = load_l2((slice(None), slice(i0, i1)))
                l2l_i = 2.0 * l2i - l2i.permute(2, 1, 0, 3)
                del l2i
                tmp_U[:, :, i0:i1] += 2.0 * torch.einsum('aidl, Qdl->Qai', l2l_i, T_A)
                tmp_U[:, :, i0:i1] -= torch.einsum('aidl, Qdl->Qai', l2l_i, T_A2)
                del l2l_i
            return tmp_U

        if use_cpu_t2:
            drhs2 = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
            rhs2 = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        else:
            drhs2 = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
            rhs2 = torch.zeros((nvir, nocc, nvir, nocc), dtype = dtype, device = device)

        def add_block(key, value):
            if use_cpu_t2:
                tmp_block = drhs2[key].to(device, non_blocking = True)
                tmp_block += value
                drhs2[key].copy_(tmp_block)
                del tmp_block
            else:
                drhs2[key] += value

        # ---- Fock-like terms ----
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            add_block((slice(a0, a1), slice(None), slice(None), slice(None)), torch.einsum('ai, jb->aibj', l1[a0:a1], Fov_hat))
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                l2j = load_l2((slice(None), slice(None), slice(None), slice(j0, j1)))
                add_block((slice(a0, a1), slice(None), slice(None), slice(j0, j1)), torch.einsum('cibj, ca->aibj', l2j, (Fvv_hat[:, a0:a1] + Fvv_hat_add[:, a0:a1])))
                l2a = load_l2((slice(a0, a1), slice(None), slice(None), slice(j0, j1)))
                add_block((slice(a0, a1), slice(None), slice(None), slice(j0, j1)), - torch.einsum('ambj, im->aibj', l2a, (Foo_hat + Foo_hat_add)))
                del l2j, l2a

        # ---- pass 1: integral source and ring terms ----
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_ov, B_l_Q_vo, B_l_Q_vv), naux, aux_block, device):
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                source_block = torch.einsum('Qia, Qjb->aibj', Bov[:, :, a0:a1], Bov)
                rhs2[a0:a1] += source_block.to(rhs2.device)
                del source_block
            # t2 contracted once with one auxiliary factor
            qblock = Bov.size(0)
            T_A = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
            T_A2 = torch.zeros((qblock, nvir, nocc), dtype = dtype, device = device)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                t2n = load_t2((slice(None), slice(None), slice(None), slice(j0, j1)))
                T_A += torch.einsum('dlfn, Qnf->Qdl', t2n, Bov[:, j0:j1, :])
                T_A2 += torch.einsum('fldn, Qnf->Qdl', t2n, Bov[:, j0:j1, :])
                del t2n
            tmp_U = ring_vector(Boo, Bov, Bvo, Bvv, T_A, T_A2)
            for a0 in range(0, nvir, vir_block):
                a1 = min(a0 + vir_block, nvir)
                add_block((slice(a0, a1), slice(None), slice(None), slice(None)), torch.einsum('Qai, Qjb->aibj', tmp_U[:, a0:a1], Bov))
            del tmp_U, T_A, T_A2, Boo, Bov, Bvo, Bvv

        # ---- pass 2: vvvv, oovv and ovov ladders, one four-index block at a time ----
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            eris_vvvv = torch.zeros((a1 - a0, nvir, nvir, nvir), dtype = dtype, device = device)
            for _, _, Bvv in Prefetch((B_l_Q_vv,), naux, aux_block, device):
                eris_vvvv = update_l2_eris_vvvv_body(eris_vvvv, Bvv, a0, a1)
                del Bvv
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                l2i = load_l2((slice(None), slice(i0, i1)))
                add_block((slice(a0, a1), slice(i0, i1), slice(None), slice(None)), 0.5 * torch.einsum('cidj, acdb->aibj', l2i, eris_vvvv))
                del l2i
            del eris_vvvv
            eris_oovv = torch.zeros((nocc, nocc, nvir, a1 - a0), dtype = dtype, device = device)
            for _, _, Boo, Bvv in Prefetch((B_l_Q_oo, B_l_Q_vv), naux, aux_block, device):
                eris_oovv = update_l2_eris_oovv_body(eris_oovv, Boo, Bvv, a0, a1)
                del Boo, Bvv
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                l2i = load_l2((slice(None), slice(i0, i1)))
                add_block((slice(a0, a1), slice(i0, i1), slice(None), slice(None)), - torch.einsum('dibl, ljda->aibj', l2i, eris_oovv))
                add_block((slice(None), slice(i0, i1), slice(a0, a1), slice(None)), - torch.einsum('aidl, ljdb->aibj', l2i, eris_oovv))
                del l2i
            del eris_oovv
            eris_ovov = torch.zeros((nvir, nocc, nocc, a1 - a0), dtype = dtype, device = device)
            for _, _, Bov in Prefetch((B_l_Q_ov,), naux, aux_block, device):
                eris_ovov = update_l2_eris_ovov_body(eris_ovov, Bov, a0, a1)
                del Bov
            tmp_W = torch.zeros((nvir, nocc, nocc, a1 - a0), dtype = dtype, device = device)
            tmp_V = torch.zeros((nvir, nocc, nocc, a1 - a0), dtype = dtype, device = device)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                t2n = load_t2((slice(None), slice(None), slice(None), slice(j0, j1)))
                tmp_W += torch.einsum('fldn, fnja->dlja', t2n, eris_ovov[:, j0:j1])
                tmp_V += torch.einsum('dlfn, fnja->dlja', t2n, eris_ovov[:, j0:j1])
                del t2n
            del eris_ovov
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                l2i = load_l2((slice(None), slice(i0, i1)))
                add_block((slice(a0, a1), slice(i0, i1), slice(None), slice(None)), torch.einsum('dibl, dlja->aibj', l2i, tmp_W))
                add_block((slice(None), slice(i0, i1), slice(a0, a1), slice(None)), torch.einsum('aidl, dljb->aibj', l2i, tmp_W))
                add_block((slice(None), slice(i0, i1), slice(a0, a1), slice(None)), -2.0 * torch.einsum('aidl, dljb->aibj', l2i, tmp_V))
                add_block((slice(None), slice(i0, i1), slice(a0, a1), slice(None)), torch.einsum('dial, dljb->aibj', l2i, tmp_V))
                del l2i
            del tmp_W, tmp_V

        # ---- pass 3: two-amplitude terms with both auxiliary vir indices free ----
        for m0 in range(0, nocc, occ_block):
            m1 = min(m0 + occ_block, nocc)
            for n0 in range(0, nocc, occ_block):
                n1 = min(n0 + occ_block, nocc)
                eris_ovov_mn = torch.zeros((m1 - m0, n1 - n0, nvir, nvir), dtype = dtype, device = device)
                eris_ovov_nm = torch.zeros((n1 - n0, m1 - m0, nvir, nvir), dtype = dtype, device = device)
                for _, _, Bov in Prefetch((B_l_Q_ov,), naux, aux_block, device):
                    eris_ovov_mn, eris_ovov_nm = update_l2_eris_ovov_pair_body(eris_ovov_mn, eris_ovov_nm, Bov, m0, m1, n0, n1)
                    del Bov
                t2mn = load_t2((slice(None), slice(m0, m1), slice(None), slice(n0, n1)))
                G1 = torch.zeros((nocc, nocc, m1 - m0, n1 - n0), dtype = dtype, device = device)
                G2 = torch.zeros((nocc, nocc, m1 - m0, n1 - n0), dtype = dtype, device = device)
                for i0 in range(0, nocc, occ_block):
                    i1 = min(i0 + occ_block, nocc)
                    l2i = load_l2((slice(None), slice(i0, i1)))
                    G1[i0:i1] = torch.einsum('cidj, cmdn->ijmn', l2i, t2mn)
                    G2[i0:i1] = torch.einsum('cidj, dmcn->ijmn', l2i, t2mn)
                    del l2i
                for a0 in range(0, nvir, vir_block):
                    a1 = min(a0 + vir_block, nvir)
                    add_block((slice(a0, a1), slice(None), slice(None), slice(None)), 0.25 * torch.einsum('ijmn, mnab->aibj', G1, eris_ovov_mn[:, :, a0:a1, :]))
                    add_block((slice(a0, a1), slice(None), slice(None), slice(None)), 0.25 * torch.einsum('ijmn, nmab->aibj', G2, eris_ovov_nm[:, :, a0:a1, :]))
                del eris_ovov_mn, eris_ovov_nm, t2mn, G1, G2

        # ---- pass 4: two-amplitude terms with the two output occ indices blocked ----
        for i0 in range(0, nocc, occ_block):
            i1 = min(i0 + occ_block, nocc)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                eris_ovov_ij = torch.zeros((nvir, nvir, i1 - i0, j1 - j0), dtype = dtype, device = device)
                for _, _, Bov in Prefetch((B_l_Q_ov,), naux, aux_block, device):
                    eris_ovov_ij = update_l2_eris_ovov_ij_body(eris_ovov_ij, Bov, i0, i1, j0, j1)
                    del Bov
                for k0 in range(0, nocc, occ_block):
                    k1 = min(k0 + occ_block, nocc)
                    for l0 in range(0, nocc, occ_block):
                        l1 = min(l0 + occ_block, nocc)
                        t2kl = load_t2((slice(None), slice(k0, k1), slice(None), slice(l0, l1)))
                        l2kl = load_l2((slice(None), slice(k0, k1), slice(None), slice(l0, l1)))
                        tmp_klij = torch.einsum('ekfl, efij->klij', t2kl, eris_ovov_ij)
                        add_block((slice(None), slice(i0, i1), slice(None), slice(j0, j1)), 0.5 * torch.einsum('akbl, klij->aibj', l2kl, tmp_klij))
                        del tmp_klij, t2kl, l2kl
                del eris_ovov_ij

        # ---- pass 5: the oooo ladder, blocked over both output occupied indices ----
        for i0 in range(0, nocc, occ_block):
            i1 = min(i0 + occ_block, nocc)
            for j0 in range(0, nocc, occ_block):
                j1 = min(j0 + occ_block, nocc)
                eris_oooo = torch.zeros((nocc, nocc, i1 - i0, j1 - j0), dtype = dtype, device = device)
                for _, _, Boo in Prefetch((B_l_Q_oo,), naux, aux_block, device):
                    eris_oooo = update_l2_eris_oooo_body(eris_oooo, Boo, i0, i1, j0, j1)
                    del Boo
                for a0 in range(0, nvir, vir_block):
                    a1 = min(a0 + vir_block, nvir)
                    l2a = load_l2(slice(a0, a1))
                    add_block((slice(a0, a1), slice(i0, i1), slice(None), slice(j0, j1)), 0.5 * torch.einsum('ambn, mnij->aibj', l2a, eris_oooo))
                    del l2a
                del eris_oooo

        # Integral source plus the pair permutation of the whole drhs2
        rhs2 += drhs2
        rhs2 += drhs2.permute(2, 3, 0, 1)
        del drhs2
        rhs2_norm_sq = torch.sum(rhs2 * rhs2)

        # preconditioned update, one a block at a time
        if use_cpu_t2:
            l2_new = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
        else:
            l2_new = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, device = device)
        dl2_norm_sq = torch.zeros((), dtype = dtype, device = device)
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            denominator = (eo[None, :, None, None] + eo[None, None, None, :]
                           - ev[a0:a1, None, None, None] - ev[None, None, :, None])
            dl2_a = rhs2[a0:a1].to(device, non_blocking = True) / denominator
            if use_cpu_t2:
                l2_new[a0:a1].copy_(l2[a0:a1].to(device, non_blocking = True) + dl2_a)
            else:
                l2_new[a0:a1] = l2[a0:a1] + dl2_a
            dl2_norm_sq += torch.sum(dl2_a.pow(2))
            if e_add is not None:
                start = nvir * nocc + a0 * nocc * nvir * nocc
                end = nvir * nocc + a1 * nocc * nvir * nocc
                e_add[start:end].copy_(dl2_a.reshape(-1))
            del denominator, dl2_a
        return l2_new, dl2_norm_sq, rhs2_norm_sq

    if inp.use_compile and inp.device.type == "cuda" and hasattr(torch, "compile"):
        try:
            update_l1_body = torch.compile(update_l1_body)
            update_l2_eris_oovv_body = torch.compile(update_l2_eris_oovv_body)
            update_l2_eris_vvvv_body = torch.compile(update_l2_eris_vvvv_body)
            update_l2_eris_ovov_body = torch.compile(update_l2_eris_ovov_body)
            update_l2_eris_ovov_pair_body = torch.compile(update_l2_eris_ovov_pair_body)
            update_l2_eris_ovov_ij_body = torch.compile(update_l2_eris_ovov_ij_body)
            update_l2_eris_oooo_body = torch.compile(update_l2_eris_oooo_body)
        except Exception:
            pass

    # ---- Lambda iterations ----
    t_ = time.time()

    l1 = t1.clone()
    l2 = t2.clone() if use_cpu_t2 else t2.clone().to(device)

    n_dim = nvir * nocc + nvir * nocc * nvir * nocc
    diis_device = inp.diis_device
    l_all = torch.empty((0, n_dim), dtype = dtype, device = diis_device)
    e_all = torch.empty((0, n_dim), dtype = dtype, device = diis_device)

    converged = False

    maxiter = inp.maxiter
    r_convergence = inp.r_convergence
    flag_diis = inp.flag_diis
    diis_max_count = inp.diis_max_count
    diis_factor = inp.diis_factor

    print("\n starting Lambda iterations", flush = True)
    print(f" maxiter: {maxiter:4d}  ", f"conv: {r_convergence:9.2e}", flush = True)
    title = "  iter      dl       residual "
    separator = "-" * (len(title) + 2)
    print(separator, flush = True)
    print(title, flush = True)
    print(separator, flush = True)

    for i in range(1, maxiter + 1):
        Fvo_bar = compute_F_bar(l1)

        # update l1 and l2
        l1_new, dl1_norm_sq, rhs1_norm_sq, l2t2_vv, l2t2_oo = update_l1(l1, l2, Fvo_bar)
        use_diis = flag_diis and 4 <= i <= maxiter
        if use_diis:
            e_add = torch.empty(n_dim, dtype = dtype, pin_memory = device.type == 'cuda')
            e_add[:nvir * nocc].copy_((l1_new - l1).reshape(-1))
        else:
            e_add = None
        l2, dl2_norm_sq, rhs2_norm_sq = update_l2(l1, l2, l2t2_vv, l2t2_oo, e_add)
        l1 = l1_new
        del l1_new

        if flag_diis:
            if i == 4:
                print("  start DIIS", flush = True)
            if use_diis:
                l_add = torch.empty(n_dim, dtype = dtype, pin_memory = device.type == 'cuda')
                l_add[:nvir * nocc].copy_(l1.reshape(-1))
                l_add[nvir * nocc:].copy_(l2.reshape(-1))
                l_all = torch.cat([l_all, l_add.to(diis_device).unsqueeze(0)], dim = 0)
                e_all = torch.cat([e_all, e_add.to(diis_device).unsqueeze(0)], dim = 0)
                l_all, e_all, l_new = diis_cal(l_all, e_all, diis_max_count, dtype, diis_device, dtype2)
                l1_diis = l_new[:nvir * nocc].to(device).reshape(nvir, nocc)
                l1 = diis_factor * l1 + (1.0 - diis_factor) * l1_diis
                l2_diis = l_new[nvir * nocc:].reshape(nvir, nocc, nvir, nocc)
                if use_cpu_t2:
                    l2_mix = torch.empty((nvir, nocc, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
                    l2_mix.copy_(diis_factor * l2 + (1.0 - diis_factor) * l2_diis.cpu())
                    l2 = l2_mix
                else:
                    l2 = diis_factor * l2 + (1.0 - diis_factor) * l2_diis.to(device)
                del l1_diis, l2_diis
                del l_add, e_add, l_new

        if m_print:
            print("\n l1_diis:\n", l1.cpu().numpy(), flush = True)

        dl = torch.sqrt(dl1_norm_sq + dl2_norm_sq)
        residual = torch.sqrt(rhs1_norm_sq + rhs2_norm_sq.to(device))
        print("%4d  %12.4e  %10.4e" % (i, dl.item(), residual.item()), flush = True)

        if dl.item() < r_convergence and residual.item() < r_convergence:
            converged = True
            break

    print(separator, flush = True)
    del l_all, e_all, Fvv_hat, Foo_hat, Fvv_hat_add, Foo_hat_add

    if converged:
        print(" Lambda equations converged in", i, "iterations!", flush = True)
    else:
        print(" Lambda equations failed to converge within", maxiter, "iterations!", flush = True)
    print(" Lambda equation time:      ", f"{time.time() - t_:.6f}", "s", flush = True)

    print("", flush = True)
    print_amplitudes_t1(l1, name = "L")
    if m_print:
        print("\n l1:\n", l1.cpu().numpy(), flush = True)

    # ---- outputs (dataclass) ----
    out = replace(out,
        l1 = l1,
        l2 = l2,
    )
    # ---- workspace for the gradient solver ----
    state = dict(
        mf = mf, nocc = nocc, nvir = nvir, nmo = nmo, o = o, v = v, ncore = ncore, naux = naux,
        C = C, Cocc = Cocc, Cvir = Cvir, Dai = Dai, eo = eo, epsilon = epsilon,
        t1 = t1, t2 = t2, l1 = l1, l2 = l2,
        l2t2_vv = l2t2_vv, l2t2_oo = l2t2_oo,
        B_Q_ab = B_Q_ab, use_cpu_t2 = use_cpu_t2,
    )
    return out, state


# =====================================================================
# Z-vector equation and gradient solution
# =====================================================================

def solve_ground_state_grad(inp, out, state):
    dtype = inp.dtype
    dtype2 = inp.dtype2
    device = inp.device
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
    C = state['C']
    Cocc = state['Cocc']
    Cvir = state['Cvir']
    Dai = state['Dai']
    eo = state['eo']
    epsilon = state['epsilon']
    t1 = state['t1']
    t2 = state['t2']
    l1 = state['l1']
    l2 = state['l2']
    l2t2_vv = state['l2t2_vv']
    l2t2_oo = state['l2t2_oo']
    B_Q_ab = state['B_Q_ab']
    use_cpu_t2 = state['use_cpu_t2']

    state.clear()

    mol = mf.mol
    if ncore:
        raise NotImplementedError("The gradient requires all occupied orbitals correlated; set auto_frozen_core = False")
    if mol.spin != 0 or not np.all(np.isin(mf.mo_occ, [0, 2])):
        raise ValueError("Gradient requires a closed-shell RHF reference")
    norb = mol.nao_nr()

    aux_block = inp.aux_block
    vir_block = inp.vir_block
    occ_block = inp.occ_block

    if use_cpu_t2:
        def load_t2(key):
            return t2[key].to(device, non_blocking = True)

        def load_l2(key):
            return l2[key].to(device, non_blocking = True)
    else:
        def load_t2(key):
            return t2[key]

        def load_l2(key):
            return l2[key]

    # ---- untransformed DF factors in the MO basis, kept on the host ----
    B_Q_oo = torch.empty((naux, nocc, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
    B_Q_ov = torch.empty((naux, nocc, nvir), dtype = dtype, pin_memory = device.type == 'cuda')
    B_Q_vo = torch.empty((naux, nvir, nocc), dtype = dtype, pin_memory = device.type == 'cuda')
    B_Q_vv = torch.empty((naux, nvir, nvir), dtype = dtype, pin_memory = device.type == 'cuda')
    for Q0 in range(0, naux, aux_block):
        Q1 = min(Q0 + aux_block, naux)
        B_Q_block = B_Q_ab[Q0:Q1].to(device, non_blocking = True)
        tmp = torch.einsum('Qpq, pi->Qiq', B_Q_block, Cocc)
        B_Q_oo[Q0:Q1] = torch.einsum('Qiq, qj->Qij', tmp, Cocc)
        B_Q_ov[Q0:Q1] = torch.einsum('Qiq, qa->Qia', tmp, Cvir)
        del tmp
        tmp = torch.einsum('Qpq, pa->Qaq', B_Q_block, Cvir)
        B_Q_vo[Q0:Q1] = torch.einsum('Qaq, qi->Qai', tmp, Cocc)
        B_Q_vv[Q0:Q1] = torch.einsum('Qaq, qb->Qab', tmp, Cvir)
        del B_Q_block, tmp
    if device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()

    def assemble_bq(Boo, Bov, Bvo, Bvv):
        # Full MO-basis factor of one auxiliary vir_block
        tmp_B = torch.zeros((Boo.size(0), nmo, nmo), dtype = dtype, device = device)
        tmp_B[:, o, o] = Boo
        tmp_B[:, o, v] = Bov
        tmp_B[:, v, o] = Bvo
        tmp_B[:, v, v] = Bvv
        return tmp_B

    def make_gradient_rdm(t1, t2, l1, l2, l2t2_vv, l2t2_oo):
        # D_Q[Q,p,q] = sum_{rs} B_Q[r,s] dm2[p,q,r,s]; the four-index density is never formed

        if not use_cpu_t2 or device.type != 'cuda':
            contract_amplitudes = torch.einsum
        else:
            def contract_amplitudes(equation, left, right):
                left_on_host = left.device.type == 'cpu'
                right_on_host = right.device.type == 'cpu'
                if not (left_on_host or right_on_host):
                    return torch.einsum(equation, left, right)

                inputs, output = equation.replace(' ', '').split('->')
                left_indices, right_indices = inputs.split(',')
                if left_on_host and right_on_host:
                    # The two host amplitudes share a virtual index. Block it in both.
                    index = next(i for i in left_indices[::2] if i in right_indices[::2])
                else:
                    index = (left_indices if left_on_host else right_indices)[0]
                left_axis = left_indices.find(index)
                right_axis = right_indices.find(index)
                output_axis = output.find(index)
                extent = left.size(left_axis) if left_axis >= 0 else right.size(right_axis)

                for start in range(0, extent, vir_block):
                    size = min(vir_block, extent - start)
                    lhs = left.narrow(left_axis, start, size) if left_axis >= 0 else left
                    rhs = right.narrow(right_axis, start, size) if right_axis >= 0 else right
                    block = torch.einsum(equation, lhs.to(device, non_blocking = True),
                                         rhs.to(device, non_blocking = True))
                    del lhs, rhs
                    if output_axis < 0:
                        if start == 0:
                            result = block
                        else:
                            result.add_(block)
                    else:
                        if start == 0:
                            shape = list(block.shape)
                            shape[output_axis] = extent
                            result = block.new_empty(shape)
                        result.narrow(output_axis, start, size).copy_(block)
                    del block
                return result

        # ---- one-particle density, blocked over the virtual index ----
        dm1mo = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        doo = - t1.T @ l1 - l2t2_oo.T
        dvv = t1 @ l1.T + l2t2_vv.T
        dm1mo[o, o] = doo + doo.T
        dm1mo[v, v] = dvv + dvv.T
        del doo, dvv

        D_Q = torch.zeros((naux, nmo, nmo), dtype = dtype, device = device)

        # ---- d^{ijkl}: vir_block the occupied pair (r, s), two index layouts ----
        for k0 in range(0, nocc, occ_block):
            k1 = min(k0 + occ_block, nocc)
            t2k = load_t2((slice(None), slice(None), slice(None), slice(k0, k1)))
            t1k = t1[:, slice(k0, k1)]
            for l0 in range(0, nocc, occ_block):
                lend = min(l0 + occ_block, nocc)
                l2l = load_l2((slice(None), slice(None), slice(None), slice(l0, lend)))
                # Direct layout g[i, j, k, l]
                tmp_A = torch.einsum('aibk, ajbl->ijkl', t2k, l2l)
                tmp_x = torch.einsum('bk, ajbl->ajkl', t1k, l2l)
                tmp_A += torch.einsum('ai, ajkl->ijkl', t1, tmp_x)
                del tmp_x
                # Exchange layout g[k, j, i, l]
                tmp_y = torch.einsum('biak, ajbl->kjil', t2k, l2l)
                tmp_x = torch.einsum('bi, ajbl->ajil', t1, l2l)
                tmp_y += torch.einsum('ak, ajil->kjil', t1k, tmp_x)
                del tmp_x
                tmp_V = 2.0 * tmp_A
                tmp_V -= tmp_y.permute(2, 1, 0, 3)
                tmp_V += 2.0 * tmp_A.permute(1, 0, 2, 3)
                tmp_V -= tmp_y.permute(1, 2, 0, 3)
                del tmp_A, tmp_y
                for Q0, Q1, Boo in Prefetch((B_Q_oo,), naux, aux_block, device):
                    D_Q[Q0:Q1, o, o] += torch.einsum('Qkl, ijkl->Qij', Boo[:, slice(k0, k1), slice(l0, lend)], tmp_V)
                del tmp_V

        # ---- d^{abcd}: vir_block the first and third virtual indices ----
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            for c0 in range(0, nvir, vir_block):
                c1 = min(c0 + vir_block, nvir)
                l2c = load_l2((slice(a0, a1), slice(None), slice(c0, c1), slice(None)))
                tmp_A = contract_amplitudes('bidj, aicj->abcd', t2, l2c)
                tmp_p = torch.einsum('bi, aicj->bacj', t1, l2c)
                tmp_A += torch.einsum('dj, bacj->abcd', t1, tmp_p)
                del tmp_p
                tmp_V = 4.0 * tmp_A
                tmp_V -= 2.0 * tmp_A.permute(0, 3, 2, 1)
                del tmp_A
                for Q0, Q1, Bvv in Prefetch((B_Q_vv,), naux, aux_block, device):
                    D_Q[Q0:Q1, slice(nocc + a0, nocc + a1), v] += torch.einsum('Qcd, abcd->Qab', Bvv[:, slice(c0, c1), :], tmp_V)
                del tmp_V

        # ---- d^{ijka}: vir_block the first occupied index j ----
        for j0 in range(0, nocc, occ_block):
            j1 = min(j0 + occ_block, nocc)
            l1j = l1[:, slice(j0, j1)]
            t1j = t1[:, slice(j0, j1)]
            l2j = load_l2((slice(None), slice(j0, j1), slice(None), slice(None)))
            tmp_V = - contract_amplitudes('akbi, bj->ijka', t2, l1j)
            tmp_w = t1.T @ l1j
            tmp_V -= torch.einsum('ak, ij->ijka', t1, tmp_w)
            for i0 in range(0, nocc, occ_block):
                i1 = min(i0 + occ_block, nocc)
                tmp_V[i0:i1] -= torch.einsum('bj, akbi->ijka', t1j, load_l2((slice(None), slice(None), slice(None), slice(i0, i1))))
            tmp_W = torch.einsum('ck, bjcl->bjlk', t1, l2j)
            tmp_V += contract_amplitudes('albi, bjlk->ijka', t2, tmp_W)
            del tmp_W
            tmp_W = torch.einsum('ci, bjcl->bjli', t1, l2j)
            tmp_V += contract_amplitudes('akbl, bjli->ijka', t2, tmp_W)
            del tmp_W
            tmp_W = torch.einsum('bi, bjcl->ijcl', t1, l2j)
            tmp_V -= 2.0 * contract_amplitudes('akcl, ijcl->ijka', t2, tmp_W)
            tmp_V += contract_amplitudes('alck, ijcl->ijka', t2, tmp_W)
            del tmp_W
            tmp_w2 = contract_amplitudes('bicl, bjcl->ij', t2, l2j)
            tmp_V -= 2.0 * torch.einsum('ak, ij->ijka', t1, tmp_w2)
            del tmp_w2
            tmp_w2 = contract_amplitudes('blci, bjcl->ij', t2, l2j)
            tmp_V += torch.einsum('ak, ij->ijka', t1, tmp_w2)
            del tmp_w2, tmp_w
            tmp_W = torch.einsum('al, bjcl->bjca', t1, l2j)
            tmp_V += contract_amplitudes('bick, bjca->ijka', t2, tmp_W)
            tmp_w2 = torch.einsum('ck, bjca->bjka', t1, tmp_W)
            tmp_V += torch.einsum('bi, bjka->ijka', t1, tmp_w2)
            del tmp_W, tmp_w2
            tmp_V = 2.0 * tmp_V - tmp_V.permute(2, 1, 0, 3)
            for Q0, Q1, Boo, Bov in Prefetch((B_Q_oo, B_Q_ov), naux, aux_block, device):
                D_Q[Q0:Q1, o, slice(j0, j1)] += torch.einsum('Qka, ijka->Qij', Bov, tmp_V)
                D_Q[Q0:Q1, o, v] += torch.einsum('Qij, kaij->Qka', Boo[:, :, slice(j0, j1)], tmp_V.permute(2, 3, 0, 1))
                D_Q[Q0:Q1, slice(j0, j1), o] += torch.einsum('Qak, jiak->Qji', Bov.transpose(1, 2), tmp_V.permute(1, 0, 3, 2))
                D_Q[Q0:Q1, v, o] += torch.einsum('Qji, akji->Qak', Boo[:, slice(j0, j1), :], tmp_V.permute(3, 2, 1, 0))
                del Boo, Bov
            del tmp_V

        # ---- d^{iabc}: vir_block the second virtual index ----
        for b0 in range(0, nvir, vir_block):
            b1 = min(b0 + vir_block, nvir)
            l1b = l1[slice(b0, b1), :]
            l2b = load_l2(slice(b0, b1))
            tmp_V = contract_amplitudes('aicj, bj->iabc', t2, l1b)
            tmp_w = t1 @ l1b.T
            tmp_V += torch.einsum('ai, cb->iabc', t1, tmp_w)
            del tmp_w
            tmp_V += contract_amplitudes('bj, aicj->iabc', t1[slice(b0, b1), :], l2)
            tmp_W = contract_amplitudes('akcj, bjdk->acbd', t2, l2b)
            tmp_V -= torch.einsum('di, acbd->iabc', t1, tmp_W)
            del tmp_W
            tmp_W = torch.einsum('cj, bjdk->bdkc', t1, l2b)
            tmp_W2 = torch.einsum('ak, bdkc->bdca', t1, tmp_W)
            del tmp_W
            tmp_V -= torch.einsum('di, bdca->iabc', t1, tmp_W2)
            del tmp_W2
            tmp_W = torch.einsum('ck, bjdk->bjdc', t1, l2b)
            tmp_V -= contract_amplitudes('aidj, bjdc->iabc', t2, tmp_W)
            del tmp_W
            tmp_W = contract_amplitudes('aidk, bjdk->aibj', t2, l2b)
            tmp_V += 2.0 * torch.einsum('cj, aibj->iabc', t1, tmp_W)
            del tmp_W
            tmp_W = contract_amplitudes('akdi, bjdk->aibj', t2, l2b)
            tmp_V -= torch.einsum('cj, aibj->iabc', t1, tmp_W)
            del tmp_W
            tmp_W = torch.einsum('ak, bjdk->bjda', t1, l2b)
            tmp_V -= contract_amplitudes('cjdi, bjda->iabc', t2, tmp_W)
            del tmp_W
            tmp_W = contract_amplitudes('cjdk, bjdk->cb', t2, l2b)
            tmp_V += 2.0 * torch.einsum('ai, cb->iabc', t1, tmp_W)
            del tmp_W
            tmp_W = contract_amplitudes('ckdj, bjdk->cb', t2, l2b)
            tmp_V -= torch.einsum('ai, cb->iabc', t1, tmp_W)
            del tmp_W
            tmp_V = 2.0 * tmp_V - tmp_V.permute(0, 3, 2, 1)
            for Q0, Q1, Bov, Bvv in Prefetch((B_Q_ov, B_Q_vv), naux, aux_block, device):
                D_Q[Q0:Q1, o, v] += torch.einsum('Qbc, iabc->Qia', Bvv[:, slice(b0, b1), :], tmp_V)
                D_Q[Q0:Q1, slice(nocc + b0, nocc + b1), v] += torch.einsum('Qia, bcia->Qbc', Bov, tmp_V.permute(2, 3, 0, 1))
                D_Q[Q0:Q1, v, slice(nocc + b0, nocc + b1)] += torch.einsum('Qai, cbai->Qcb', Bov.transpose(1, 2), tmp_V.permute(3, 2, 1, 0))
                D_Q[Q0:Q1, v, o] += torch.einsum('Qcb, aicb->Qai', Bvv[:, :, slice(b0, b1)], tmp_V.permute(1, 0, 3, 2))
                del Bov, Bvv
            del tmp_V

        # ---- d^{iabj}: vir_block the virtual pair (r, s) ----
        def ovvo_body(t1b, l1a, t2b, l2a):
            # dovvo[a, b] vir_block of the (o,v,v,o) density
            G = 2.0 * torch.einsum('bj, ai->iabj', t1b, l1a)
            G += 4.0 * contract_amplitudes('bjck, aick->iabj', t2b, l2a)
            G -= 2.0 * contract_amplitudes('bjck, akci->iabj', t2b, l2a)
            G -= 2.0 * contract_amplitudes('bkcj, aick->iabj', t2b, l2a)
            G += contract_amplitudes('bkcj, akci->iabj', t2b, l2a)
            tmp_w = contract_amplitudes('bk, aick->aicb', t1b, l2a)
            G -= 2.0 * torch.einsum('cj, aicb->iabj', t1, tmp_w)
            del tmp_w
            tmp_w = contract_amplitudes('bk, akci->baci', t1b, l2a)
            G += torch.einsum('cj, baci->iabj', t1, tmp_w)
            del tmp_w
            return G

        for b0 in range(0, nvir, vir_block):
            b1 = min(b0 + vir_block, nvir)
            t1b = t1[slice(b0, b1), :]
            l1b = l1[slice(b0, b1), :]
            t2b = load_t2(slice(b0, b1))
            l2b = load_l2(slice(b0, b1))
            # Reversal of the density is another vir_block evaluation, not a permutation
            tmp_V = ovvo_body(t1b, l1, t2b, l2)
            tmp_V += ovvo_body(t1, l1b, t2, l2b).permute(3, 2, 1, 0)
            for Q0, Q1, Bov in Prefetch((B_Q_ov,), naux, aux_block, device):
                # The p,q transpose partner is supplied by the final average
                D_Q[Q0:Q1, o, v] += 2.0 * torch.einsum('Qbj, iabj->Qia', Bov.transpose(1, 2)[:, slice(b0, b1)], tmp_V)
                del Bov
            del tmp_V

        # ---- d^{ijab}: vir_block the first virtual index a ----
        for a0 in range(0, nvir, vir_block):
            a1 = min(a0 + vir_block, nvir)
            l1a = l1[slice(a0, a1), :]
            l2a = load_l2(slice(a0, a1))
            tmp_V = - torch.einsum('bi, aj->ijab', t1, l1a)
            tmp_V -= 2.0 * contract_amplitudes('bkci, akcj->ijab', t2, l2a)
            tmp_V += contract_amplitudes('bick, akcj->ijab', t2, l2a)
            tmp_V -= 2.0 * contract_amplitudes('bick, ajck->ijab', t2, l2a)
            tmp_V += contract_amplitudes('bkci, ajck->ijab', t2, l2a)
            tmp_w = torch.einsum('bk, akcj->acjb', t1, l2a)
            tmp_V -= 2.0 * torch.einsum('ci, acjb->ijab', t1, tmp_w)
            del tmp_w
            tmp_w = torch.einsum('bk, ajck->ajcb', t1, l2a)
            tmp_V += torch.einsum('ci, ajcb->ijab', t1, tmp_w)
            del tmp_w
            # The oo contraction uses the i,j exchange of the pair, the vv one the a,b exchange
            tmp_W = tmp_V + tmp_V.permute(1, 0, 2, 3)
            for Q0, Q1, Boo, Bvv in Prefetch((B_Q_oo, B_Q_vv), naux, aux_block, device):
                D_Q[Q0:Q1, o, o] += torch.einsum('Qab, ijab->Qij', Bvv[:, slice(a0, a1), :], tmp_W)
                # The p,q transpose partner is supplied by the final average
                D_Q[Q0:Q1, slice(nocc + a0, nocc + a1), v] += 2.0 * torch.einsum('Qij, ijab->Qab', Boo, tmp_V)
                del Boo, Bvv
            del tmp_V, tmp_W

        # ---- d^{iajb}: vir_block the virtual pair (r, s) ----
        s1 = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        s2 = torch.zeros((nocc, nocc), dtype = dtype, device = device)
        tmp_s5 = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        tmp_s6 = torch.zeros((nvir, nvir), dtype = dtype, device = device)
        for d0 in range(0, nvir, vir_block):
            d1 = min(d0 + vir_block, nvir)
            t2d = load_t2((slice(None), slice(None), slice(d0, d1), slice(None)))
            l2d = load_l2((slice(None), slice(None), slice(d0, d1), slice(None)))
            s1 += torch.einsum('cjdl, ckdl->kj', t2d, l2d)
            s2 += torch.einsum('cldj, ckdl->kj', t2d, l2d)
            tmp_s5 += torch.einsum('bkdl, ckdl->cb', t2d, l2d)
            tmp_s6 += torch.einsum('bldk, ckdl->cb', t2d, l2d)
            del t2d, l2d

        def ovov_body(t1a, t1b, t2a, t2b, t2ab, l2ab, s5b, s6b):
            # govov[i, a, j, b] vir_block of the (o,v,o,v) density
            tmp_V = 0.5 * (l2ab.permute(1, 0, 3, 2) + t2ab.permute(1, 0, 3, 2))
            tmp_V += 0.5 * torch.einsum('ai, bj->iajb', t1a, t1b)
            tmp_w = contract_amplitudes('aick, ck->ai', t2a, l1)
            tmp_V += 2.0 * torch.einsum('ai, bj->iajb', tmp_w, t1b)
            del tmp_w
            tmp_w = contract_amplitudes('akci, ck->ai', t2a, l1)
            tmp_V -= torch.einsum('ai, bj->iajb', tmp_w, t1b)
            del tmp_w
            tmp_w = t1.T @ l1
            tmp_V -= torch.einsum('aibk, jk->iajb', t2ab, tmp_w)
            del tmp_w
            tmp_w = t1b @ l1.T
            tmp_V -= contract_amplitudes('aicj, bc->iajb', t2a, tmp_w)
            tmp_w = l1 @ t1b.T
            z = tmp_w.T @ t1
            tmp_V -= torch.einsum('ai, bj->iajb', t1a, z)
            del tmp_w, z
            # (t2 + t1 t1) x (t2 + t1 t1) x l2 group
            u = contract_amplitudes('akbl, ckdl->abcd', t2ab, l2)
            tmp_V += 0.5 * contract_amplitudes('cidj, abcd->iajb', t2, u)
            tmp_w = torch.einsum('dj, abcd->abcj', t1, u)
            tmp_V += 0.5 * torch.einsum('ci, abcj->iajb', t1, tmp_w)
            del tmp_w, u
            tmp_w = contract_amplitudes('ak, ckdl->acdl', t1a, l2)
            u = torch.einsum('bl, acdl->abcd', t1b, tmp_w)
            del tmp_w
            tmp_V += 0.5 * contract_amplitudes('cidj, abcd->iajb', t2, u)
            tmp_w = torch.einsum('dj, abcd->abcj', t1, u)
            tmp_V += 0.5 * torch.einsum('ci, abcj->iajb', t1, tmp_w)
            del tmp_w, u
            # -(t2 + t1 t1) x (2 t2 - P t2) x l2
            tmp_w = torch.einsum('aibk, kj->iajb', t2ab, s1)
            tmp_V -= 2.0 * tmp_w
            del tmp_w
            tmp_V += torch.einsum('aibk, kj->iajb', t2ab, s2)
            tmp_w = t1b @ s1
            tmp_V -= 2.0 * torch.einsum('ai, bj->iajb', t1a, tmp_w)
            del tmp_w
            tmp_w = t1b @ s2
            tmp_V += torch.einsum('ai, bj->iajb', t1a, tmp_w)
            del tmp_w
            tmp_w = contract_amplitudes('aicj, cb->iajb', t2a, s5b)
            tmp_V -= 2.0 * tmp_w
            del tmp_w
            tmp_V += contract_amplitudes('aicj, cb->iajb', t2a, s6b)
            tmp_w = s5b.T @ t1
            tmp_V -= 2.0 * torch.einsum('ai, bj->iajb', t1a, tmp_w)
            del tmp_w
            tmp_w = s6b.T @ t1
            tmp_V += torch.einsum('ai, bj->iajb', t1a, tmp_w)
            del tmp_w
            # t2 x t2 x l2 group
            tmp_p = contract_amplitudes('akdj, ckdl->ajcl', t2a, l2)
            tmp_V += 0.5 * contract_amplitudes('blci, ajcl->iajb', t2b, tmp_p)
            del tmp_p
            p2 = contract_amplitudes('aicl, ckdl->aikd', t2a, l2)
            tmp_V += 0.5 * contract_amplitudes('bkdj, aikd->iajb', t2b, p2)
            tmp_V -= contract_amplitudes('bjdk, aikd->iajb', t2b, p2)
            tmp_w = torch.einsum('bk, aikd->aibd', t1b, p2)
            tmp_V += torch.einsum('dj, aibd->iajb', t1, tmp_w)
            del tmp_w
            tmp_p = contract_amplitudes('akdi, ckdl->aicl', t2a, l2)
            tmp_V += 0.5 * contract_amplitudes('bjcl, aicl->iajb', t2b, tmp_p)
            del tmp_p
            p4 = contract_amplitudes('aick, ckdl->aidl', t2a, l2)
            tmp_V -= contract_amplitudes('bldj, aidl->iajb', t2b, p4)
            tmp_V += 2.0 * contract_amplitudes('bjdl, aidl->iajb', t2b, p4)
            p5 = contract_amplitudes('akci, ckdl->aidl', t2a, l2)
            tmp_V += 0.5 * contract_amplitudes('bldj, aidl->iajb', t2b, p5)
            tmp_V -= contract_amplitudes('bjdl, aidl->iajb', t2b, p5)
            del p4, p5
            tmp_p = contract_amplitudes('aidl, ckdl->aick', t2a, l2)
            tmp_w = torch.einsum('bk, aick->aicb', t1b, tmp_p)
            tmp_V -= 2.0 * torch.einsum('cj, aicb->iajb', t1, tmp_w)
            del tmp_w, tmp_p
            tmp_p = contract_amplitudes('aldi, ckdl->aick', t2a, l2)
            tmp_w = torch.einsum('bk, aick->aicb', t1b, tmp_p)
            tmp_V += torch.einsum('cj, aicb->iajb', t1, tmp_w)
            del tmp_w, tmp_p
            u = contract_amplitudes('blci, ckdl->bikd', t2b, l2)
            tmp_w = torch.einsum('ak, bikd->abid', t1a, u)
            del u
            tmp_V += torch.einsum('dj, abid->iajb', t1, tmp_w)
            del tmp_w, p2
            return tmp_V

        for b0 in range(0, nvir, vir_block):
            b1 = min(b0 + vir_block, nvir)
            t1b = t1[slice(b0, b1), :]
            t2b = load_t2(slice(b0, b1))
            tmp_T1 = ovov_body(t1, t1b, t2, t2b, t2b.permute(2, 3, 0, 1), load_l2((slice(None), slice(None), slice(b0, b1), slice(None))), tmp_s5[:, slice(b0, b1)], tmp_s6[:, slice(b0, b1)])
            tmp_V = 2.0 * tmp_T1 - tmp_T1.permute(2, 1, 0, 3)
            del tmp_T1
            # The reversed density is another vir_block evaluation, not a permutation
            tmp_T2 = ovov_body(t1b, t1, t2b, t2, t2b, load_l2(slice(b0, b1)), tmp_s5, tmp_s6)
            tmp_V += 2.0 * tmp_T2.permute(2, 3, 0, 1) - tmp_T2.permute(0, 3, 2, 1)
            del tmp_T2
            for Q0, Q1, Bov in Prefetch((B_Q_ov,), naux, aux_block, device):
                # The p,q transpose partner is supplied by the final average
                D_Q[Q0:Q1, o, v] += 2.0 * torch.einsum('Qjb, iajb->Qia', Bov[:, :, slice(b0, b1)], tmp_V)
                del Bov
            del tmp_V
        del s1, s2, tmp_s5, tmp_s6

        # Every vir_block enters together with its p,q transpose, so the average is the full contraction
        D_Q = 0.5 * (D_Q + D_Q.transpose(1, 2))
        return dm1mo, D_Q

    # calculate B_d2
    t_ = time.time()
    print("\n calculating B_d2 ...", flush = True)
    dm1mo, D_Q = make_gradient_rdm(t1, t2, l1, l2, l2t2_vv, l2t2_oo)
    print(" B_d2 time:   ", f"{time.time() - t_:.6f}", "s", flush = True)

    # ---- RHF Coulomb and exchange response in the MO basis ----
    def gradient_veff(dm1):
        out_veff = torch.zeros((nmo, nmo), dtype = dtype, device = device)
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block, device):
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
        for _, _, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block, device):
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
    for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block, device):
        tmp_B = assemble_bq(Boo, Bov, Bvo, Bvv)
        Imat -= torch.einsum('Qip, Qiq->pq', tmp_B, D_Q[Q0:Q1])
        del tmp_B
    Xvo = 2.0 * gradient_veff(dm1mo)[v, o] + Imat[o, v].T - Imat[v, o]

    diis_device = inp.diis_device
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
            z_all = torch.cat([z_all, z_add.to(diis_device).unsqueeze(0)], dim = 0)
            e_all = torch.cat([e_all, e_add.to(diis_device).unsqueeze(0)], dim = 0)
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

    # fold the Z-vector into the off-diagonal vir_block of the one-particle density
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
    for Q0, Q1, Boo, Bov, Bvo, Bvv in Prefetch((B_Q_oo, B_Q_ov, B_Q_vo, B_Q_vv), naux, aux_block, device):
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

    # Metric contribution M_PQ = sum_uv K_P_uv D_P_uv with K_P_uv = (V^-1/2 B)_P_uv,
    # Block both auxiliary indices so the host AO factors are transferred in chunks.
    M_PQ = torch.zeros((naux, naux), dtype = dtype, device = device)
    for P0 in range(0, naux, aux_block):
        P1 = min(P0 + aux_block, naux)
        metric_block = V_inv_half[P0:P1].to(dtype)
        K_P_uv = torch.zeros_like(D_P_uv[P0:P1])
        for Q0, Q1, B_Q_block in Prefetch((B_Q_ab,), naux, aux_block, device):
            K_P_uv += torch.einsum('PQ, Quv->Puv', metric_block[:, Q0:Q1], B_Q_block)
            del B_Q_block
        M_PQ[P0:P1] = torch.einsum('Puv, Quv->PQ', K_P_uv, D_P_uv)
        del K_P_uv, metric_block
    M_PQ = 0.5 * (M_PQ + M_PQ.T)
    del V_inv_half, metric_np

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
    return out


# =====================================================================
# Memory prediction: CPU/GPU tensor footprints of all enabled solvers.
# =====================================================================

def estimate_memory_usage(inp, nao, naux, nmo, nocc, nvir, vir_block, occ_block, aux_block):
    # ---- dimensions and storage ----
    if min(nao, naux, nmo) <= 0 or min(nocc, nvir) < 0 or nocc + nvir > nmo:
        raise ValueError("Invalid orbital or auxiliary dimensions for the memory estimate")
    elem = torch.empty((), dtype = inp.dtype).element_size()
    elem2 = torch.empty((), dtype = inp.dtype2).element_size()
    elem_ref = torch.empty((), dtype = torch.float64).element_size()
    ov = nocc * nvir
    ov2 = ov * ov
    nactive = nocc + nvir
    triplet = bool(inp.triplet)
    channels = 2 if triplet else 1
    n_dim = ov + ov2
    ex_dim = ov + channels * ov2
    nphysical = ov + nocc * (nocc - 1) * nvir * (nvir - 1) // 4 + ov * (ov - 1) // 2 if triplet else ov + ov * (ov + 1) // 2
    nroot = min(max(0, inp.nroot or 0), nphysical) if inp.singlet or triplet else 0
    use_cpu_t2 = inp.cpu_offload
    cuda = inp.device.type == 'cuda'
    diis_cuda = inp.diis_device.type == 'cuda'
    compile_enabled = cuda and inp.use_compile and hasattr(torch, 'compile')
    free = torch.cuda.mem_get_info(inp.device)[0] if cuda else None
    compute_index = inp.device.index if inp.device.index is not None else torch.cuda.current_device() if cuda else None
    diis_index = inp.diis_device.index if inp.diis_device.index is not None else torch.cuda.current_device() if diis_cuda else None
    separate_diis_gpu = diis_cuda and (not cuda or compute_index != diis_index)

    # Match configure_blocks(), using the actual extent of the final partial block.
    if not cuda:
        vir_block = 16 if vir_block is None or vir_block <= 0 else vir_block
        occ_block = 16 if occ_block is None or occ_block <= 0 else occ_block
        aux_block = 16 if aux_block is None or aux_block <= 0 else aux_block
    else:
        def choose(dim, need, budget):
            low, high, block = 1, dim, min(1, dim)
            while low <= high:
                trial = (low + high) // 2
                if need(trial) <= budget:
                    block = trial
                    low = trial + 1
                else:
                    high = trial - 1
            return block

        if vir_block is None or vir_block <= 0:
            vir_block = choose(nvir, lambda x: x * (nvir ** 3 + 3.0 * nocc * nocc * nvir + 2.0 * ov) * elem, 0.05 * free)
        if occ_block is None or occ_block <= 0:
            tmp_vir_block = min(nvir, vir_block)
            occ_block = choose(nocc, lambda x: max(6.0 * x * nocc * nvir * nvir + 2.0 * tmp_vir_block * ov * x, x * nocc ** 3 + x * nocc * nvir * nvir) * elem, 0.05 * free)
        if aux_block is None or aux_block <= 0:
            aux_block = choose(naux, lambda x: x * (3.0 * nao * nao + nao * max(nocc, nvir)) * elem, 0.10 * free)
        bytes_per_aux = (4 * nao * nao + 2 * nao * max(nocc, nvir)) * elem
        aux_block = min(aux_block, max(1, (4 << 30) // bytes_per_aux))
    vir_block = min(nvir, max(0, vir_block))
    occ_block = min(nocc, max(0, occ_block))
    aux_block = min(naux, max(1, aux_block))

    amplitude_block = vir_block * nocc * nvir * nocc
    occupied_amplitude = occ_block * nocc * nvir * nvir
    occupied_core = occ_block * nocc ** 3
    virtual_core = vir_block * nvir ** 3
    pair_block = vir_block * vir_block * nocc * nocc
    # Up to three chunks coexist during prefetch/stream handover.
    prefetch_work = 3.0 * aux_block * nactive * nactive
    response_work = aux_block * (2.0 * nocc * nocc + 2.0 * nvir * nvir + 4.0 * ov)
    small_tensors = (nao * nmo + 4.0 * nmo + 3.0 * ov + 3.0 * nactive * nactive) * elem
    # PySCF MO/AO arrays and its packed, double-precision density-fitting factors.
    reference_host = (6.0 * nao * nao + 2.0 * nao * nmo + nmo + naux * nao * (nao + 1) / 2.0) * elem_ref
    ao_factors = naux * nao * nao * elem
    mo_factors = naux * nactive * nactive * elem
    t2_host = ov2 * elem if use_cpu_t2 or not cuda else 0.0
    t2_device = ov2 * elem if cuda and not use_cpu_t2 else 0.0
    host_base = reference_host + ao_factors + mo_factors + t2_host
    device_base = small_tensors + t2_device
    diis_count = min(max(0, inp.diis_max_count), max(0, inp.maxiter - 3)) if inp.flag_diis else 0

    def diis_memory(length, roots = 1):
        if diis_count == 0 or roots == 0 or length == 0:
            return 0.0, 0.0, 0.0
        # Histories persist for every root; concatenation/pruning handles one root.
        history = 2.0 * roots * diis_count * length * elem
        workspace = (2.0 * diis_count + 8.0) * length * elem + 8.0 * (diis_count + 1) ** 2 * elem2
        if inp.dtype2 != inp.dtype:
            workspace += (diis_count + 1.0) * length * elem2
        total = history + workspace
        if not diis_cuda:
            return total, 0.0, 0.0
        return (0.0, 0.0, total) if separate_diis_gpu else (0.0, total, 0.0)

    # ---- ground state ----
    # RI construction, transforms and updates peak at different times.
    ri_host = reference_host + max((elem_ref + elem) * naux * nao * nao, 2.0 * ao_factors + naux * naux * elem_ref)
    ri_work = max(6.0 * naux * naux, 4.0 * aux_block * nao * nao + 2.0 * aux_block * nao * max(nocc, nvir)) * elem
    transform_work = (aux_block * nao * nao + aux_block * nao * max(nocc, nvir) + 2.0 * aux_block * nactive * nactive + 2.0 * nao * nactive) * elem
    occupied_work = occupied_core + occupied_amplitude + 3.0 * amplitude_block
    virtual_work = max(virtual_core + 4.0 * amplitude_block, 10.0 * amplitude_block)
    nonlinear_work = 7.0 * occupied_amplitude + 6.0 * amplitude_block + 3.0 * vir_block * occ_block * ov
    singles_work = amplitude_block + 5.0 * aux_block * ov + 4.0 * nactive * nactive
    energy_work = (3.0 * amplitude_block if use_cpu_t2 else 2.0 * ov2) + 3.0 * aux_block * ov
    update_work = (prefetch_work + max(occupied_work, virtual_work, nonlinear_work, singles_work)) * elem
    if not use_cpu_t2:
        update_work += ov2 * elem
    ground_work = max(transform_work, update_work, energy_work * elem)
    # t2_cpu keeps the initial allocation alive after the first T2 update.
    initial_t2_host = t2_host if use_cpu_t2 and inp.maxiter > 0 else 0.0
    ground_host_work = t2_host if use_cpu_t2 else 0.0
    if inp.maxiter > 1:
        ground_host_work += initial_t2_host
    ground_cpu_diis, ground_gpu_diis, gs_other_gpu = diis_memory(n_dim)
    staging = 2.0 * n_dim * elem if diis_count and (cuda or diis_cuda) else 0.0
    gs_cpu = max(ri_host, host_base + ground_host_work + staging + ground_cpu_diis)
    gs_gpu = device_base + naux * ov * elem + ground_gpu_diis + ground_work if cuda else 0.0
    if cuda:
        gs_gpu = max(gs_gpu, small_tensors + ri_work)
    else:
        gs_cpu = max(host_base + ground_host_work + staging + ground_cpu_diis + device_base + naux * ov * elem + ground_work, ri_host + small_tensors + ri_work)
    # One extra largest kernel workspace is a heuristic compiler allowance.
    gs_compile = max(occupied_work, virtual_core, singles_work) * elem if compile_enabled else 0.0
    gs_gpu += gs_compile

    # ---- CCSD(T) ----
    # (T) explicitly copies the complete T2 to the compute device, even with offload.
    triples_cpu = triples_gpu = triples_other_gpu = 0.0
    if inp.flag_ccsd_t:
        triples_integrals = nocc * nvir ** 3 + nvir * nocc ** 3 + ov2
        triples_work = (naux * (nocc * nocc + nvir * nvir) + 2.0 * triples_integrals + 24.0 * nocc ** 3 + 3.0 * aux_block * nao * nao + 2.0 * aux_block * nao * max(nocc, nvir)) * elem
        triples_cpu = reference_host + ao_factors + t2_host + initial_t2_host
        if cuda:
            triples_gpu = device_base + naux * ov * elem + triples_work + (ov2 * elem if use_cpu_t2 else 0.0)
        else:
            triples_cpu += device_base + naux * ov * elem + triples_work

    # ---- excited state ----
    ex_cpu = ex_gpu = ex_other_gpu = ex_output = ex_compile = 0.0
    davidson_space = 0
    if nroot:
        ex_elem2 = elem_ref if inp.use_eom_davidson else elem2
        occupied_work = (channels + 3.0) * occupied_core + (channels + 2.0) * occ_block * nocc * nvir * nocc + 3.0 * amplitude_block
        virtual_work = (19.0 if triplet else 14.0) * amplitude_block + 4.0 * vir_block * nocc ** 3
        projection_work = max(2.0 * amplitude_block, 3.0 * pair_block) if triplet else 0.0
        action_work = (prefetch_work + response_work + max(occupied_work, virtual_work) + 6.0 * nactive * nactive) * elem
        # Trial R2 plus sigma/CDE buffers: three singlet or six triplet arrays.
        action_arrays = (6.0 if triplet else 3.0) * ov2 * elem
        action_host = action_arrays + projection_work * elem if use_cpu_t2 else 0.0
        action_device = 0.0 if use_cpu_t2 else action_arrays + projection_work * elem
        # NumPy vectors and shared torch views are counted only once.
        cis_count = min(nroot + 3, ov) if inp.use_eom_davidson else min(nroot, ov)
        search_count = min(cis_count + 8, ov) if inp.use_eom_davidson and inp.symmetry else cis_count
        guess_count = max(nroot, search_count)
        guess_vectors = guess_count * ex_dim * ex_elem2
        if inp.singlet_target is not None or inp.triplet_target is not None:
            guess_vectors += 2 * ov2
        diagonal = ex_dim * ex_elem2
        vector_work = (3.0 * nroot + 8.0) * ex_dim * ex_elem2
        if inp.use_eom_davidson:
            davidson_space = min(max(32, 10 * nroot, 3 * search_count), guess_count + nroot * max(0, inp.maxiter - 1) + search_count * min(inp.maxiter, 6), nphysical)
            retained = min(max(2 * nroot, search_count), davidson_space)
            # Basis and sigma lists coexist with V/AV and Ritz/restart work arrays.
            vector_work = (4.0 * davidson_space + 2.0 * retained + 5.0 * nroot + 8.0) * ex_dim * ex_elem2
            vector_work += (10.0 * davidson_space ** 2 + 4.0 * davidson_space * retained) * ex_elem2
            vector_work += projection_work * ex_elem2
        excited_cpu_diis, excited_gpu_diis, ex_other_gpu = diis_memory(ex_dim, nroot) if not inp.use_eom_davidson else (0.0, 0.0, 0.0)
        ex_output = nroot * ex_dim * elem + nroot * ex_elem2
        output_host = ex_output + (2.0 * nroot + 1.0) * ex_dim * ex_elem2
        ex_cpu = host_base + max(action_host + guess_vectors + diagonal + vector_work + excited_cpu_diis, output_host)
        ex_gpu = device_base + action_device + action_work + excited_gpu_diis if cuda else 0.0
        if not cuda:
            ex_cpu += device_base + action_device + action_work
        if inp.flag_cis == 'pyscf' and nmo <= inp.cis_self_nmo:
            cis_space = min(ov, max(20, 2 * cis_count + 8))
            cis_host = (6.0 * cis_space * ov + 4.0 * nao * nao * cis_count) * elem_ref
        else:
            cis_space = min(ov, max(20, 2 * cis_count + 1)) if cis_count < ov else 0
            # scipy eigsh uses float64 regardless of dtype2; no dense CIS matrix.
            cis_host = (4.0 * cis_space * ov + 3.0 * cis_space ** 2 + 4.0 * ov) * elem_ref
        cis_host += guess_vectors + diagonal
        ex_cpu = max(ex_cpu, host_base + cis_host + (device_base if not cuda else 0.0))
        if cuda:
            ex_gpu = max(ex_gpu, device_base + (prefetch_work + response_work + 4.0 * ov) * elem)
        ex_compile = max(occupied_work, virtual_work, response_work) * elem if compile_enabled else 0.0
        ex_gpu += ex_compile

    # ---- lambda multiplier ----
    lam_cpu = lam_gpu = lam_other_gpu = lam_compile = 0.0
    if inp.flag_lambda or inp.flag_gradient:
        eris_four = max(virtual_core, amplitude_block, nocc * nocc * occ_block * occ_block, 2.0 * occ_block * occ_block * nvir * nvir)
        lambda_work = (prefetch_work + 6.0 * aux_block * ov + max(2.0 * eris_four + 10.0 * amplitude_block, 5.0 * occupied_amplitude + 8.0 * amplitude_block) + 8.0 * nactive * nactive) * elem
        # Beyond ground-state T2: L2, drhs2, rhs2 and L2_new coexist.
        lambda_arrays = 4.0 * ov2 * elem
        lambda_cpu_diis, lambda_gpu_diis, lam_other_gpu = diis_memory(n_dim)
        lam_cpu = host_base + ex_output + lambda_cpu_diis
        lam_gpu = device_base + lambda_work + lambda_gpu_diis if cuda else 0.0
        if use_cpu_t2 or not cuda:
            lam_cpu += lambda_arrays
        else:
            lam_gpu += lambda_arrays
        if not cuda:
            lam_cpu += device_base + lambda_work
        if diis_count and (cuda or diis_cuda):
            lam_cpu += 2.0 * n_dim * elem
        lam_compile = max(eris_four, 8.0 * amplitude_block, 3.0 * occupied_amplitude) * elem if compile_enabled else 0.0
        lam_gpu += lam_compile

    # ---- gradient ----
    grad_cpu = grad_gpu = grad_other_gpu = 0.0
    if inp.flag_gradient:
        density_block = max(virtual_core, amplitude_block, occupied_amplitude, occ_block * occ_block * nocc * nocc)
        # Some density intermediates span all orbitals even with host-resident amplitudes.
        density_arrays = 8.0 * ov2
        streamed_amplitudes = 2.0 * amplitude_block if cuda and use_cpu_t2 else 0.0
        density_work = (3.0 * naux * nmo * nmo + 12.0 * density_block + density_arrays
                        + streamed_amplitudes + prefetch_work + 6.0 * aux_block * nao * nao
                        + 12.0 * nmo * nmo) * elem
        metric_work = max(2.0 * naux * nmo * nmo, naux * (nmo * nmo + nao * nao)) * elem + 4.0 * naux * naux * elem2
        derivative_work = (naux * nao * nao + 6.0 * aux_block * nao * nao + 4.0 * naux * naux + 12.0 * nao * nao) * elem
        gradient_work = max(density_work, metric_work, derivative_work)
        gradient_cpu_diis, gradient_gpu_diis, grad_other_gpu = diis_memory(ov)
        grad_cpu = host_base + ex_output + gradient_cpu_diis
        grad_cpu += max(3.0 * naux * nao * nao + 4.0 * nao * nao, naux * naux) * elem_ref
        grad_gpu = device_base + gradient_work + gradient_gpu_diis if cuda else 0.0
        if use_cpu_t2 or not cuda:
            grad_cpu += ov2 * elem
        else:
            grad_gpu += ov2 * elem
        if not cuda:
            grad_cpu += device_base + gradient_work

    # ---- enabled stages ----
    stages = [('ground state', gs_cpu, gs_gpu, gs_other_gpu)]
    if inp.flag_ccsd_t:
        stages.append(('CCSD(T)', triples_cpu, triples_gpu, triples_other_gpu))
    if nroot:
        stages.append(('excited state', ex_cpu, ex_gpu, ex_other_gpu))
    if inp.flag_lambda or inp.flag_gradient:
        stages.append(('lambda multiplier', lam_cpu, lam_gpu, lam_other_gpu))
    if inp.flag_gradient:
        stages.append(('z-vector + gradient', grad_cpu, grad_gpu, grad_other_gpu))
    cpu_peak = max(row[1] for row in stages)
    gpu_peak = max(row[2] for row in stages)
    gb = 1.0e9

    # ---- memory estimate output ----
    print("\n === memory working-set estimate ===", flush = True)
    print(" GPU:", "Yes" if cuda else "No", flush = True)
    print(" dtype bytes: %d / %d, CPU offload: %s" % (elem, elem2, cuda and use_cpu_t2), flush = True)
    for name, cpu, gpu, other_gpu in stages:
        line = " %-23s GPU %6.2f GB   CPU %6.2f GB" % (name + ':', gpu / gb, cpu / gb)
        if separate_diis_gpu:
            line += "   DIIS GPU (%s) %6.2f GB" % (inp.diis_device, other_gpu / gb)
        print(line, flush = True)
    print(" (approximate live tensors; excludes CUDA context and allocator/backend caches)", flush = True)
    if cuda:
        free, total = torch.cuda.mem_get_info(inp.device)
        print("  (device total %.2f GB, currently free %.2f GB)" % (total / gb, free / gb), flush = True)
    if separate_diis_gpu:
        diis_free, diis_total = torch.cuda.mem_get_info(inp.diis_device)
        print("  (DIIS device total %.2f GB, currently free %.2f GB)" % (diis_total / gb, diis_free / gb), flush = True)
    print("", flush = True)
    return gpu_peak if cuda else cpu_peak

# =====
# Main
# =====

def solve_ccsd(inp):
    """
    Run the full CCSD calculation.
    inp (CCSDInput)->out (CCSDOutput).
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

    # ---- memory prediction before SCF ----
    try:
        mol_pred = gto.M(atom = inp.atom, basis = inp.basis, symmetry = inp.symmetry, unit = inp.unit, verbose = 0)
        aux_pred = df.addons.make_auxmol(mol_pred, auxbasis = inp.aux_basis)
        nao_p = mol_pred.nao_nr()
        naux_p = aux_pred.nao_nr()
        ncore_p = get_frozen_core_count(mol_pred) if inp.auto_frozen_core else 0
        nocc_p = mol_pred.nelectron // 2 - ncore_p
        nvir_p = nao_p - (mol_pred.nelectron // 2)
        estimate_memory_usage(inp, nao_p, naux_p, nao_p, nocc_p, nvir_p,
                              vir_block = inp.vir_block, occ_block = inp.occ_block,
                              aux_block = inp.aux_block)
        del mol_pred, aux_pred
    except Exception as e:
        print(" [memory prediction skipped: %s]" % e, flush = True)

    # ground-state energy
    out, state = solve_ground_state(inp)

    # excited-state energy
    if inp.nroot is not None and inp.nroot > 0 and (inp.singlet or inp.triplet):
        if inp.singlet:
            out = solve_singlet_excited_states(inp, out, state.copy())
        if inp.triplet:
            out = solve_triplet_excited_states(inp, out, state.copy())

    # ground-state Lagrangian multiplier
    if inp.flag_lambda or inp.flag_gradient:
        out, state = solve_ground_state_multiplier(inp, out, state)
    else:
        state.clear()

    # z-vector equation and the analytic gradient
    if inp.flag_gradient:
        out = solve_ground_state_grad(inp, out, state)
        state.clear()

    if inp.device.type == "cuda":
        torch.cuda.synchronize(inp.device)
        print("\n [CUDA] peak memory actually allocated during the run: %.3f GB (device total %.3f GB)" % (
            torch.cuda.max_memory_allocated(inp.device) / 1.0e9,
            torch.cuda.get_device_properties(inp.device).total_memory / 1.0e9), flush = True)
    print("\n total_elapsed_seconds: %.6f s" % (time.time() - t_start), flush = True)
    return out

# ---- build the input (from test.py) and run the calculation ----
inp = CCSDInput(**inp_kwargs)
out = solve_ccsd(inp)
