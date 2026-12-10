from argparse import ArgumentParser
from pathlib import Path

import torch
from pyscf import gto

# ---- molecular geometry ----
parser = ArgumentParser()
parser.add_argument("xyz", type = Path, help = "XYZ file containing one geometry in angstrom")
xyz_path = parser.parse_args().xyz
try:
    xyz_lines = xyz_path.read_text(encoding = "utf-8").strip().splitlines()
    if not xyz_lines:
        raise ValueError("expected atom rows")
    atom_lines = xyz_lines
    if len(xyz_lines[0].split()) == 1:
        atom_count = int(xyz_lines[0])
        if atom_count < 1:
            raise ValueError("atom count must be positive")
        atom_lines = xyz_lines[1:]
        if len(atom_lines) == atom_count + 1:
            atom_lines = atom_lines[1:]
        if len(atom_lines) != atom_count:
            raise ValueError(f"expected {atom_count} atom rows with an optional comment line")
    if any(len(line.split()) != 4 for line in atom_lines):
        raise ValueError("expected atom rows in 'element x y z' format")
    atom = "\n".join(atom_lines)
except (OSError, ValueError) as error:
    parser.error(f"{xyz_path}: {error}")

# ---- which method to run ----
sri = 0                    # default '2': 0 - CCSD, 2 - THC-sRI-CCSD

# ---- energy or gradient to calculate ----
flag_gradient = True       # calculate energy or gradient, default 'false' to calculate energy only

# ---- test-system parameters (modify these for different systems) ----
basis = 'cc-pvdz'          # basis, default 'cc-pvdz'
aux_basis = 'cc-pvdz-ri'   # auxiliary basis, default 'cc-pvdz-ri'
maxiter = 50               # maximum number of iterations, default '50'
e_convergence = 1.0e-5     # energy convergence threshold, default '1.0e-5'
r_convergence = 1.0e-5     # residual convergence threshold, default '1.0e-5'
dtype2 = torch.float32     # data type, default 'torch.float32'

# for THC-sRI-CCSD only
ntheta = 10000             # sRI samplings, default '10000'
seed_index = 0             # sRI seed index, default '0'

# ---- molecular basis and size ----
mol = gto.M(atom = atom, basis = basis, verbose = 0)
print(f" System size ({basis}): {mol.nelectron} electrons, {mol.nao_nr()} AO basis functions", flush = True)
del mol

# ---- common input parameters ----
inp_kwargs = dict(
    atom = atom,
    basis = basis,
    flag_gradient = flag_gradient,
    aux_basis = aux_basis,
    auto_frozen_core = False,
    maxiter = maxiter,
    e_convergence = e_convergence,
    r_convergence = r_convergence,
    flag_diis = True,
    dtype2 = dtype2,
)

# ---- method-specific parameters and dispatch ----
method_kwargs = {
    0: dict(
    ),
    1: dict(
    ),
    2: dict(
        ntheta = ntheta,
        seed_index = seed_index,
    ),
}

if sri == 0:
    script = "CCSD.py"
elif sri == 1:
    script = "THC-CCSD.py"
elif sri == 2:
    script = "THC-sRI-CCSD.py"

inp_kwargs.update(method_kwargs[sri])
exec(open(script).read(), globals())
