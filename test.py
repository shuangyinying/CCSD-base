import torch
import geo, geo_h2o # geometry
from draw_py3 import draw_molecule # molecule draw
#from draw_ase import draw_molecule

# ---- molecular geometry ----
# input the geometry, here use water as example
atom = \
"""
O     0.000000     0.000000     0.000000
H    -0.623370    -0.719980    -0.273990
H    -0.417950     0.335830     0.839320
"""
# or use the geo/geo_h2o module to generate some examples
#atom, _ = geo_h2o.geo_water(3) # input 'nwater'
#atom, molecular = geo.geo(105)

# --- molecular information and optional drawing ---
flag_plot_atom = True
flag_lookup_pubchem = True # Look up unrecognized names online.
draw_molecule(atom, flag_plot_atom = flag_plot_atom, flag_lookup_pubchem = flag_lookup_pubchem)

# ---- which method to run ----
sri = 0                    # default '2': 0 - CCSD, 1 - THC-CCSD, 2 - THC-sRI-CCSD

# ---- energy or gradient to calculate ----
flag_gradient = False      # calculate energy or gradient, default 'false' to calculate energy only

# ---- test-system parameters (modify these for different systems) ----
basis = 'cc-pvdz'          # basis, default 'cc-pvdz'
aux_basis = 'cc-pvdz-ri'   # auxiliary basis, default 'cc-pvdz-ri'
maxiter = 50               # maximum number of iterations, default '50'
e_convergence = 1.0e-5     # energy convergence threshold, default '1.0e-5'
r_convergence = 1.0e-5     # residual convergence threshold, default '1.0e-5'
dtype2 = torch.float32     # data type, default 'torch.float32'
ntheta = 10000             # sRI samplings, default '10000'
seed_index = 0             # sRI seed index, default '0'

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
