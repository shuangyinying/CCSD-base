import sys
from collections import Counter
from io import BytesIO, StringIO
from subprocess import PIPE, Popen

from ase import Atoms
from ase.io import write
from pyscf.data.elements import charge as atomic_number


_COMMON_NAMES = {
    "[H][H]": "Hydrogen",
    "[He]": "Helium",
    "[Be]": "Beryllium",
    "[Ne]": "Neon",
    "[Ar]": "Argon",
    "N#N": "Nitrogen",
    "O=O": "Oxygen",
    "O": "Water",
    "N": "Ammonia",
    "F": "Hydrogen fluoride",
    "O=C=O": "Carbon dioxide",
    "[C-]#[O+]": "Carbon monoxide",
    "C#N": "Hydrogen cyanide",
    "C": "Methane",
    "CC": "Ethane",
    "CCC": "Propane",
    "CCCC": "Butane",
    "C=C": "Ethene",
    "C#C": "Ethyne",
    "CO": "Methanol",
    "CCO": "Ethanol",
    "COC": "Dimethyl ether",
    "C=O": "Formaldehyde",
    "CC(C)=O": "Acetone",
    "C1=CCC=C1": "Cyclopentadiene",
    "c1ccccc1": "Benzene",
    "c1ccc2ccccc2c1": "Naphthalene",
    "c1ccncc1": "Pyridine",
}


def _lookup_pubchem_name(inchikey):
    from json import load
    from urllib.request import urlopen

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{inchikey}/property/Title,IUPACName/JSON"
    try:
        with urlopen(url, timeout = 3) as response:
            properties = load(response)["PropertyTable"]["Properties"][0]
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return properties.get("Title") or properties.get("IUPACName")


def _identify_molecule(atoms, lookup_online = False):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
    except ImportError:
        return "Unresolved (RDKit unavailable)"

    with StringIO() as geometry:
        write(geometry, atoms, format = "xyz")
        molecule = Chem.MolFromXYZBlock(geometry.getvalue())
    if molecule is None:
        return "Unresolved (XYZ parsing failed)"
    try:
        rdDetermineBonds.DetermineBonds(molecule, charge = 0)
        fragments = Counter(Chem.MolToSmiles(Chem.RemoveHs(molecule)).split("."))
    except (ValueError, RuntimeError):
        return "Unresolved (bond assignment failed)"

    if len(fragments) == 1 and fragments["O"] > 1:
        return f"Water cluster ({fragments['O']} H2O)"
    names = []
    for smiles, count in fragments.items():
        name = _COMMON_NAMES.get(smiles)
        if name is None and lookup_online:
            inchikey = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
            if inchikey:
                name = _lookup_pubchem_name(inchikey)
        name = name or f"SMILES={smiles}"
        names.append(f"{count} x {name}" if count > 1 else name)
    return " + ".join(names)


def draw_molecule(atom, *, flag_plot_atom = True, flag_lookup_pubchem = False):
    """Report a neutral geometry in Angstrom and optionally open an ASE window."""
    rows = [line.split() for line in atom.splitlines() if line.strip()]
    numbers = [atomic_number(symbol) for symbol, _, _, _ in rows]
    positions = [[float(x), float(y), float(z)] for _, x, y, z in rows]
    atoms = Atoms(numbers = numbers, positions = positions)
    real_atoms = atoms[atoms.numbers != 0]
    print(f" Molecule name: {_identify_molecule(real_atoms, flag_lookup_pubchem)}", flush = True)
    print(f" Molecular formula: {real_atoms.get_chemical_formula()}", flush = True)
    print(f" Total electrons: {int(real_atoms.numbers.sum())}", flush = True)

    if not flag_plot_atom:
        return

    with BytesIO() as geometry:
        write(geometry, atoms, format = "traj")
        atom_viewer = Popen([sys.executable, "-m", "ase", "gui", "--bonds", "--rotations", "20x,-25y", "-"], stdin = PIPE)
        with atom_viewer.stdin as viewer_input:
            viewer_input.write(geometry.getbuffer())

    # from pathlib import Path
    # image_path = Path(__file__).with_name("atom.png")
    # write(image_path, atoms, rotation = "25x, 20y, 0z")
