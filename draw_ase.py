import sys
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path
from subprocess import PIPE, Popen

from ase import Atoms
from ase.io import read, write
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


def _show_ase_molecule(atoms):
    import tkinter as tk

    from ase.data import chemical_symbols
    from ase.gui.gui import GUI

    class LegendGUI(GUI):
        def __init__(self):
            self._legend = None
            self._legend_entries = ()
            super().__init__([atoms], rotations = "20x,-25y", show_bonds = True)
            self._legend = tk.Frame(self.window.win, padx = 10, pady = 10)
            self._update_legend()

        def draw(self, status = True):
            super().draw(status)
            if self._legend is not None:
                self._update_legend()

        def _update_legend(self):
            entries = ()
            if self.colormode == "jmol":
                entries = tuple(sorted(dict(zip(self.atoms.numbers, self.get_colors())).items()))
            if entries == self._legend_entries:
                return
            self._legend_entries = entries
            for widget in self._legend.winfo_children():
                widget.destroy()
            if not entries:
                self._legend.pack_forget()
                return
            tk.Label(self._legend, text = "Elements").pack(anchor = tk.W, pady = (0, 5))
            for number, color in entries:
                row = tk.Frame(self._legend)
                row.pack(anchor = tk.W, pady = 1)
                marker = tk.Canvas(row, width = 14, height = 14, highlightthickness = 0)
                marker.create_oval(2, 2, 12, 12, fill = color, outline = "#555555")
                marker.pack(side = tk.LEFT, padx = (0, 4))
                tk.Label(row, text = chemical_symbols[number]).pack(side = tk.LEFT)
            self._legend.pack(side = tk.RIGHT, before = self.window.canvas, fill = tk.Y)

    LegendGUI().run()


def _report_geometry(atom, flag_lookup_pubchem):
    rows = [line.split() for line in atom.splitlines() if line.strip()]
    numbers = [atomic_number(symbol) for symbol, _, _, _ in rows]
    positions = [[float(x), float(y), float(z)] for _, x, y, z in rows]
    atoms = Atoms(numbers = numbers, positions = positions)
    real_atoms = atoms[atoms.numbers != 0]
    print(f" Molecule name: {_identify_molecule(real_atoms, flag_lookup_pubchem)}", flush = True)
    print(f" Molecular formula: {real_atoms.get_chemical_formula()}", flush = True)
    print(f" Total electrons: {int(real_atoms.numbers.sum())}\n", flush = True)

    return atoms


def draw_molecule(atom, *, flag_plot_atom = True, flag_lookup_pubchem = False):
    """Report a neutral geometry in Angstrom and optionally open an ASE window."""
    atoms = _report_geometry(atom, flag_lookup_pubchem)
    if not flag_plot_atom:
        return

    with BytesIO() as geometry:
        write(geometry, atoms, format = "traj")
        atom_viewer = Popen([sys.executable, str(Path(__file__).resolve()), "--ase-viewer"], stdin = PIPE)
        with atom_viewer.stdin as viewer_input:
            viewer_input.write(geometry.getbuffer())

    # image_path = Path(__file__).with_name("atom.png")
    # write(image_path, atoms, rotation = "25x, 20y, 0z")


if __name__ == "__main__":
    if sys.argv[1:] != ["--ase-viewer"]:
        raise SystemExit("Import draw_molecule() to preview a molecule.")
    _show_ase_molecule(read(BytesIO(sys.stdin.buffer.read()), format = "traj"))
