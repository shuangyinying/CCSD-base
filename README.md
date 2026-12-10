# CCSD-base

CCSD and THC-sRI-CCSD calculations.

## Install

Install the dependencies from the repository root. The water example has been tested with Python 3.11.

```sh
python -m pip install --only-binary=pyscf -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

## Run

Run the water example from the repository root.

```sh
python test.py water.xyz
```

To save standard output to a file, use shell redirection.

```sh
python test.py water.xyz > outputfile.out
```

The shell creates `outputfile.out` if needed and overwrites it if it already exists.

Replace [`water.xyz`](water.xyz) with your molecule's XYZ file. The file must contain one geometry in angstroms, with the atom count first, an optional comment line, and one `element x y z` row per atom. The comment line can be left blank or omitted entirely.

## Calculation settings

Set calculation parameters in [`test.py`](test.py). Use `sri = 0` for CCSD, `sri = 2` for THC-sRI-CCSD. Set `flag_gradient = True` to also calculate the analytic gradient.
