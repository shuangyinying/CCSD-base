import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from secrets import token_urlsafe
from subprocess import PIPE, Popen
from time import monotonic

from ase.data import chemical_symbols
from ase.data.colors import jmol_colors
from ase.io import write

from draw_ase import _report_geometry


def _preview_html(atoms):
    from py3Dmol import view

    with StringIO() as geometry:
        write(geometry, atoms, format = "xyz")
        xyz = geometry.getvalue()

    viewer = view(width = "100%", height = "100%")
    viewer.addModel(xyz, "xyz")
    viewer.setBackgroundColor("#eef2f7")
    viewer.setViewStyle({"style": "ambientOcclusion", "strength": 0.65, "radius": 2})
    legend = []
    for number in sorted(set(atoms.numbers)):
        symbol = chemical_symbols[number]
        color = "#{:02X}{:02X}{:02X}".format(*(int(channel * 255) for channel in jmol_colors[number])) if number < len(jmol_colors) else "#555555"
        viewer.setStyle({"elem": symbol}, {"sphere": {"scale": 0.27, "color": color}, "stick": {"radius": 0.13, "color": color}})
        legend.append(f'<li><span class="swatch" style="background:{color}" aria-hidden="true"></span>{symbol}</li>')
    viewer.rotate(20, "x")
    viewer.rotate(-25, "y")
    viewer.zoomTo()
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Molecule | {atoms.get_chemical_formula()}</title>
<style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: #243047; font: 15px system-ui, sans-serif; }}
    main {{ display: grid; grid-template-columns: minmax(0, 1fr) 112px; height: 100vh; }}
    #molecule {{ min-width: 0; min-height: 0; background: #eef2f7; overflow: hidden; }}
    aside {{ background: #fff; border-left: 1px solid #dce3eb; padding: 20px 13px; overflow-y: auto; }}
    h1 {{ margin: 0 0 12px; font-size: 14px; font-weight: 650; }}
    ul {{ display: grid; gap: 10px; list-style: none; padding: 0; margin: 0; }}
    li {{ display: flex; align-items: center; gap: 8px; }}
    .swatch {{ width: 13px; height: 13px; border: 1px solid #647286; border-radius: 50%; flex-shrink: 0; }}
</style>
</head>
<body>
<main>
    <section id="molecule" aria-label="Interactive molecule">{viewer.write_html()}</section>
    <aside aria-label="Element legend"><h1>Elements</h1><ul>{"".join(legend)}</ul></aside>
</main>
</body>
</html>
""".encode("utf-8")


def _open_preview(page):
    route = "/" + token_urlsafe(18)
    served = False

    class PreviewHandler(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            nonlocal served
            if self.path != route:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            served = True

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), PreviewHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}{route}"
        if not webbrowser.open_new(url):
            print(f"Open the molecule preview in a browser: {url}", file = sys.stderr, flush = True)
        deadline = monotonic() + 30
        while not served:
            server.timeout = deadline - monotonic()
            if server.timeout <= 0:
                print("Molecule preview timed out while waiting for the browser.", file = sys.stderr, flush = True)
                break
            server.handle_request()


def draw_molecule(atom, *, flag_plot_atom = True, flag_lookup_pubchem = False):
    """Report molecular information and optionally open a py3Dmol preview."""
    atoms = _report_geometry(atom, flag_lookup_pubchem)
    if not flag_plot_atom:
        return
    real_atoms = atoms[atoms.numbers != 0]
    if not len(real_atoms):
        return

    page = _preview_html(real_atoms)
    preview = Popen([sys.executable, str(Path(__file__).resolve()), "--preview"], stdin = PIPE)
    with preview.stdin as stream:
        stream.write(page)


if __name__ == "__main__":
    if sys.argv[1:] != ["--preview"]:
        raise SystemExit("Import draw_molecule() to preview a molecule.")
    try:
        _open_preview(sys.stdin.buffer.read())
    except OSError as error:
        raise SystemExit(f"Could not open the py3Dmol preview: {error}") from None
