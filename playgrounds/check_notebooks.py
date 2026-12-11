"""Execute the starter notebooks using the current Python environment."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
import nbformat

from vericlaim.settings import PROJECT_ROOT

KERNEL_NAME = "vericlaim-playground"


def _execute_notebook(path: Path, kernel_directory: Path, save_outputs: bool) -> None:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    kernel_specs = KernelSpecManager(
        kernel_dirs=[str(kernel_directory)], ensure_native_kernel=False
    )
    kernel = KernelManager(kernel_name=KERNEL_NAME, kernel_spec_manager=kernel_specs)
    client = NotebookClient(
        notebook,
        km=kernel,
        timeout=120,
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute(cleanup_kc=True)
    if save_outputs:
        nbformat.write(notebook, path)
    print(f"Passed: {path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-outputs",
        action="store_true",
        help="Save successful execution outputs in the notebooks.",
    )
    args = parser.parse_args()

    # A temporary spec avoids changing the user's installed Jupyter kernels.
    with TemporaryDirectory(prefix="vericlaim-notebooks-") as directory:
        kernel_directory = Path(directory)
        spec_directory = kernel_directory / KERNEL_NAME
        spec_directory.mkdir()
        specification = {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "VeriClaim playground check",
            "language": "python",
        }
        (spec_directory / "kernel.json").write_text(
            json.dumps(specification), encoding="utf-8"
        )

        for path in sorted((PROJECT_ROOT / "playgrounds").glob("*.ipynb")):
            _execute_notebook(path, kernel_directory, args.save_outputs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
