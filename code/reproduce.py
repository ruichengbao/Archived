"""Generate the numerical figures of arXiv:2607.20420v2 from scratch.

Run from the repository root with Python 3.12. All child processes use the
current interpreter. The short run writes to a separate preview directory.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCES = {
    "2": "fig1_protocols.pdf",
    "3": "fig4_work_landscape.pdf",
    "4": "fig3_regularization.pdf",
    "5": "triad/fig5_counting_trap.pdf",
    "S1": "figS_coupling_signs.pdf",
    "S2": "figS_AB_conjugate_scaling.pdf",
    "S3": "figS10_power_regularizations.pdf",
    "S4": "figS_counting.pdf",
    "S5": "figS_motor.pdf",
    "S6": "figS_staircase.pdf",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true",
                        help="Figs. 2, 3, S1, S2 and coarse versions of 5 and S3")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse matching, completed Fig. 5 scans if available")
    args = parser.parse_args()
    directory = Path.cwd() / ("preview" if args.preview else "results")
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    env["MPLBACKEND"] = "Agg"

    def run(script, *options):
        print("Running", script, *options, flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / script), *options],
                       cwd=directory, env=env, check=True)

    run("figures.py", *(["--only", "2", "S1"] if args.preview else []))
    run("landscape.py")
    run("power.py", *(["--quick"] if args.preview else []))
    triad = ["--outdir", "revised_figures/triad", "--no-show"]
    if args.reuse:
        triad.append("--reuse")
    if args.preview:
        triad.extend(["--quick", "--stop", "13"])
    run("fig5_trap_mean_colab.py", *triad)

    output = directory / "figures"
    output.mkdir(exist_ok=True)
    labels = ["2", "3", "5", "S1", "S2", "S3"] if args.preview else list(SOURCES)
    for label in labels:
        filename = SOURCES[label]
        if args.preview and label == "S3":
            filename = filename.replace(".pdf", "_quick.pdf")
        source = directory / "revised_figures" / filename
        if not source.read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Invalid figure output {source}")
        shutil.copyfile(source, output / f"Fig{label}.pdf")
    print(f"Wrote {len(labels)} figure PDFs to {output}")


if __name__ == "__main__":
    main()
