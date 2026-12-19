"""Check analytic landmarks and the output of a full v2 reproduction run."""
from pathlib import Path
import csv
import json
from math import atan, isclose, isfinite, pi
import sys

from figures import Tc, T_one_to_two, W_unreg
from reproduce import SOURCES


def require(test, name):
    if not test:
        raise ValueError(name)


def close(x, expected, tolerance, name):
    require(isclose(float(x), expected, rel_tol=0, abs_tol=tolerance),
            f"{name}: got {x}, expected {expected} within {tolerance}")


def main(root):
    base = root / "revised_figures"
    for label in SOURCES:
        path = root / "figures" / f"Fig{label}.pdf"
        with path.open("rb") as stream:
            require(stream.read(5) == b"%PDF-", f"Unexpected PDF header at {path}")
    close(W_unreg(0, 3, 4, 1, 0), 1/3, 1e-12, "reciprocal work")
    close(W_unreg(.6, 3, 4, 1, 0), .108675, 1e-6, "nonreciprocal work")
    close(Tc(1, 3), 4.2013982331, 1e-9, "first conjugate time")
    close(T_one_to_two(1, 3), 6.250162, 1e-6, "one- to two-wall transition")

    data = base / "data"
    with (data / "work_landscape.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 170*180, "work grid size")
    for row in rows[::127]:
        if row["stable"] == "True":
            expected = W_unreg(float(row["alpha"]), 3, float(row["T"]), 1, 0)
            close(row["W_star"], expected, 1e-6 * max(1, abs(expected)),
                  "work from the shooting coefficients vs. closed form")
    with (data / "conjugate_scaling.csv").open() as f:
        row = list(csv.DictReader(f))[-1]
    for label, residue in [("A", .635488), ("B", .481293)]:
        close(abs(float(row["residue_" + label])), residue, 1e-6, label)
        close(row["scaled_abs_" + label], residue, 1e-4, "scaled " + label)

    power = json.loads((data / "power_regularizations_summary.json").read_text())
    require(power["intervals"] == 96, "power mesh")
    require(power["penalty_beta2_max_signed_power"] < 0, "physical penalty")
    require(power["penalty_beta06_max_signed_power"] > 0, "underweighted penalty")
    require(power["max_finite_range_kkt"] < 1e-4, "finite-range stationarity")
    triad = base / "triad"
    crossings = json.loads((triad / "fig5_kinks.json").read_text())
    require(not crossings["quick"], "expected full Fig. 5 scan")
    for system in ("trap", "mean"):
        with (triad / (system + "_curve.csv")).open() as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == 169, system + " time grid size")
        for i, row in enumerate(rows):
            close(row["T"], 3 + .25*i, 1e-10, "time grid")
            require(all(isfinite(float(row[x])) for x in ("W", "slope", "winding_pi")),
                    system + " finite outputs")
            require(float(row["W"]) <= 1e-7, system + " idle protocol comparison")
        events = crossings[system + "_kinks"]
        close(events[0]["T"], 2*(pi-atan(1/3)), 1e-8, system + " onset")
        require(len(events) > 1 and all(a["T"] < b["T"] for a, b in zip(events, events[1:])),
                system + " ordering of crossings")
        print(system, "transition times including onset", [round(e["T"], 5) for e in events])
    for message in crossings["refinement_notes"]:
        print("Review refinement", message)
    print("Checked ten PDFs, dimer work, critical times, residues, powers and both triad scans.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
