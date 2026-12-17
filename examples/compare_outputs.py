"""Compare the outputs of a run with the reference outputs of an example.

Run it from an example directory after the simulation:

    python ../compare_outputs.py

It compares pykmc.out, pykmc.events and pykmc.info with the files in
expected_outputs/. The two runs only match with the same seed and the same MPI
layout (number of ranks and n_sessions). Wall and CPU times are not compared.
"""

import argparse
import math
import os
import sys

import yaml

# pykmc.out column: (relative tolerance, absolute tolerance)
OUT_TOLERANCES = {
    "dT(s)": (1e-3, 0.0),
    "T(s)": (1e-3, 0.0),
    "E(eV)": (0.0, 1e-4),
    "Ea(eV)": (0.0, 1e-4),
    "Ref": (0.0, 0.0),
    "k_evt(ps-1)": (1e-3, 0.0),
    "k_tot(ps-1)": (1e-3, 0.0),
    "drmax(A)": (0.0, 0.02),
    "drtot(A)": (0.0, 0.05),
    "Nmoved": (0.0, 0.0),
}

# pykmc.events columns, in the order of the table, with their tolerances.
# None means the values must be identical.
EVENTS_COLUMNS = [
    ("Types", None),
    ("Central Atom", None),
    ("Ref Event", None),
    ("dE forward", (0.0, 1e-4)),
    ("dE backward", (0.0, 1e-4)),
    ("dE asym", (0.0, 1e-4)),
    ("k", (1e-3, 0.0)),
    ("dra_i", (0.0, 0.02)),
    ("dra_f", (0.0, 0.02)),
    ("Refined", None),
]


def several_runs(path: str, step: int) -> None:
    """Stop when a file holds the outputs of several runs."""
    sys.exit(
        "{} holds several runs (step {} appears twice). pyKMC appends to its "
        "output files: remove them and run the example again.".format(path, step)
    )


def close(a: float, b: float, rtol: float, atol: float) -> bool:
    """Return True if a and b are equal within the tolerances."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= atol + rtol * abs(b)


def read_out(path: str) -> dict[int, dict[str, float]]:
    """Return the steps of a pykmc.out file as {step: {column: value}}."""
    with open(path) as f:
        lines = f.readlines()
    columns = next(line for line in lines if line.startswith("Step")).split()
    steps = {}
    for line in lines:
        values = line.split()
        # skip comments, headers (written again at each restart) and step 0,
        # which only has the times
        if len(values) != len(columns) or not values[0].isdigit():
            continue
        row = dict(zip(columns, map(float, values), strict=True))
        step = int(row["Step"])
        if step in steps:
            several_runs(path, step)
        steps[step] = row
    return steps


def read_events(path: str) -> dict[tuple[int, str], tuple[str, list[list[str]]]]:
    """Return the tables of a pykmc.events file.

    The result is {(step, table title): (selected event, rows)}, where each row
    is the list of values of an event.
    """
    tables = {}
    step, key = None, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#Step:"):
                step = int(line.split(":")[1])
            elif line.startswith("=========="):
                # ========== Applicable Events (Selected=11) ==========
                title, selected = line.strip("= ").rstrip(")").split(" (Selected=")
                key = (step, title)
                if key in tables:
                    several_runs(path, step)
                tables[key] = (selected, [])
            elif key is not None and line[:1].isdigit():
                # drop the row index of the table
                tables[key][1].append(line.split()[1:])
    return tables


def read_info(path: str) -> dict[int, dict]:
    """Return the documents of a pykmc.info file as {step: document}."""
    with open(path) as f:
        chunks = f.read().split("\n---\n")
    steps = {}
    for chunk in chunks:
        document = yaml.safe_load(chunk.strip("-\n"))
        if not isinstance(document, dict):
            continue
        if document["step"] in steps:
            several_runs(path, document["step"])
        steps[document["step"]] = document
    return steps


def compare_out(run: str, reference: str) -> list[str]:
    """Compare two pykmc.out files."""
    a, b = read_out(run), read_out(reference)
    errors = []
    if sorted(a) != sorted(b):
        errors.append("steps differ: {} in run, {} in reference".format(len(a), len(b)))
    for step in sorted(set(a) & set(b)):
        for column, (rtol, atol) in OUT_TOLERANCES.items():
            if not close(a[step][column], b[step][column], rtol, atol):
                errors.append(
                    "step {}: {} = {} (reference {})".format(
                        step, column, a[step][column], b[step][column]
                    )
                )
    return errors


def compare_events(run: str, reference: str) -> list[str]:
    """Compare two pykmc.events files."""
    a, b = read_events(run), read_events(reference)
    errors = []
    if sorted(a) != sorted(b):
        errors.append(
            "tables differ: {} in run, {} in reference".format(len(a), len(b))
        )
    for key in sorted(set(a) & set(b)):
        step, title = key
        (selected_a, rows_a), (selected_b, rows_b) = a[key], b[key]
        if selected_a != selected_b:
            errors.append(
                "step {}, {}: selected event {} (reference {})".format(
                    step, title, selected_a, selected_b
                )
            )
        if len(rows_a) != len(rows_b):
            errors.append(
                "step {}, {}: {} events (reference {})".format(
                    step, title, len(rows_a), len(rows_b)
                )
            )
            continue
        for i, (row_a, row_b) in enumerate(zip(rows_a, rows_b, strict=True)):
            for (column, tol), va, vb in zip(EVENTS_COLUMNS, row_a, row_b, strict=True):
                same = va == vb if tol is None else close(float(va), float(vb), *tol)
                if not same:
                    errors.append(
                        "step {}, {}, event {}: {} = {} (reference {})".format(
                            step, title, i, column, va, vb
                        )
                    )
    return errors


def compare_info(run: str, reference: str) -> list[str]:
    """Compare two pykmc.info files."""
    a, b = read_info(run), read_info(reference)
    errors = []
    if sorted(a) != sorted(b):
        errors.append("steps differ: {} in run, {} in reference".format(len(a), len(b)))
    for step in sorted(set(a) & set(b)):
        if a[step] != b[step]:
            errors.append("step {}: statistics differ".format(step))
    return errors


def main() -> None:
    """Compare the run with the reference and exit with 1 if they differ."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", default=".", help="directory of the run")
    parser.add_argument(
        "reference",
        nargs="?",
        default="expected_outputs",
        help="directory of the reference outputs",
    )
    args = parser.parse_args()

    failed = False
    for name, compare in [
        ("pykmc.out", compare_out),
        ("pykmc.events", compare_events),
        ("pykmc.info", compare_info),
    ]:
        errors = compare(
            os.path.join(args.run, name), os.path.join(args.reference, name)
        )
        if errors:
            failed = True
            print("{}: differs from the reference".format(name))
            for error in errors:
                print("  " + error)
        else:
            print("{}: OK".format(name))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
