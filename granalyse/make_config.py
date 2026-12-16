"""
Config-file generator: `granalyse make-config`.

Builds a human-readable YAML config either from a complete CSV/TSV star table,
or from a directory of PDS files with the stellar parameters left to fill in.
"""

import csv
import io
import os
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Name extraction
# ---------------------------------------------------------------------------

def _extract_name(filename: str) -> str:
    """Extract a star identifier from a PDS filename."""
    base = os.path.basename(filename)
    if "KIC" in base:
        return base.split("_")[0].split("KIC")[1]
    if "kplr" in base:
        return base.split("_")[0].split("r")[1].lstrip("0")
    if "_" in base:
        return base.split("_")[0]
    return base.split(".")[0]


# ---------------------------------------------------------------------------
# PDS file detection
# ---------------------------------------------------------------------------

def _is_spectrum(path: str) -> bool:
    """True when the first non-comment line holds two numbers (frequency, power)."""
    try:
        # Bounded reads: a binary file (e.g. FITS) may have no line breaks
        with open(path, encoding="utf-8", errors="replace") as f:
            for _ in range(1000):
                line = f.readline(4096)
                if not line:
                    return False
                fields = line.split("#", 1)[0].split()
                if not fields:
                    continue
                if len(fields) < 2:
                    return False
                float(fields[0]), float(fields[1])
                return True
    except (OSError, ValueError):
        return False
    return False


def find_spectra(pds_dir: str) -> list[str]:
    """List the two-column ASCII spectra in pds_dir (not recursive), sorted by name."""
    if not os.path.isdir(pds_dir):
        raise ValueError(f"PDS directory '{pds_dir}' does not exist.")
    spectra, skipped = [], []
    for name in sorted(os.listdir(pds_dir)):
        path = os.path.join(pds_dir, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        (spectra if _is_spectrum(path) else skipped).append(path)
    if skipped:
        print(f"[make-config] Skipped {len(skipped)} file(s) in '{pds_dir}' that are not "
              f"two-column spectra: {_preview(os.path.basename(f) for f in skipped)}",
              file=sys.stderr)
    return spectra


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

_MAX_LISTED = 5   # per-star messages beyond this are summarised as a count


def _preview(items) -> str:
    """First _MAX_LISTED items, comma-separated, then a count of the rest."""
    items = list(items)
    shown = ", ".join(items[:_MAX_LISTED])
    rest = len(items) - _MAX_LISTED
    return f"{shown} … and {rest} more" if rest > 0 else shown


# ---------------------------------------------------------------------------
# CSV reading
# ---------------------------------------------------------------------------

# Columns the code knows how to use; everything else is ignored.
_KNOWN_COLS = {
    "name", "pds_file", "numax", "logg", "teff", "teff_err",
    "feh", "feh_err", "mission", "kind", "nyquist",
}
_FLOAT_COLS = {"numax", "logg", "teff", "teff_err", "feh", "feh_err", "nyquist"}


def _read_csv(path: str) -> tuple[set[str], list[dict]]:
    """Read a CSV or TSV, sniffing the delimiter.  Returns (header columns, row dicts)."""
    with open(path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel          # fall back to comma
        reader = csv.DictReader(f, dialect=dialect)
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV '{path}' contains no data rows.")

    # Warn about unknown columns
    header_cols = set(rows[0].keys())
    unknown = header_cols - _KNOWN_COLS
    if unknown:
        print(f"[make-config] Notice: ignoring unrecognised CSV columns: "
              f"{', '.join(sorted(unknown))}", file=sys.stderr)

    # Coerce types
    result = []
    for row in rows:
        cleaned: dict[str, Any] = {}
        for col in _KNOWN_COLS:
            val = row.get(col, "").strip()
            if val == "" or val.lower() in ("", "none", "null", "na", "n/a"):
                cleaned[col] = None
            elif col in _FLOAT_COLS:
                try:
                    cleaned[col] = float(val)
                except ValueError:
                    raise ValueError(
                        f"CSV column '{col}' has non-numeric value '{val}'."
                    )
            else:
                cleaned[col] = val
        result.append(cleaned)
    return header_cols, result


# ---------------------------------------------------------------------------
# Star record assembly
# ---------------------------------------------------------------------------

def _is_complete(star: dict, radius_inference: bool) -> tuple[bool, list[str]]:
    """Return (complete, list_of_missing_fields)."""
    missing = []

    if not star.get("pds_file"):
        missing.append("pds_file")

    has_numax = star.get("numax") is not None
    has_logg  = star.get("logg") is not None
    has_teff  = star.get("teff") is not None
    if not has_numax and not (has_logg and has_teff):
        if not has_numax:
            missing.append("numax")
        if not has_logg:
            missing.append("logg")
        if not has_teff:
            missing.append("teff")

    if radius_inference:
        if not has_teff and "teff" not in missing:
            missing.append("teff")
        if star.get("teff_err") is None:
            missing.append("teff_err")

    return len(missing) == 0, missing


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------

def _yaml_val(v: Any) -> str:
    """Format a scalar value for YAML output."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        # Avoid scientific notation for typical stellar values
        return f"{v:g}"
    return str(v)


def _star_block(star: dict, missing: list[str], placeholder_comment: bool) -> str:
    """Render one star entry as a YAML block string."""
    lines = []

    def line(key: str, value: Any, comment: str = "") -> None:
        val_str = _yaml_val(value)
        suffix = f"  # {comment}" if comment else ""
        lines.append(f"    {key}: {val_str}{suffix}")

    def placeholder(key: str, comment: str = "FILL IN") -> None:
        lines.append(f"    {key}: null  # {comment}")

    # Quote name if it looks numeric so YAML doesn't parse it as an integer.
    name_val = star["name"]
    try:
        float(name_val)  # catches '11111', '8006161', etc.
        name_repr = f'"{name_val}"'
    except (ValueError, TypeError):
        name_repr = name_val
    lines.append(f"  - name: {name_repr}")

    # pds_file
    if star.get("pds_file"):
        line("pds_file", star["pds_file"])
    else:
        placeholder("pds_file", "path to the power spectrum ASCII file")

    # mission / kind
    if star.get("mission"):
        line("mission", star["mission"])
    if star.get("kind") and star["kind"] != "star":
        line("kind", star["kind"])

    # numax vs logg/teff
    if star.get("numax") is not None:
        line("numax", star["numax"], "muHz")
    elif "numax" in missing:
        placeholder("numax", "muHz — or delete and supply logg + teff instead")

    if star.get("logg") is not None:
        line("logg", star["logg"])
    if star.get("teff") is not None:
        line("teff", star["teff"], "K")
    elif "teff" in missing:
        placeholder("teff", "K")

    if star.get("teff_err") is not None:
        line("teff_err", star["teff_err"], "K")
    elif "teff_err" in missing:
        placeholder("teff_err", "K")

    if star.get("feh") is not None:
        line("feh", star["feh"])
    if star.get("feh_err") is not None:
        line("feh_err", star["feh_err"])

    if star.get("nyquist") is not None:
        line("nyquist", star["nyquist"], "muHz")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def _check_table(path: str, header: set[str], rows: list[dict],
                 radius_inference: bool) -> None:
    """Raise unless the table has every required column and no blank required cell."""
    absent = [c for c in ("name", "pds_file") if c not in header]
    if "numax" not in header and not {"logg", "teff"} <= header:
        absent.append("numax (or logg + teff)")
    if radius_inference:
        absent += [c for c in ("teff", "teff_err") if c not in header and c not in absent]
    if absent:
        hint = (" (teff and teff_err are needed for radius inference; "
                "--no-radius-inference drops them)") if radius_inference else ""
        raise ValueError(f"Star table '{path}' lacks required column(s): "
                         f"{', '.join(absent)}{hint}.")

    problems = []
    for i, row in enumerate(rows, start=1):
        _, missing = _is_complete(row, radius_inference)
        if "numax" in missing:
            missing = [m for m in missing if m not in ("numax", "logg")]
            missing.insert(0 if "pds_file" not in missing else 1, "numax (or logg + teff)")
        if not row.get("name"):
            missing.insert(0, "name")
        if missing:
            label = f"row {i}" + (f" ({row['name']})" if row.get("name") else "")
            problems.append(f"{label}: {', '.join(missing)}")
    if problems:
        listed = "\n  ".join(problems[:_MAX_LISTED])
        if len(problems) > _MAX_LISTED:
            listed += f"\n  … and {len(problems) - _MAX_LISTED} more"
        raise ValueError(f"Star table '{path}' has blank required fields in "
                         f"{len(problems)} of {len(rows)} rows:\n  {listed}")

    # The name sets the result directory, so a repeated name would overwrite results.
    by_name: dict[str, list[int]] = {}
    for i, row in enumerate(rows, start=1):
        by_name.setdefault(row["name"], []).append(i)
    repeated = [
        f"{name}: rows " + ", ".join(f"{i} ({os.path.basename(rows[i - 1]['pds_file'])})"
                                    for i in idx)
        for name, idx in by_name.items() if len(idx) > 1
    ]
    if repeated:
        listed = "\n  ".join(repeated[:_MAX_LISTED])
        if len(repeated) > _MAX_LISTED:
            listed += f"\n  … and {len(repeated) - _MAX_LISTED} more"
        raise ValueError(f"Star table '{path}' repeats {len(repeated)} star name(s); "
                         f"give each star a unique name:\n  {listed}")


def stars_from_table(path: str, mission: str = "Kepler",
                     radius_inference: bool = True) -> list[dict]:
    """Star records from a complete CSV/TSV table; raises if anything required is missing."""
    header, rows = _read_csv(path)
    _check_table(path, header, rows, radius_inference)
    not_found = [r["name"] for r in rows if not os.path.isfile(r["pds_file"])]
    if not_found:
        print(f"[make-config] Warning: {len(not_found)} spectra not found from the current "
              f"folder: {_preview(not_found)}", file=sys.stderr)
    for row in rows:
        row["mission"] = row["mission"] or mission
    return rows


def stars_from_pds_dir(pds_dir: str, mission: str = "Kepler") -> list[dict]:
    """One record per spectrum, named from the file name, with empty stellar parameters."""
    file_map: dict[str, list[str]] = {}
    for f in find_spectra(pds_dir):
        file_map.setdefault(_extract_name(f).strip(), []).append(f)
    if not file_map:
        raise ValueError(f"No spectra found in '{pds_dir}'.")
    # Two spectra for one name would be ambiguous.
    clashes = [f"{n} ({', '.join(os.path.basename(f) for f in fs)})"
               for n, fs in file_map.items() if len(fs) > 1]
    if clashes:
        raise ValueError(f"Several spectra in '{pds_dir}' give the same star name: "
                         f"{_preview(clashes)}. Keep one spectrum per star.")
    return [{
        "name": name,
        "pds_file": f,
        "numax": None, "logg": None, "teff": None, "teff_err": None,
        "feh": None, "feh_err": None, "mission": mission,
        "kind": None, "nyquist": None,
    } for name, (f,) in file_map.items()]


def generate_config(
    *,
    output: str = "config.yaml",
    output_dir: str = "./results",
    models: str = "H,J,T",
    mission: str = "Kepler",
    no_radius_inference: bool = False,
    stars_csv: str | None = None,
    pds_dir: str | None = None,
) -> tuple[str, bool]:
    """Generate a Granalyse YAML config scaffold.

    Parameters
    ----------
    output:               path to write the YAML file
    output_dir:           output_dir value written into the YAML
    models:               comma-separated model letters (e.g. 'H,J,T')
    mission:              fallback mission when not in CSV
    no_radius_inference:  if True, write radius_inference: false
    stars_csv:            complete CSV/TSV star table (one of stars_csv, pds_dir)
    pds_dir:              directory of PDS files; every two-column ASCII file is used,
                          and the stellar parameters are left as FILL IN placeholders

    Returns
    -------
    (output_path, all_complete) — all_complete is True when every star has
    all required fields (and load_config was called successfully).
    """
    radius_inference = not no_radius_inference

    # -----------------------------------------------------------------------
    # 1. Collect star records
    # -----------------------------------------------------------------------

    if bool(stars_csv) == bool(pds_dir):
        raise ValueError("Give either a star table (stars_csv) or a folder of spectra "
                         "(pds_dir), not both.")
    if stars_csv:
        stars = stars_from_table(stars_csv, mission, radius_inference)
    else:
        stars = stars_from_pds_dir(pds_dir, mission)

    # -----------------------------------------------------------------------
    # 2. Completeness check
    # -----------------------------------------------------------------------

    completeness: list[tuple[dict, list[str]]] = []
    all_complete = True
    for star in stars:
        complete, missing = _is_complete(star, radius_inference)
        completeness.append((star, missing))
        if not complete:
            all_complete = False

    incomplete = [(s, m) for s, m in completeness if m]
    if incomplete:
        print(f"\n[make-config] {len(incomplete)} of {len(stars)} stars are incomplete — "
              "fill in the marked fields:", file=sys.stderr)
        shown = incomplete[:_MAX_LISTED]
        col_w = max(4, *(len(s["name"]) for s, _ in shown))
        print(f"  {'Star':<{col_w}}  Missing fields", file=sys.stderr)
        print(f"  {'-'*col_w}  {'-'*30}", file=sys.stderr)
        for s, m in shown:
            print(f"  {s['name']:<{col_w}}  {', '.join(m)}", file=sys.stderr)
        if len(incomplete) > _MAX_LISTED:
            print(f"  … and {len(incomplete) - _MAX_LISTED} more", file=sys.stderr)
        print("", file=sys.stderr)

    # -----------------------------------------------------------------------
    # 3. Emit YAML
    # -----------------------------------------------------------------------

    model_list = ", ".join(m.strip() for m in models.split(","))

    buf = io.StringIO()

    buf.write("# Granalyse run configuration\n")
    buf.write("#\n")
    buf.write("# Run with:  granalyse run config.yaml\n")
    buf.write("# Generated by: granalyse make-config\n")
    buf.write("#\n")
    buf.write("# Fields marked  # FILL IN  are required before running.\n")
    buf.write("\n")

    buf.write(f"output_dir: {output_dir}\n")
    buf.write("\n")
    buf.write("# Background models: D/J/H/T or aliases harvey1/hybrid/harvey2/harvey3.\n")
    buf.write(f"models: [{model_list}]\n")
    buf.write("\n")
    buf.write("pulsation_model: Gaussian      # Gaussian (default) or Peakbogging\n")
    buf.write("correlated_inference: true     # granulation params via Kallinger scaling + scatter\n")
    buf.write("\n")
    buf.write("binning:\n")
    buf.write("  enabled: true\n")
    buf.write("  resolution: auto             # target bin resolution [muHz]; auto = by numax\n")
    buf.write("  visual_bins: 10              # plot-only binning\n")
    buf.write("\n")
    buf.write("low_frequency_cut: auto        # discard frequencies below this [muHz]; null to keep; auto = by numax\n")
    buf.write("\n")
    buf.write("sampling:\n")
    buf.write("  nlive_factor: null           # multiply default nlive; null = default\n")
    buf.write("  seed: null                   # RNG seed for reproducibility\n")
    buf.write("\n")
    ri_val = "false" if no_radius_inference else "true"
    buf.write(f"radius_inference: {ri_val}         # requires teff (and ideally feh) per star\n")
    buf.write("\n")
    buf.write("stars:\n")

    for star, missing in completeness:
        has_placeholders = bool(missing)
        buf.write(_star_block(star, missing, has_placeholders))
        buf.write("\n\n")

    yaml_text = buf.getvalue().rstrip("\n") + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as f:
        f.write(yaml_text)

    print(f"[make-config] Wrote {len(stars)} star(s) to '{output}'.",
          file=sys.stderr)

    # -----------------------------------------------------------------------
    # 4. Validate with load_config when all stars are complete
    # -----------------------------------------------------------------------

    if all_complete:
        try:
            from .config import load_config
            load_config(output)
            print(f"[make-config] Validation passed — '{output}' is ready to run.",
                  file=sys.stderr)
        except Exception as exc:
            print(f"[make-config] Warning: load_config validation failed: {exc}",
                  file=sys.stderr)
            all_complete = False

    return output, all_complete


# ---------------------------------------------------------------------------
# CLI entry point (called from cli.py)
# ---------------------------------------------------------------------------

def add_subparser(subparsers) -> None:
    """Register the make-config subcommand on an argparse subparsers object."""
    p = subparsers.add_parser(
        "make-config",
        help="Generate a YAML config from a star table or a PDS directory.",
        description=(
            "Build a Granalyse config from a complete CSV/TSV star table, or from a "
            "directory of PDS spectra with the stellar parameters written as "
            "null # FILL IN placeholders."
        ),
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--stars",
        metavar="TABLE.CSV",
        help="Complete CSV/TSV star table, one row per star.  Required columns: name, "
             "pds_file, numax (or logg + teff), teff and teff_err (not with "
             "--no-radius-inference).  Optional: feh, feh_err, mission, kind, nyquist.",
    )
    source.add_argument(
        "--pds-dir",
        metavar="DIR",
        help="Directory of PDS spectra instead of a table: every two-column ASCII file "
             "in it is used, star names come from the filenames, and the stellar "
             "parameters are left to fill in.",
    )
    p.add_argument(
        "--output",
        default="config.yaml",
        metavar="FILE",
        help="Destination YAML file (default: config.yaml).",
    )
    p.add_argument(
        "--output-dir",
        default="./results",
        metavar="DIR",
        help="output_dir written into the YAML (default: ./results).",
    )
    p.add_argument(
        "--models",
        default="H,J,T",
        metavar="LETTERS",
        help="Comma-separated background models (default: H,J,T).",
    )
    p.add_argument(
        "--mission",
        default="Kepler",
        choices=["Kepler", "TESS"],
        help="Fallback mission when not specified in CSV (default: Kepler).",
    )
    p.add_argument(
        "--no-radius-inference",
        action="store_true",
        default=False,
        help="Set radius_inference: false (relaxes teff requirement).",
    )
