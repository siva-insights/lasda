"""Column-name cleaning shared by every analysis language.

LASDA renames each data column to a clean snake_case name by position, in the generated code itself, so Python,
R and Stata scripts all see the same names and the model never has to quote awkward ones.
"""
import keyword
import re

_STATA_RESERVED = {
    "_all", "_b", "byte", "_coef", "_cons", "double", "float", "if", "in", "int", "long", "_n", "_N",
    "_pi", "_pred", "_rc", "_skip", "strl", "using", "with", "str",
}
_R_RESERVED = {"if", "else", "repeat", "while", "function", "for", "next", "break", "true", "false",
               "null", "inf", "nan", "na", "in"}
RESERVED = _STATA_RESERVED | _R_RESERVED | {k.lower() for k in keyword.kwlist}
MAX_LEN = 32  # Stata's limit, applied everywhere so names match across languages


def clean_names(names):
    """Map original column names to unique, valid snake_case names (positional)."""
    out, seen = [], set()
    for i, raw in enumerate(names):
        s = re.sub(r"[^0-9a-z]+", "_", str(raw).strip().lower()).strip("_")
        if not s or s.startswith("unnamed_"):
            s = f"var{i + 1}"
        if s[0].isdigit():
            s = "v_" + s
        if s in RESERVED or re.fullmatch(r"str\d+", s):
            s = s + "_var"
        s = s[:MAX_LEN].rstrip("_")
        base, n = s, 2
        while s in seen:
            suffix = f"_{n}"
            s = base[: MAX_LEN - len(suffix)] + suffix
            n += 1
        seen.add(s)
        out.append(s)
    return out


def dataset_name(filename, taken):
    """A short identifier for a data file (used as a variable / frame name)."""
    stem = re.sub(r"(\.[A-Za-z0-9]{1,8})?\.gz(ip)?$", "", filename, flags=re.I)   # survey.csv.gz -> survey
    stem = filename.rsplit(".", 1)[0] if stem == filename else stem
    s = re.sub(r"[^0-9a-z]+", "_", stem.lower()).strip("_") or "data"
    if s[0].isdigit():
        s = "d_" + s
    s = s[:24]
    if s in RESERVED:
        s += "_df"
    base, n = s, 2
    while s in taken:
        s = f"{base}_{n}"
        n += 1
    taken.add(s)
    return s
