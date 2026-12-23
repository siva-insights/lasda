"""Finding and fixing one error in a script: the exact column names, the real error line, and the one statement that
failed. Pure functions (no model, no files), used by engine.py for every repair in Steps 3 and 4."""
import ast
import re
from difflib import SequenceMatcher


# ---------- Column names ----------

def resolve_name(token, names):
    """The column a wrong name surely means, or None. Three safe cases only: another letter case, a name the file cuts
    off ('perceptions_of_electoral_integri' for ..._integrity, as Stata does at 32 letters), a near-identical spelling."""
    if not token or token in names:
        return None
    t = token.lower()
    same = [n for n in names if n.lower() == t]
    if same:
        return same[0]
    # cut off inside a word: what follows must continue the word (so income_index_outlier is NOT income_index)
    cut = [n for n in names if len(n) >= 20 and t.startswith(n.lower()) and t[len(n)] != "_"]
    if cut:
        return max(cut, key=len)
    if len(t) < 10 or len(t.rsplit("_", 1)[-1]) < 3:   # household_income_a must never become household_income_b
        return None
    digits = re.findall(r"\d+", t)
    near = [n for n in names if re.findall(r"\d+", n) == digits and n.count("_") == t.count("_") and SequenceMatcher(None, t, n.lower()).ratio() >= 0.92]
    return near[0] if len(near) == 1 else None


def fix_names(text, names, keep=()):
    """Wrong column names in a sentence replaced by the real ones. Returns (text, {wrong: right})."""
    found = {}

    def swap(m):
        word = m.group(0)
        right = resolve_name(word, names) if "_" in word and word not in keep else None
        if right:
            found[word] = right
        return right or word
    return re.sub(r"[A-Za-z][A-Za-z0-9_]*", swap, text or ""), found


# ---------- What the run log says ----------

_MISSING = [r"KeyError: ['\"]([^'\"]+)['\"]", r"KeyError: \"\[?['\"]([^'\"]+)['\"]", r"\[['\"]([^'\"]+)['\"][^\]]*\] not (?:in|found)",
            r"has no attribute '([^']+)'", r"name '([^']+)' is not defined",          # Python
            r"object '([^']+)' not found", r"[Cc]olumn [`'\"]([^`'\"]+)[`'\"] (?:not found|doesn't exist)",   # R
            r"variable (\w+) not found"]                                              # Stata


def missing_name(log_text):
    """The name the script used that does not exist, from the end of the log."""
    tail = "\n".join((log_text or "").splitlines()[-25:])
    hits = [(m.start(), m.group(1)) for p in _MISSING for m in re.finditer(p, tail)]
    return max(hits)[1] if hits else ""


def error_line(log_text):
    """The line that says what went wrong ("KeyError: 'x'", "Error in ...: object 'x' not found", "... r(111);")."""
    lines = [x.strip() for x in (log_text or "").splitlines() if x.strip()]
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"([A-Za-z_][\w.]*(Error|Exception|Interrupt|Warning)\b|Error\b|ERROR\b|>Error)", lines[i]):
            follow = lines[i + 1] if lines[i].endswith(":") and i + 1 < len(lines) else ""   # R puts the reason below
            return (lines[i] + " " + follow).strip()[:400]
        if re.match(r"r\(\d+\);", lines[i]) and i:
            return f"{lines[i - 1]} {lines[i]}"[:400]
    return lines[-1][:400] if lines else ""


def name_hint(name, datasets):
    """What to tell the model (and the researcher) about a name that does not exist. datasets: [(dataset, [columns])]."""
    if not name or not datasets:
        return ""
    owners = [d for d, cols in datasets if name in cols]
    if owners:
        return f'"{name}" is a column of {", ".join(owners)}: it is not in the data used at this point (check which dataset you use, or whether an earlier line dropped or renamed it).'
    every = sorted({c for _, cols in datasets for c in cols})
    right = resolve_name(name, every)
    if right:
        return f'There is no column "{name}". The exact name is "{right}".'
    words = {w for w in name.lower().split("_") if len(w) > 3}

    def score(c):   # shared words count most: laws_score is closer to electoral_laws_index than its letters suggest
        return len(words & set(c.lower().split("_"))) + SequenceMatcher(None, name.lower(), c.lower()).ratio()
    near = [c for c in sorted(every, key=score, reverse=True)[:5] if score(c) >= 0.6]
    return f'There is no column "{name}".' + (f" Closest existing columns: {', '.join(near)}." if near else "")


# ---------- The statement that failed ----------

def _script_line(log_text, script):
    """The line of the script itself where the error happened. When a helper defined in the header (save_table, ...) fails, the
    last frame is inside that helper: the line that called it ("in <module>") is the one that matters."""
    top = re.findall(re.escape(script) + r'", line (\d+), in <module>', log_text or "")
    hits = top or re.findall(re.escape(script) + r'", line (\d+)', log_text or "")   # a syntax error has no "in"
    return int(hits[-1]) if hits else None


def _python_block(body, log_text, offset, script):
    line = _script_line(log_text, script)
    if line is None:
        return None
    n = line - offset
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    for node in tree.body:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        if start <= n <= node.end_lineno:
            return start - 1, node.end_lineno
    return None


def outside(language, log_text, offset, script):
    """True when the error is before this part, in the code LASDA wrote to load the data: no repair of the part can help."""
    line = _script_line(log_text, script) if language == "python" and offset else None
    return line is not None and line <= offset


def statement_with(language, body, call):
    """(first line, line after the last) of the first top-level Python statement that calls a function, or None."""
    if language != "python":
        return None
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    for node in tree.body:
        if any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == call for n in ast.walk(node)):
            return node.lineno - 1, node.end_lineno
    return None


def _r_block(body, log_text):
    """R runs with every command echoed ("> cmd", "+ more"): the last echoed command is the one that failed."""
    lines = (log_text or "").splitlines()
    starts = [i for i, x in enumerate(lines) if x.startswith("> ") and x[2:].strip() and not x[2:].lstrip().startswith("#")]
    if not starts:
        return None
    cmd = [lines[starts[-1]][2:]]
    for x in lines[starts[-1] + 1:]:
        if not x.startswith("+ "):
            break
        cmd.append(x[2:])
    code = body.splitlines()
    squeeze = lambda x: re.sub(r"\s+", "", x)   # noqa: E731
    want = [squeeze(x) for x in cmd if x.strip()]
    for i in range(len(code)):
        if squeeze(code[i]) != want[0]:
            continue
        j, k = i, 0
        while j < len(code) and k < len(want):
            if code[j].strip():
                if squeeze(code[j]) != want[k]:
                    break
                k += 1
            j += 1
        if k == len(want):
            return i, j
    return None


def failing_block(language, body, log_text, offset, script):
    """(first line, line after the last) of the top-level statement that failed, counted in body; None if unknown."""
    if language == "python":
        return _python_block(body, log_text, offset, script)
    if language == "r":
        return _r_block(body, log_text)
    return None   # Stata and SPSS logs do not name the statement safely: the whole part is repaired


def splice(body, block, new):
    """body with only the failing statement replaced. A reply that repeats the code around it is trimmed first; a reply
    that is the whole part again is taken as the whole part."""
    lines, fresh = body.splitlines(), new.strip("\n").splitlines()
    first = next((x for x in lines if x.strip()), "")
    if fresh and block[0] > 0 and fresh[0].strip() == first.strip():
        return new.strip("\n") + "\n"
    before = [x.strip() for x in lines[max(0, block[0] - 30):block[0]] if x.strip()]
    after = [x.strip() for x in lines[block[1]:block[1] + 30] if x.strip()]
    while fresh and (not fresh[0].strip() or fresh[0].strip() in before):
        fresh.pop(0)
    while fresh and (not fresh[-1].strip() or fresh[-1].strip() in after):
        fresh.pop()
    fresh = fresh or new.strip("\n").splitlines()   # nothing but known lines: take the reply as it is
    return "\n".join(lines[:block[0]] + fresh + lines[block[1]:]) + "\n"
