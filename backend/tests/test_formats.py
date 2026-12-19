"""Every format LASDA reads, plain and packed: the preview and the written Python and R code load the same table."""
import gzip
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from lasda_core import codegen, engine, formats, profiler
from lasda_core.env_manager import rscript_path
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig

def _r_ready():
    r = rscript_path()
    return bool(r) and subprocess.run([r, "-e", 'stopifnot(requireNamespace("haven"), requireNamespace("readxl"))'], capture_output=True).returncode == 0


R_READY = _r_ready()
DATA = pd.DataFrame({"Person ID": [1, 2, 3, 4], "score": [1.5, 2.5, None, 4.0], "group": ["a", "b", "b", "a"]})


@pytest.fixture(autouse=True)
def this_python(monkeypatch):
    monkeypatch.setattr(engine, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(profiler, "ensure_format_support", lambda exts: None)


def _write(folder, name):
    """DATA in the given format (formats without a Python writer are skipped here and checked by hand)."""
    f, ext, plain = Path(folder) / name, Path(name).suffix.lower(), DATA.rename(columns={"Person ID": "personid" if name.endswith(".por") else "person_id"})   # .por: 8 letters
    if ext in (".csv", ".txt"):
        DATA.to_csv(f, index=False)
    elif ext in (".tsv", ".tab"):
        DATA.to_csv(f, index=False, sep="\t")
    elif ext in (".xlsx", ".xlsm"):
        DATA.to_excel(f, index=False, engine="openpyxl")
    elif ext == ".ods":
        pytest.importorskip("odf"); DATA.to_excel(f, index=False, engine="odf")
    elif ext == ".dta":
        plain.to_stata(f, write_index=False)
    elif ext in (".sav", ".zsav", ".por", ".xpt"):
        import pyreadstat
        {".sav": pyreadstat.write_sav, ".por": pyreadstat.write_por, ".xpt": pyreadstat.write_xport,
         ".zsav": lambda d, p: pyreadstat.write_sav(d, p, compress=True)}[ext](plain, str(f))
    elif ext == ".json":
        f.write_text(json.dumps({"meta": {"n": 4}, "data": json.loads(DATA.to_json(orient="records"))}))
    elif ext in (".jsonl", ".ndjson"):
        DATA.to_json(f, orient="records", lines=True)
    elif ext in (".parquet", ".feather"):
        pytest.importorskip("pyarrow"); getattr(DATA, "to_" + ext[1:])(f)
    elif ext in (".rds", ".rdata", ".rda"):
        if not rscript_path():
            pytest.skip("R writes the test file")
        pytest.importorskip("rdata")
        save = "saveRDS(d, f)" if ext == ".rds" else "x <- 1:3; save(x, d, file = f)"
        subprocess.run([rscript_path(), "-e", f'd <- data.frame(person_id = 1:4, score = c(1.5, 2.5, NA, 4), group = factor(c("a","b","b","a"))); f <- "{f.as_posix()}"; {save}'], check=True)
    return f


def _loads(folder, files, language):
    """Run the header LASDA writes for these files; returns the loaded tables as {dataset: [columns, rows]}."""
    prof = profiler.profile(folder, files)
    assert not [d["error"] for d in prof["datasets"] if d.get("error")]
    work = Path(folder) / ("work_" + language)
    work.mkdir(exist_ok=True)
    codegen.install_library(work, language)
    script = work / f"prepare_data.{codegen.EXT[language]}"
    code = codegen.header(language, prof, "m", 1, 0.05)
    for d in prof["datasets"]:
        n = d["dataset"]
        code += (f'{n}.to_csv("{n}.csv", index=False)\n' if language == "python" else f'write.csv({n}, "{n}.csv", row.names = FALSE, na = "")\n')
    script.write_text(code, encoding="utf-8")
    assert not codegen.script_forbidden_calls(language, code)
    ok, log = codegen.run_script(Job("t"), language, script, sys.executable if language == "python" else rscript_path(), 120)
    assert ok, log[-1500:]
    out = {}
    for d in prof["datasets"]:
        t = pd.read_csv(work / f"{d['dataset']}.csv")
        t = t.rename(columns={"personid": "person_id"})
        assert d["rows"] == 4 and len(d["columns"]) == 3 and list(t.columns) == ["person_id", "score", "group"]
        assert t["group"].tolist() == ["a", "b", "b", "a"] and t["score"].isna().tolist() == [False, False, True, False]
        assert t["person_id"].tolist() == [1, 2, 3, 4] and t["score"].sum() == 8
        out[d["dataset"]] = t
    return out


PLAIN = [".csv", ".txt", ".tsv", ".tab", ".xlsx", ".xlsm", ".ods", ".dta", ".sav", ".zsav", ".por", ".xpt", ".json", ".jsonl",
         ".parquet", ".feather", ".rds", ".RData"]


@pytest.mark.parametrize("ext", PLAIN)
def test_python_reads(tmp_path, ext):
    _write(tmp_path, "survey" + ext)
    assert list(_loads(tmp_path, ["survey" + ext], "python")) == ["survey"]


def _pack(folder):
    """Text, Excel and SPSS files packed as zip, tar.gz and gz (also a .csv.gz inside a zip)."""
    for n in ("a.csv", "b.xlsx", "c.sav"):
        _write(folder, n)
    with zipfile.ZipFile(folder / "Data 2024.zip", "w") as z:
        z.write(folder / "a.csv", "wave 1/a.csv"); z.write(folder / "c.sav", "c.sav")
        z.writestr("d.csv.gz", gzip.compress((folder / "a.csv").read_bytes())); z.writestr("__MACOSX/._a.csv", "x"); z.writestr("notes.pdf", "x")
    with tarfile.open(folder / "more.tar.gz", "w:gz") as t:
        t.add(folder / "b.xlsx", "in/b.xlsx")
    (folder / "e.csv.gz").write_bytes(gzip.compress((folder / "a.csv").read_bytes()))
    (folder / "f.gzip").write_bytes(gzip.compress((folder / "a.csv").read_bytes()))
    for n in ("a.csv", "b.xlsx", "c.sav"):
        (folder / n).unlink()
    return ["Data 2024.zip/c.sav", "Data 2024.zip/d.csv.gz", "Data 2024.zip/wave 1/a.csv", "e.csv.gz", "f.gzip", "more.tar.gz/in/b.xlsx"]


@pytest.mark.parametrize("language", ["python", "r"])
def test_packed_files(tmp_path, language):
    if language == "r" and not R_READY:
        pytest.skip("R is not installed")
    files = _pack(tmp_path)
    before = sorted(x.name for x in tmp_path.iterdir())
    assert [f["file"] for f in profiler.scan_folder(tmp_path)["files"]] == files
    assert sorted(_loads(tmp_path, files, language)) == ["a", "b", "c", "d", "e", "f"]
    assert profiler.rows(tmp_path, files[2], 2)[0][0] == "1"
    assert sorted(x.name for x in tmp_path.iterdir()) == sorted(before + ["work_" + language])   # nothing unpacked into the data folder


@pytest.mark.skipif(not R_READY, reason="R with haven and readxl is not installed")
def test_r_reads_the_other_formats(tmp_path):
    files = ["s1.tab", "s2.xlsm", "s3.zsav", "s4.por", "s5.xpt", "s6.rds", "s7.RData"]
    for n in files:
        _write(tmp_path, n)
    assert len(_loads(tmp_path, files, "r")) == 7


@pytest.mark.skipif(not R_READY, reason="R with haven and readxl is not installed")
def test_real_xls_and_sas_files_read_the_same_in_python_and_r(tmp_path):
    """Old Excel and SAS files cannot be written here: the example files of readxl and haven are read in both languages."""
    import shutil
    pytest.importorskip("xlrd")
    r = subprocess.run([rscript_path(), "-e", 'cat(readxl::readxl_example("datasets.xls"), system.file("examples", "iris.sas7bdat", package = "haven"), sep = "\\n")'],
                       capture_output=True, text=True)
    found = [x for x in r.stdout.splitlines() if x and Path(x).exists()]
    if len(found) < 2:
        pytest.skip("the example files are not installed")
    for x in found:
        shutil.copy2(x, tmp_path)
    files = ["datasets.xls", "iris.sas7bdat"]
    prof, sums = profiler.profile(tmp_path, files), {}
    assert [d["rows"] for d in prof["datasets"]] == [32, 150] and [len(d["columns"]) for d in prof["datasets"]] == [11, 5]
    for language in ("python", "r"):
        work = tmp_path / language
        work.mkdir(); codegen.install_library(work, language)
        show = "print(round(float({0}['{1}'].sum()), 2))" if language == "python" else "cat(round(sum({0}[['{1}']]), 2), '\\n')"
        code = codegen.header(language, prof, "m", 1, 0.05) + "\n".join(show.format(d["dataset"], d["columns"][0]["name"]) for d in prof["datasets"])
        (work / f"prepare_data.{codegen.EXT[language]}").write_text(code + "\n")
        ok, log = codegen.run_script(Job("t"), language, work / f"prepare_data.{codegen.EXT[language]}", sys.executable if language == "python" else rscript_path(), 120)
        assert ok, log[-1000:]
        sums[language] = [x for x in log.split() if x in ("642.9", "876.5")]
    assert sums["python"] == sums["r"] == ["642.9", "876.5"]


def test_what_cannot_be_opened_is_said(tmp_path):
    (tmp_path / "x.rar").write_bytes(b"x"); (tmp_path / "broken.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(tmp_path / "papers.zip", "w") as z:
        z.writestr("paper.pdf", "x")
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.csv", "x\n1")
    raw = bytearray(z.getvalue())                     # set the "encrypted" flag, as a password-protected zip has it
    raw[6] |= 1; raw[raw.index(b"PK\x01\x02") + 8] |= 1
    (tmp_path / "secret.zip").write_bytes(raw)
    got = profiler.scan_folder(tmp_path)
    notes = "\n".join(got["notes"])
    assert not got["files"] and "x.rar: LASDA cannot open RAR" in notes and "password-protected" in notes
    assert "broken.zip: it cannot be opened" in notes and "papers.zip: there is no data file" in notes


def test_only_files_of_the_folder_and_only_members_of_its_archives(tmp_path):
    folder = tmp_path / "data"; folder.mkdir()
    (tmp_path / "outside.csv").write_text("a\n1")
    with zipfile.ZipFile(folder / "d.zip", "w") as z:
        z.writestr("../evil.csv", "a\n1"); z.writestr("ok.csv", "a\n1")
    assert [f["file"] for f in profiler.scan_folder(folder)["files"]] == ["d.zip/ok.csv"]
    for bad in ("../outside.csv", "d.zip/../evil.csv", "d.zip/nope.csv", "sub/x.csv"):
        with pytest.raises(ValueError):
            formats.check(folder, bad)


def test_languages_and_a_clear_message(tmp_path):
    assert formats.languages("a.csv") == ["python", "r", "stata", "spss"] and formats.languages("a.zip/a.csv") == ["python", "r"]
    assert formats.languages("a.json") == ["python"] and formats.languages("a.csv.gz") == ["python", "r"]
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        z.writestr("ok.csv", "a,b\n1,2")
    prof, cfg = profiler.profile(tmp_path, ["d.zip/ok.csv"]), LLMConfig("ollama", "x")
    with pytest.raises(RuntimeError, match="Stata cannot open d.zip/ok.csv directly. Choose Python in 3.2"):
        engine.generate_prep_code(Job("t"), cfg, cfg, prof, "stata", "", [], "", 1, prep={"steps": ["x"]})
    done = engine.use_data_as_is(Job("t"), prof, "d.zip/ok.csv")      # as it is: any format goes on to Step 4 in any language
    assert done["prepared_rows"] == 1


def test_requirements_list_what_the_preprocessing_reads_with(tmp_path):
    pytest.importorskip("pyarrow")
    rep, prep = tmp_path / "analysis", tmp_path / "data_preparation"
    rep.mkdir(); prep.mkdir()
    (rep / "analysis.py").write_text("x = 1")
    (prep / "data_profile_raw.json").write_text(json.dumps({"datasets": [{"file": "a.parquet", "ext": ".parquet"}]}))
    engine._write_requirements(rep, sys.executable)
    assert "pyarrow==" in (rep / "requirements.txt").read_text() and "odfpy" not in (rep / "requirements.txt").read_text()
