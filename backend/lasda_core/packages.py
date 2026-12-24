"""Extra Python and R packages an analysis needs: found in the code, downloaded before it runs.

The model just imports what the task needs. LASDA installs well-known packages by itself, and any other package only when
the researcher's own instruction names it: models sometimes invent package names, and a stranger may have published one
under such a name. LASDA's own packages keep their versions, so a new package can never break an analysis."""
import ast
import re
import sys
import tempfile
import threading
from pathlib import Path

from . import env_manager
from .jobs import run_streamed

# import name -> name on PyPI, where they differ
PYPI_NAME = {
    "sklearn": "scikit-learn", "umap": "umap-learn", "factor_analyzer": "factor-analyzer", "imblearn": "imbalanced-learn",
    "sentence_transformers": "sentence-transformers", "bs4": "beautifulsoup4", "xlsxwriter": "XlsxWriter", "janitor": "pyjanitor",
    "category_encoders": "category-encoders", "unidecode": "Unidecode", "wordcloud": "wordcloud", "dateutil": "python-dateutil",
    "yaml": "PyYAML", "PIL": "pillow", "vaderSentiment": "vaderSentiment", "Levenshtein": "Levenshtein", "skmisc": "scikit-misc",
    "statsforecast": "statsforecast", "ruptures": "ruptures", "umap_learn": "umap-learn", "odf": "odfpy",
}
KNOWN_PYTHON = set(PYPI_NAME) | set("""
    pandas numpy scipy statsmodels matplotlib openpyxl pyreadstat seaborn plotly altair networkx sympy patsy joblib tqdm tabulate
    pyarrow polars duckdb xlrd rdata lxml regex numba geopandas shapely pyproj dateparser holidays phonenumbers pycountry
    rapidfuzz jellyfish recordlinkage thefuzz ftfy emoji langdetect contractions missingno miceforest pandera
    pingouin lifelines linearmodels arch pmdarima prophet semopy prince kmodes hdbscan shap xgboost lightgbm catboost
    econml dowhy krippendorff nltk spacy gensim textblob bertopic keybert yake transformers torch tokenizers safetensors
    sentencepiece anthropic pytrends""".split())
KNOWN_R = set("""
    dplyr tidyr ggplot2 stringr lubridate forcats purrr readr tibble tidyverse data.table janitor mice VIM naniar Hmisc car
    lme4 lmerTest emmeans effectsize parameters performance broom broom.mixed sandwich lmtest psych lavaan survey MASS nnet
    survival forecast zoo xts scales reshape2 gridExtra patchwork ggpubr corrplot cluster factoextra FactoMineR mclust poLCA
    ordinal pscl AER plm fixest margins marginaleffects boot rstatix stringi stringdist textclean glmnet ranger randomForest
    caret pROC tidytext tm topicmodels stm quanteda quanteda.textstats SnowballC wordcloud sentimentr syuzhet readxl haven
    writexl jsonlite rpart mgcv""".split())
R_BASE = set("base stats graphics grDevices utils datasets methods grid splines stats4 parallel tools compiler tcltk".split())
_LOCK = threading.Lock()   # parts of an analysis run side by side; installs go one after the other


def imports(language, code):
    """The packages a script loads (first name of the import; the script's own functions are not looked at)."""
    if language == "python":
        try:
            nodes = list(ast.walk(ast.parse(code)))
        except SyntaxError:
            return set()
        found = {a.name.split(".")[0] for n in nodes if isinstance(n, ast.Import) for a in n.names}
        found |= {n.module.split(".")[0] for n in nodes if isinstance(n, ast.ImportFrom) and n.module and not n.level}
        for call in re.findall(r"^lasda_text\(.*", code, re.M):   # LASDA's own text analysis needs these
            found |= {"sklearn"} | ({"transformers", "torch"} if "method='classifier'" in call else set()) \
                | ({"anthropic"} if "'provider': 'anthropic'" in call else set())
        return found - set(sys.stdlib_module_names) - {"mpl_toolkits", "__future__"}
    if language == "r":
        text = re.sub(r"#.*", "", code)
        found = set(re.findall(r"\b(?:library|require|requireNamespace)\s*\(\s*[\"']?([A-Za-z][A-Za-z0-9.]*)", text))
        return (found | set(re.findall(r"\b([A-Za-z][A-Za-z0-9.]*)\s*:::?\s*[A-Za-z.]", text))) - R_BASE
    return set()


def named(package, words):
    return bool(re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(package)}(?![A-Za-z0-9_-])", words or "", re.I))


def _missing(language, mods):
    if not mods:
        return []
    if language == "python":
        code = f"import importlib.util as u; print('LASDA_MISSING', *[m for m in {sorted(mods)!r} if u.find_spec(m) is None])"
        _, out = env_manager._run([env_manager.analysis_python(), "-I", "-c", code], timeout=60)
    else:
        pkgs = ", ".join(f'"{m}"' for m in sorted(mods))
        _, out = env_manager._run([env_manager.rscript_path(), "-e", f"cat('LASDA_MISSING', setdiff(c({pkgs}), rownames(installed.packages())), '\\n')"],
                                  timeout=60)
    line = next((x for x in out.splitlines() if x.startswith("LASDA_MISSING")), "")
    return line.split()[1:]


def ensure(job, language, code, words="", say=lambda text: None):
    """Install what the code needs. Returns "" or, in plain words, why it cannot run (the code model gets this too)."""
    if language not in ("python", "r"):
        return ""
    known = KNOWN_PYTHON if language == "python" else KNOWN_R
    with _LOCK:
        missing = _missing(language, imports(language, code))
        if not missing:
            return ""
        pypi = {m: PYPI_NAME.get(m, m) for m in missing} if language == "python" else {m: m for m in missing}
        strange = [m for m in missing if m not in known and not named(m, words) and not named(pypi[m], words)]
        if strange:
            return (f"The code needs {', '.join(strange)}, which LASDA does not know. Use a well-known package or write the step without it. "
                    f"(Researcher: to have it downloaded, name {strange[0]} in your instruction.)")
        names = sorted(set(pypi.values()))
        say(f"downloading {', '.join(names)} (first use only)")
        job.say(f"Downloading {', '.join(names)}: the code needs {'it' if len(names) == 1 else 'them'}")
        ok, out = (_install_python if language == "python" else _install_r)(job, names)
        left = _missing(language, missing)
        if ok and not left:
            return ""
        return (f"{', '.join(left or names)} could not be installed next to LASDA's own packages, so the code cannot use it. Use another "
                "package or write the step without it.\n" + "\n".join(out.strip().splitlines()[-4:]))


def _install_python(job, names):
    uv, py = env_manager.uv_path(), env_manager.analysis_python()
    if not uv:
        return False, "uv, LASDA's installer, is missing: open the LASDA Helper and run the setup again."
    _, frozen = env_manager._run([uv, "pip", "freeze", "--python", py], timeout=60)
    keep = [x for x in frozen.splitlines() if "==" in x and x.split("==")[0].lower() in CORE]
    with tempfile.TemporaryDirectory() as tmp:
        pins = Path(tmp) / "keep.txt"
        pins.write_text("\n".join(keep) + "\n", encoding="utf-8")
        code, out = run_streamed(job, [uv, "pip", "install", "--python", py, "--constraint", str(pins), *names], env=env_manager._uv_env(), timeout=3600)
    return code == 0, out


CORE = {"pandas", "numpy", "scipy", "statsmodels", "matplotlib", "openpyxl", "pyreadstat", "scikit-learn", "plotly"}


def _install_r(job, names):
    pkgs = ", ".join(f'"{p}"' for p in names)
    script = ("lib <- Sys.getenv('R_LIBS_USER'); dir.create(lib, recursive=TRUE, showWarnings=FALSE); .libPaths(c(lib, .libPaths())); "
              f"install.packages(c({pkgs}), lib=lib, repos='https://cloud.r-project.org')")
    code, out = run_streamed(job, [env_manager.rscript_path(), "-e", script], timeout=3600)
    return code == 0, out


def versions_of(code):
    """PyPI names of the extra packages a finished script uses (for requirements.txt)."""
    return sorted({PYPI_NAME.get(m, m) for m in imports("python", code)})
