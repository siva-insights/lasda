"""Text analysis in Step 4 (themes, sentiment) and the packages an analysis needs."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from lasda_core import analysis_info, codegen, combine, engine, packages, profiler, prompts, texts
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig

CFG = LLMConfig("ollama", "fake")
COMMENTS = {"delivery": ["My parcel arrived {} days late", "The courier left the parcel in the rain after {} days", "Delivery of the parcel took {} days"],
            "price": ["The price of {} dollars is too expensive", "Too expensive, I paid {} dollars", "A fair price at {} dollars"],
            "staff": ["The support agent was friendly for {} minutes", "I waited {} minutes for a support agent", "A friendly agent helped me in {} minutes"]}


@pytest.fixture(autouse=True)
def this_python(monkeypatch):
    for m in (engine, profiler, combine):
        monkeypatch.setattr(m, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(packages.env_manager, "analysis_python", lambda: sys.executable)
    monkeypatch.setattr(engine, "warm", lambda *a, **k: None)
    monkeypatch.setattr(engine, "chat", lambda *a, **k: "OK")
    monkeypatch.setattr(texts.llm, "thinking", lambda *a: {"values": [], "default": None})


@pytest.fixture
def folder(tmp_path):
    rows = [{"customer_id": i, "plan": "pro" if k == "price" else "basic" if i % 4 else "pro", "comment": COMMENTS[k][i % 3].format(3 + i % 29)}
            for i in range(150) for k in [list(COMMENTS)[i % 3 if i % 7 else 0]]]
    rows[4]["comment"], rows[9]["comment"] = "", "n/a"
    pd.DataFrame(rows).to_csv(tmp_path / "comments.csv", index=False)
    return tmp_path


def refine(folder, monkeypatch, words, raw=None, cfg=CFG, language="python", **k):
    monkeypatch.setattr(engine, "chat_json", lambda *a, **kw: (json.loads(json.dumps(raw or {})), "{}"))
    prof = profiler.profile(folder, ["comments.csv"])
    r = engine.use_data_as_is(Job("t"), prof, "comments.csv", info_config={"analysis_name": "Texts"})
    out = engine.make_plan(Job("t"), cfg, r["prepared"], "", language, 0.05, 42, False, insights=(), own_words=words,
                           merge_words=words, **k)
    return Path(r["run_dir"]), out


@pytest.mark.parametrize("words,method,extra", [
    ("Find the main themes in the comments", "llm", {"model": "fake", "provider": "ollama"}),
    ("Do a thematic analysis of comment, coded by an LLM, and compare by plan", "llm", {"group_by": "plan"}),
    ("Find 5 themes in comment with RoBERTa", "classifier", {"n_themes": 5, "themes": []}),
    ("Code the comments with a classifier. Themes: delivery, price and staff.", "classifier", {"themes": ["delivery", "price", "staff"]}),
    ("Sentiment of the comments by plan", "classifier", {"themes": texts.SENTIMENT, "several": False, "group_by": "plan"}),
    ("Classify the comments with facebook/bart-large-mnli, themes: price; delivery", "classifier", {"model": "facebook/bart-large-mnli"}),
    ("Run a topic model on comment", "topics", {}),
    ("Find the topics in comment with an LDA topic model", "lda", {}),
    ("Find topics in the comments with BERTopic", "custom", {})])
def test_what_the_researcher_wrote_decides(folder, monkeypatch, words, method, extra):
    """A small model leaves the text list empty, or fills it with its own inventions: the words count."""
    invented = {"text": [{"id": "T1", "question": "Themes?", "variables": ["plan"], "themes": ["Happiness"], "group_by": "customer_id"}]}
    literal = {"text": [{"id": "T1", "question": "Themes?", "variables": ["comment"], "themes": ["main themes"], "group_by": "plan"}]}
    for raw in ({}, invented, literal):
        _, out = refine(folder, monkeypatch, words, raw)
        x, = out["plan"]["text"]
        assert x["enabled"] and x["variables"] == ["comment"] and x["method"] == method and not {"Happiness", "main themes"} & set(x["themes"])
        assert {k: x[k] for k in extra} == extra and (extra.get("group_by") or not x["group_by"])
        assert not out["warnings"]
    assert method != "custom" or "BERTopic" in x["question"]


@pytest.mark.parametrize("raw", [{}, {"text": [{"id": "T1", "question": "Topics with LDA", "variables": ["comment"]}]},
                                 {"text": [{"id": "T1", "variables": ["comment"]}, {"id": "T2", "question": "Topics by an LLM", "variables": ["comment"]}]}])
def test_two_ways_of_coding_the_same_texts(folder, monkeypatch, raw):
    words = "The column comment has interview answers. Find the topics with an LDA topic model, and also use an LLM to find the topics."
    _, out = refine(folder, monkeypatch, words, raw)
    got = [(x["id"], x["method"], x["enabled"], x["variables"]) for x in out["plan"]["text"]]
    assert got == [("T1", "lda", True, ["comment"]), ("T2", "llm", True, ["comment"])] and "LDA" not in out["plan"]["text"][1]["question"]


def test_a_local_llm_stays_local_in_cloud_mode(folder, monkeypatch):
    words = "Find the topics in comment with an LDA model, and also with a local LLM."
    monkeypatch.setattr(texts.llm, "ollama_status", lambda: (True, ["qwen2.5-coder:7b", "gemma4:e2b"]))
    _, out = refine(folder, monkeypatch, words, cfg=LLMConfig("anthropic", "claude-opus-5-5", "k"))
    t1, t2 = out["plan"]["text"]
    assert (t1["method"], t2["method"], t2["model"], t2["provider"]) == ("lda", "llm", "gemma4:e2b", "ollama")
    cloud = LLMConfig("anthropic", "claude-opus-5-5", "k")
    _, out = refine(folder, monkeypatch, "Find the topics in comment with an LLM.", cfg=cloud)          # "LLM" in cloud mode: the cloud model
    assert (out["plan"]["text"][0]["model"], out["plan"]["text"][0]["provider"]) == ("claude-opus-5-5", "anthropic")
    monkeypatch.setattr(texts.llm, "ollama_status", lambda: (True, ["qwen2.5-coder:7b", "gemma4:e2b", "qwen3:8b"]))
    for said, model in (("with qwen3:8b", "qwen3:8b"), ("with qwen3", "qwen3:8b"), ("with gemma4 on my laptop", "gemma4:e2b")):
        _, out = refine(folder, monkeypatch, f"Find the topics in comment {said}.", cfg=cloud)          # a model named: that one, local
        assert (out["plan"]["text"][0]["model"], out["plan"]["text"][0]["provider"]) == (model, "ollama"), said
    _, out = refine(folder, monkeypatch, "Find the topics in comment with qwen3:8b.")                     # local mode, another local model
    assert out["plan"]["text"][0]["model"] == "qwen3:8b" and not out["plan"]["corrections"]
    _, out = refine(folder, monkeypatch, "Find the topics in comment with llama3.1:70b.")                 # not installed: said, not hidden
    assert out["plan"]["text"][0]["model"] == "fake" and "llama3.1:70b is not installed" in out["plan"]["corrections"][0]["why"]
    monkeypatch.setattr(texts.llm, "ollama_status", lambda: (False, []))
    _, out = refine(folder, monkeypatch, words, cfg=cloud)
    assert out["plan"]["text"][1]["method"] == "topics" and "not sent to the cloud" in out["plan"]["corrections"][-1]["why"]


def test_text_analysis_only_when_asked_for(folder, monkeypatch):
    idea = {"text": [{"id": "T1", "question": "Themes?", "variables": ["comment"]}]}
    _, out = refine(folder, monkeypatch, "Compare customers by plan", idea)
    assert out["plan"]["text"][0]["suggested"] and not out["plan"]["text"][0]["enabled"]
    _, out = refine(folder, monkeypatch, "Themes in comment", language="r")
    assert "runs in Python" in out["warnings"][0]


def test_the_refined_line_gives_the_same_analysis_back(folder, monkeypatch):
    line = ("T1. Which themes are there in comment? Coded by a RoBERTa classifier (org/my-model) in the column comment, compared by plan. "
            "Themes: price; delivery. One theme per text.")
    _, out = refine(folder, monkeypatch, line, {"text": [{"id": "T1", "question": "Which themes are there in comment?", "variables": ["comment"]}]}, authoritative=True)
    x, = out["plan"]["text"]
    assert (x["method"], x["model"], x["themes"], x["group_by"], x["several"]) == ("classifier", "org/my-model", ["price", "delivery"], "plan", False)


def test_topics_end_to_end_and_the_same_again(folder, monkeypatch):
    run_dir, out = refine(folder, monkeypatch, "Run a topic model on comment with 3 topics and compare by plan")
    plan = engine.normalize_plan(out["plan"])
    gen = engine.generate_code(Job("t"), CFG, CFG, plan, "python", 0.05, 42, {}, "", [], run_dir=run_dir)
    assert not gen["failed"] and "lasda_text('T1', analysis_data, 'comment', method='topics'" in gen["code"]
    res = engine.apply_analysis(Job("t"), run_dir)
    out_dir = run_dir / "analysis" / "output"
    themes, quotes = (pd.read_csv(out_dir / "tables" / f"t1_{n}.csv") for n in ("themes", "quotes"))
    coded = pd.read_csv(out_dir / "t1_coded_texts.csv")
    assert len(themes) == 3 and themes["texts"].sum() == 148 == len(coded) and coded["row"].tolist()[4] == 6
    assert set(quotes["quote"]) <= set(coded["comment"])
    truth = coded["comment"].map(lambda t: "parcel" if "parcel" in t else "agent" if "agent" in t else "dollars")
    assert (pd.crosstab(coded["themes"], truth).max(axis=1).sum()) / 148 > 0.9       # each topic is one real theme
    groups = pd.read_csv(out_dir / "tables" / "t1_by_plan.csv")
    assert groups["p_adjusted"].min() < 0.001 and (groups["p_adjusted"] >= groups["p_value"] - 1e-9).all()
    assert [x["kind"] for x in res["items"]] == ["Text analysis"] and "scikit-learn" in (run_dir / "analysis" / "requirements.txt").read_text()
    import zipfile
    with zipfile.ZipFile(res["code_zip"]) as z:      # the codes go along (no texts in them), the coded texts stay here
        names = z.namelist()
        assert "analysis/text_coding/T1.json" in names and not [n for n in names if "coded_texts" in n]
        assert "parcel arrived" not in z.read("analysis/text_coding/T1.json").decode()
    before = themes.to_csv()
    engine.apply_analysis(Job("t"), run_dir)
    assert pd.read_csv(out_dir / "tables" / "t1_themes.csv").to_csv() == before


FAKE_OLLAMA = '''
_real_ask = _ask_model
def _ask_model(model, system, prompt, schema, options, length=0):
    import re
    keys = schema["properties"]
    if "themes" in keys:
        return {"themes": [{"theme": "Parcels", "definition": "About a parcel."}, {"theme": "Money", "definition": "About dollars."}, {"theme": "parcels.", "definition": "again"}]}
    t = dict(re.findall(r"\\\\[(text_\\\\d+)\\\\] (.*)", prompt))
    CALLS.append(len(keys))
    return {k: ([1] if "parcel" in t[k] else []) + ([2, 9] if "dollars" in t[k] else []) for k in list(keys)[:-1] or keys}   # it skips the last text of a batch
CALLS = []
'''


def _run(folder, tmp, call):
    prof = profiler.profile(folder, ["comments.csv"])
    prof["datasets"][0]["dataset"] = "analysis_data"
    tmp.mkdir(exist_ok=True)
    codegen.install_library(tmp, "python")
    script = tmp / "analysis.py"
    script.write_text(codegen.header("python", prof, "m", 42, 0.05) + FAKE_OLLAMA.replace("\\\\", "\\") + call + "\nprint('CALLS', len(CALLS))\n", encoding="utf-8")
    ok, log = codegen.run_script(Job("t"), "python", script, sys.executable, 300)
    assert ok, log[-1500:]
    return log, tmp / "output" / "tables"


def test_lda_topics(folder, tmp_path):
    log, tables = _run(folder, tmp_path / "w", "lasda_text('T1', analysis_data, 'comment', method='lda', question='q', n_themes=3, group_by='plan')")
    themes, quotes = pd.read_csv(tables / "t1_themes.csv"), pd.read_csv(tables / "t1_quotes.csv")
    coded = pd.read_csv(tables.parent / "t1_coded_texts.csv")
    assert {"theme", "definition", "texts", "percent"} <= set(themes.columns) and set(quotes["quote"]) <= set(coded["comment"])
    truth = coded["comment"].map(lambda t: "parcel" if "parcel" in t else "agent" if "agent" in t else "dollars")
    assert pd.crosstab(coded["themes"], truth).max(axis=1).sum() / len(coded) > 0.8 and (tables / "t1_by_plan.csv").exists()


def test_coding_by_a_language_model(folder, tmp_path):
    call = "lasda_text('T1', analysis_data, 'comment', method='llm', question='q', model='m')"
    log, tables = _run(folder, tmp_path / "w", call)
    t = pd.read_csv(tables / "t1_themes.csv").set_index("theme")["texts"]
    texts_ = pd.read_csv(folder / "comments.csv")["comment"].dropna()
    assert t["Parcels"] == texts_.str.contains("parcel").sum() and t["Money"] == texts_.str.contains("dollars").sum()   # none lost, none invented
    assert t["(no theme)"] == texts_.str.contains("agent").sum()
    checks = pd.read_csv(tables / "t1_checks.csv").set_index("check")["value"]
    assert float(checks["Agreement beyond chance (Cohen's kappa)"]) == 1
    log, _ = _run(folder, tmp_path / "w", call)                                        # again: the saved codes, no model
    assert "CALLS 0" in log and "Using the codes saved" in log
    log, _ = _run(folder, tmp_path / "w", call.replace("'q'", "'another question'"))     # another request: coded anew
    assert "CALLS 0" not in log


CLOUD = LLMConfig("anthropic", "claude-opus-5-5", "sk-secret-key")


@pytest.fixture
def cloud(monkeypatch):
    """A stand-in for the cloud services: it codes by a word in the text, and keeps what it was sent."""
    import re
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class Reply(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, dict(self.headers), body))
            gemini, claude = "generateContent" in self.path, "messages" in self.path.split("/")[-1]
            text = json.dumps(body["contents"]) if gemini else body["messages"][-1]["content"]
            lines = dict(re.findall(r"\[(text_\d+)\] ([^\n\\]*)", text))
            out = json.dumps({k: [1] if "parcel" in v else [] for k, v in lines.items()} if lines else
                             {"themes": [{"theme": "Parcels", "definition": "d"}, {"theme": "Other", "definition": "d"}]})
            r = ({"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [{"type": "text", "text": out}], "stop_reason": "end_turn",
                  "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}} if claude else
                 {"candidates": [{"content": {"parts": [{"text": out}]}}]} if gemini else {"choices": [{"message": {"content": out}}]})
            data = json.dumps(r).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Reply)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    yield url, seen
    server.shutdown()


def test_a_cloud_model_codes_the_texts_and_the_key_is_never_kept(folder, monkeypatch, cloud):
    monkeypatch.setattr(texts.llm, "thinking", lambda p, m: {"values": ["low", "high"], "default": "high"} if p == "anthropic" else {"values": []})
    _, seen = cloud
    run_dir, out = refine(folder, monkeypatch, "Find the themes in comment", cfg=CLOUD)
    x, = out["plan"]["text"]
    assert (x["method"], x["model"], x["provider"]) == ("llm", "claude-opus-5-5", "anthropic")
    plan = engine.normalize_plan(out["plan"])
    gen = engine.generate_code(Job("t"), CLOUD, CLOUD, plan, "python", 0.05, 42, {}, "", [], run_dir=run_dir)
    assert not gen["failed"], gen["failed"]
    path, head, body = seen[-1]
    assert "sk-secret-key" in str(head) and body["output_config"]["effort"] == "low" and body["output_config"]["format"]["type"] == "json_schema"
    assert not {"temperature", "top_p", "tool_choice"} & set(body) and body["fallbacks"] == "default"
    n = len(seen)
    res = engine.apply_analysis(Job("t"), run_dir)            # the saved codes: no key, nothing sent again
    themes = pd.read_csv(run_dir / "analysis" / "output" / "tables" / "t1_themes.csv").set_index("theme")["texts"]
    assert len(seen) == n and themes["Parcels"] == pd.read_csv(folder / "comments.csv")["comment"].str.contains("parcel").sum() and res["items"]
    assert not [f for f in run_dir.rglob("*") if f.is_file() and b"sk-secret-key" in f.read_bytes()]
    x["themes"] = ["Another"]                                  # another request with a local model chosen: not sent
    gen = engine.generate_code(Job("t"), CFG, CFG, engine.normalize_plan({"text": [x]}), "python", 0.05, 42, {}, "", [], run_dir=run_dir)
    assert "Choose it in Step 1" in gen["failed"]["T1"] if gen["failed"] else gen["sections"][0]["status"] == "failed"
    assert len(seen) == n


@pytest.mark.parametrize("provider,path", [("openai", "/v1/chat/completions"), ("openrouter", "/r/chat/completions"), ("gemini", "/m/{}:generateContent")])
def test_the_other_cloud_services(folder, tmp_path, monkeypatch, cloud, provider, path):
    url, seen = cloud
    monkeypatch.setenv("LASDA_API_KEY", "k")
    call = (f"_CLOUD_URL[{provider!r}] = {url + path!r}\nlasda_text('T1', analysis_data, 'comment', method='llm', question='q', model='some/model', "
            f"options={{'provider': {provider!r}}})")
    log, tables = _run(folder, tmp_path / "w", "_ask_model = _real_ask\n" + call)
    assert pd.read_csv(tables / "t1_themes.csv").set_index("theme")["texts"]["Parcels"] == pd.read_csv(folder / "comments.csv")["comment"].str.contains("parcel").sum()
    head = {k.lower(): v for k, v in seen[-1][1].items()}
    assert head.get("x-goog-api-key" if provider == "gemini" else "authorization") in ("k", "Bearer k") and "temperature" not in seen[-1][2]


def test_which_tables_a_cloud_model_may_read(folder):
    names = ("t1_themes", "t1_by_plan", "t1_checks", "t1_quotes", "t1_anything", "h1_model")
    may = lambda x, w: [n for n in names if texts.table_for_model(n, {"text": [{"id": "T1", **x}]}, w)]   # noqa: E731
    assert may({"method": "classifier"}, CLOUD) == ["t1_themes", "t1_by_plan", "t1_checks", "h1_model"]
    assert may({"method": "custom"}, CLOUD) == ["h1_model"]
    assert may({"method": "llm", "provider": "anthropic"}, CLOUD) == may({"method": "custom"}, CFG) == list(names)
    assert may({"method": "llm", "provider": "ollama"}, CLOUD) == ["t1_themes", "t1_by_plan", "t1_checks", "h1_model"]
    prof = profiler.profile(folder, ["comments.csv"])
    assert "parcel" not in profiler.profile_for_prompt(prof, False) and "parcel" in profiler.profile_for_prompt(prof, True)


def test_config_keeps_text_items(tmp_path):
    plan = engine.normalize_plan({"text": [{"id": "T1", "question": "Which themes?", "variables": ["comment"], "method": "classifier", "model": "a/b",
                                            "themes": ["Price: cost, fees", "Staff"], "group_by": "plan", "several": False, "n_themes": 4}]})
    f = tmp_path / "c.docx"
    analysis_info.build(f, {"analysis_name": "T", "plan": plan})
    assert engine.normalize_plan(analysis_info.parse(f)["plan"])["text"] == plan["text"]


def test_only_what_the_researcher_asked_becomes_an_instruction(folder, monkeypatch):
    raw = {"charts": [{"id": "C1", "question": "Bar chart of plan", "suggested": False}], "instruction_notes": ["Use age groups instead of age.", "Use a chi-square test for the association between plan and region.",
                                 "The text analysis segments comments by plan."]}
    _, out = refine(folder, monkeypatch, "Themes in comment. Please use age groups instead of age", raw)
    assert out["plan"]["notes"] == ["Use age groups instead of age."] and not out["plan"]["charts"][0]["enabled"]
    _, out = refine(folder, monkeypatch, "Bar chart of plan", raw)
    assert out["plan"]["charts"][0]["enabled"]


def test_a_section_that_changes_the_data_gets_its_own_copy():
    body = "# Summary: x\nimport os\nanalysis_data = analysis_data[analysis_data['a'] > 1]\nprint(analysis_data.shape)\n"
    new = engine._own_copy(body, ["analysis_data"], "T1")
    space = {"analysis_data": pd.DataFrame({"a": [1, 2]})}
    exec(new, space)
    assert len(space["analysis_data"]) == 2 and len(space["t1_data"]) == 1 and new.startswith("# Summary")
    same = "x = analysis_data[analysis_data['a'] == 1]\n"
    assert engine._own_copy(same, ["analysis_data"], "C1") == same


# ---------- packages ----------

def test_extra_packages_are_downloaded_when_the_code_needs_them(monkeypatch):
    got = []
    monkeypatch.setattr(packages, "_missing", lambda lang, mods: [] if got else sorted(m for m in mods if m in ("seaborn", "madeupthing", "umap")))
    monkeypatch.setattr(packages, "_install_python", lambda job, names: (got.extend(names), (True, ""))[1])
    need = lambda code, words="": packages.ensure(Job("t"), "python", code, words)   # noqa: E731
    assert "does not know" in need("import madeupthing") and not got      # models invent names; strangers register them
    assert need("import seaborn as sns\nimport umap") == "" and got == ["seaborn", "umap-learn"]
    got.clear()
    assert need("import madeupthing", "Please use madeupthing for this") == "" and got == ["madeupthing"]


def test_what_a_script_needs():
    assert packages.imports("python", "import os\nfrom sklearn.x import y\nimport matplotlib.pyplot as plt") == {"sklearn", "matplotlib"}
    assert packages.imports("python", "\nlasda_text('T1', d, 'c', method='classifier', x=1)") == {"sklearn", "torch", "transformers"}
    assert packages.imports("r", "library(dplyr)\nstats::sd(x)\nstringr::str_trim(x) # library(foo)") == {"dplyr", "stringr"}
    assert codegen.forbidden_calls("python", "import openai") and codegen.forbidden_calls("python", "pip install x")
    assert not codegen.forbidden_calls("python", "model.eval()  # replicate the test")


def test_the_prompt_says_packages_may_be_used():
    for lang in ("python", "r", "stata"):
        text = prompts.CODE_SYSTEM + prompts.LANG_RULES[lang]
        assert "do not install" not in text.lower() and "never install" not in text.lower()
    assert "LASDA downloads the relevant package" in prompts.lang_rules("python", {"kind": "prepare"})
