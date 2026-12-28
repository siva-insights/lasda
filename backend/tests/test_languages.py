"""The language the model answers in: the rule in the prompts, digits of other scripts in the number checks, and the
page's list matching languages.py.

How the languages were chosen (TRACKER.md has the results): the same question, typed in each language, went through
Ask your data with qwen2.5-coder:7b on real data (the code ran); then the step was explained in that language. A language
is offered when the step ran, the answer and the explanation were in that language and script, and their numbers were
the computed ones."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lasda_core import ask, languages  # noqa: E402


def test_the_rule_is_added_only_for_other_languages():
    assert languages.instruction("en") == "" and languages.instruction("") == "" and languages.instruction("xx") == ""
    rule = languages.instruction("ja")
    assert "Japanese (日本語)" in rule and "digits 0-9" in rule
    assert languages.instruction("ta") == ""   # tested and left out: the model's Tamil was not good enough
    code_prompt = ask.system_for("python", "ar")
    assert "Write the Title, the Why and the Answer sentence in Arabic" in code_prompt and "'Answer:' in English" in code_prompt
    assert "Keep chart titles and axis labels in English" in code_prompt                      # right-to-left: charts cannot shape it
    assert "Keep chart titles" not in ask.system_for("python", "ja")
    assert ask.system_for("python", "en") == ask.system_for("python")


def test_digits_of_other_scripts_are_checked_like_0_to_9():
    assert languages.ascii_digits("٣٫٨٦ و ৫.৬৩ और ३") == "3٫86 و 5.63 और 3"
    printed = "difference: 5.63\nAnswer: الفرق 5.63 نقطة"
    assert ask.unchecked_numbers("الفرق ٥.٦٣ نقطة", printed, [], "") == []           # the same number, in Arabic digits
    assert ask.unchecked_numbers("الفرق ٩.٩٩ نقطة", printed, [], "") == ["9.99"]     # a number the code did not compute


def test_the_page_offers_exactly_the_tested_languages():
    page = (Path(__file__).resolve().parents[2] / "index.html").read_text()
    m = re.search(r"const REPLY_LANGS = \[(.*?)\];", page)
    codes = re.findall(r'\["(\w+)", "', m.group(1))
    assert codes == [c for c, *_ in languages.LANGUAGES] and codes[0] == "en"
    assert 'id="replyLang"' in page and 'id="askReplyLang"' in page and "reply_language: replyLang()" in page


def test_numbers_written_in_other_ways_are_recognised():
    step = {"status": "ok", "printed": "t = 3.8587, p = 8.249e-05\nmeans 67.39 61.76", "outputs": [], "question": "sleep 7", "why": ""}
    assert ask._explain_unchecked("t von 3,86, p 0.0000825, Mittel 67,39 und 85,60; 1,250 Studenten", step) == ["85,60", "1,250"]
    assert "from scipy import stats" in ask.setup_code({"datasets": []}, [], "/tmp")
