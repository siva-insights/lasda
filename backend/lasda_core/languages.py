"""The language the model writes in (Ask your data, Bunny, the report text). The user can also type in it.

Ordered by how many people speak them (first and second language; Ethnologue 2025: the top ten are firm, the order below
them is approximate). Only languages in which the default local model (qwen2.5-coder:7b) wrote correct, fluent answers in
LASDA's own test are offered (tests/test_languages.py lists the test; TRACKER.md has the results). LASDA's buttons, labels
and headings stay in English for now.
"""
import re
import unicodedata

# code, English name, name in the language itself, writing direction. Tested and left out for now (qwen2.5-coder:7b wrote
# repetitive, garbled or self-contradicting text): Hindi, Bengali, Urdu, Marathi, Telugu, Tamil, Swahili, Filipino, Thai.
LANGUAGES = [
    ("en", "English", "English", "ltr"),
    ("zh", "Chinese (Simplified)", "简体中文", "ltr"),
    ("es", "Spanish", "Español", "ltr"),
    ("ar", "Arabic", "العربية", "rtl"),
    ("fr", "French", "Français", "ltr"),
    ("pt", "Portuguese", "Português", "ltr"),
    ("ru", "Russian", "Русский", "ltr"),
    ("id", "Indonesian", "Bahasa Indonesia", "ltr"),
    ("de", "German", "Deutsch", "ltr"),
    ("ja", "Japanese", "日本語", "ltr"),
    ("vi", "Vietnamese", "Tiếng Việt", "ltr"),
    ("tr", "Turkish", "Türkçe", "ltr"),
    ("ko", "Korean", "한국어", "ltr"),
    ("fa", "Persian", "فارسی", "rtl"),
    ("it", "Italian", "Italiano", "ltr"),
    ("pl", "Polish", "Polski", "ltr"),
    ("nl", "Dutch", "Nederlands", "ltr"),
]
BY_CODE = {c: (en, native, d) for c, en, native, d in LANGUAGES}


def name(code):
    return BY_CODE.get(code or "en", BY_CODE["en"])[0]


def instruction(code):
    """The rule added to the model's prompt; nothing for English."""
    if not code or code == "en" or code not in BY_CODE:
        return ""
    en, native, _ = BY_CODE[code]
    return (f"Write every sentence for the reader in {en} ({native}). Keep variable names, column names, group names and "
            f"code exactly as they are. Write numbers exactly as the results show them: the digits 0-9 and a decimal point.")


def ascii_digits(text):
    """Digits of any script (٣, ३, ৩) as 0-9, so that the number checks see them."""
    return re.sub(r"\d", lambda m: str(unicodedata.digit(m.group(), 0)), text or "")
