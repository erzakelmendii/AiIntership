import re

URL_RE = r"http\S+|www\.\S+"
EMAIL_RE = r"\S+@\S+"
NONALNUM_RE = r"[^a-z0-9\s]"

def clean_text(s: str) -> str:
    """Basic text cleaning: lowercase, remove urls, emails, and special chars."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(URL_RE, " ", s)
    s = re.sub(EMAIL_RE, " ", s)
    s = re.sub(NONALNUM_RE, " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
