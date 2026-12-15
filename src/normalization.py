import re

def get_numbers(text):
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)
def get_model_codes(text):
    return re.findall(r"\b(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{2,}\b", text)
  
def fix_versions(text):
    return re.sub(r"\bv\s?(\d)", r"\1", text)

def drop_dot_zero(text):
    return re.sub(r"(\d)\.0\b", r"\1", text)

roman_map = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7",
             "viii": "8", "ix": "9", "xi": "11", "xii": "12"}


def fix_thousands(text):
    return re.sub(r"(?<=\d) (?=000\b)", "", text)

def fix_roman(text):
    words = text.split()
    words = [roman_map.get(w, w) for w in words]
    
    return " ".join(words)

def major_numbers(text):
    # "11.2" becomes "11"
    return [n.split(".")[0] for n in get_numbers(text)]   


replace_map = {
    "win": "windows",
    "pro": "professional",
    "prof": "professional",
    "std": "standard",
    "upg": "upgrade",
    "upgrad": "upgrade",
    "prem": "premium",
    "macintosh": "mac",
    "dlx": "deluxe",
}


stop_words = ["for", "the", "and", "user", "inc", "version", "edition", "software",
              "jewel", "case", "jc", "dvd", "rom", "cd",
              "r", "v", "tm"]


def normalize_text(text, stops=None):
    if stops is None:
        stops = stop_words
    text = fix_versions(text)
    text = drop_dot_zero(text)
    text = fix_thousands(text)
    text = fix_roman(text)
    words = text.split()
    words = [replace_map.get(w, w) for w in words]
    words = [w for w in words if w not in stops]
    return " ".join(words)