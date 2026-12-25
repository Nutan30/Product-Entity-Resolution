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


GENERIC_BRAND_WORDS = {
    "software", "inc", "corp", "corporation", "ltd", "llc", "co", "company",
}


def brand_key(manufacturer):
    """Strip generic corporate suffixes from a cleaned manufacturer string."""
    if not isinstance(manufacturer, str):
        return ""
    words = [w for w in manufacturer.split() if w not in GENERIC_BRAND_WORDS]
    return " ".join(words)


def normalize_catalogs(amazon_clean, google_clean):
    """Add normalized names and extracted brand keys to cleaned catalogs."""
    amazon = amazon_clean.copy()
    google = google_clean.copy()
    for col in ("name_clean", "desc_clean", "manu_clean"):
        amazon[col] = amazon[col].fillna("").astype(str)
        google[col] = google[col].fillna("").astype(str)

    amazon["brand_key"] = amazon["manu_clean"].apply(brand_key)
    candidates = sorted(
        {c for c in set(amazon["manu_clean"]) | set(amazon["brand_key"]) if len(c) >= 3},
        key=len,
        reverse=True,
    )

    def find_brand(name):
        for candidate in candidates:
            if name.startswith(candidate + " "):
                return brand_key(candidate)
        return ""

    google["brand_found"] = google["name_clean"].apply(find_brand)
    own_brand = google["manu_clean"].apply(brand_key)
    google["brand_final"] = own_brand.where(own_brand != "", google["brand_found"])
    amazon["name_norm"] = amazon["name_clean"].apply(normalize_text)
    google["name_norm"] = google["name_clean"].apply(normalize_text)
    return amazon, google