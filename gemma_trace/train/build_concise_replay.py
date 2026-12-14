#!/usr/bin/env python3
"""Build concise General Replay rows for Gemma-TRACE v4.5-Lean (400 pilot / 1,600 full).

Enforces 5 equal replay slices:
  1. instruction_following (IF)
  2. knowledge
  3. math
  4. inline_tool_calls (literal native Gemma 4 tool syntax; NO tools_field on VLM path)
  5. clean_vqa (non-spatial CC0/CC-BY real or procedural VQA; strictly zero MS-COCO/Flickr/ADE20K/Omni3D
     and hard regex enforcement against spatial wording)

Enforces a strict concise assistant completion cap (<= 32 tokens per replay answer) so 20% replay
never consumes >35% of total supervised token gradient.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageOps
from tokenizers import Tokenizer
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None  # type: ignore[assignment]

REPLAY_SLICES: tuple[str, ...] = (
    "instruction_following",
    "knowledge",
    "math",
    "inline_tool_calls",
    "clean_vqa",
)
PILOT_REPLAY_ROWS = 400
FULL_REPLAY_ROWS = 1600
DEFAULT_MAX_COMPLETION_TOKENS = 32

# Strictly banned vision corpora (non-CC0/CC-BY, spatial benchmark contamination, or forbidden datasets).
FORBIDDEN_VQA_SOURCES: tuple[str, ...] = (
    "ms-coco",
    "mscoco",
    "coco",
    "flickr",
    "flickr8k",
    "flickr30k",
    "ade20k",
    "omni3d",
    "sunrgbd",
    "scannet",
    "nyu_depth",
    "3dsrbench",
    "cv-bench",
    "blink",
    "visualgenome",
    "visual_genome",
    "visual-genome",
    "hssd",
    "co3d",
    "megadepth",
    "arkitscenes",
    "arkit_scenes",
    "dl3dv",
    "nuscenes",
    "nu_scenes",
    "spair",
)
FORBIDDEN_SOURCE_RE = re.compile(
    r"(?:^|[^a-z])(?:ms[-_]?coco|"
    + "|".join(re.escape(s) for s in FORBIDDEN_VQA_SOURCES)
    + r")(?:\d+|[-_]?v?\d+k?)?(?:$|[^a-z])",
    re.IGNORECASE,
)
ALLOWED_REPLAY_LICENSES: frozenset[str] = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"})

# Hard spatial-wording regex that MUST NEVER survive in clean_vqa prompts or answers.
SPATIAL_FORBIDDEN_RE = re.compile(
    r"\b(left|right|front|behind|closer|farther|nearest|higher|lower|above|below|occlud\w*|occlus\w*|viewpoint|camera)\b",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<\|channel>thought\r?\n.*?<channel\|>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<\|channel>thought\r?\n.*$", re.DOTALL)
_TOOL_DECL_BLOCK_RE = re.compile(r"<\|tool>declaration:.*?<tool\|>", re.DOTALL)
_TOOL_DECL_NAME_RE = re.compile(r"<\|tool>declaration:(\w+)\{")
_WORD_ALNUM_RE = re.compile(r"[a-z0-9]+")

# Native Gemma 4 quote delimiter used by chat_template.jinja.
_GEMMA4_Q = '<|"|>'
_WORD_OR_PUNCT_RE = re.compile(r'<\|tool_call>|<tool_call\|>|<\|tool>|<tool\|>|<\|"\|>|<\|turn>|<turn\|>|\w+|[^\w\s]')

# 90 chemical elements strictly disjoint from general_check.py (excludes Carbon, Nitrogen, Potassium, Iron, Gold, Mercury).
# Symbol + atomic number => 180 distinct factual Q&A items.
_ELEMENTS: tuple[tuple[str, str, int], ...] = (
    ("Hydrogen", "H", 1),
    ("Helium", "He", 2),
    ("Lithium", "Li", 3),
    ("Beryllium", "Be", 4),
    ("Boron", "B", 5),
    ("Oxygen", "O", 8),
    ("Fluorine", "F", 9),
    ("Neon", "Ne", 10),
    ("Sodium", "Na", 11),
    ("Magnesium", "Mg", 12),
    ("Aluminum", "Al", 13),
    ("Silicon", "Si", 14),
    ("Phosphorus", "P", 15),
    ("Sulfur", "S", 16),
    ("Chlorine", "Cl", 17),
    ("Argon", "Ar", 18),
    ("Calcium", "Ca", 20),
    ("Scandium", "Sc", 21),
    ("Titanium", "Ti", 22),
    ("Vanadium", "V", 23),
    ("Chromium", "Cr", 24),
    ("Manganese", "Mn", 25),
    ("Cobalt", "Co", 27),
    ("Nickel", "Ni", 28),
    ("Copper", "Cu", 29),
    ("Zinc", "Zn", 30),
    ("Gallium", "Ga", 31),
    ("Germanium", "Ge", 32),
    ("Arsenic", "As", 33),
    ("Selenium", "Se", 34),
    ("Bromine", "Br", 35),
    ("Krypton", "Kr", 36),
    ("Rubidium", "Rb", 37),
    ("Strontium", "Sr", 38),
    ("Yttrium", "Y", 39),
    ("Zirconium", "Zr", 40),
    ("Niobium", "Nb", 41),
    ("Molybdenum", "Mo", 42),
    ("Technetium", "Tc", 43),
    ("Ruthenium", "Ru", 44),
    ("Rhodium", "Rh", 45),
    ("Palladium", "Pd", 46),
    ("Silver", "Ag", 47),
    ("Cadmium", "Cd", 48),
    ("Indium", "In", 49),
    ("Tin", "Sn", 50),
    ("Antimony", "Sb", 51),
    ("Tellurium", "Te", 52),
    ("Iodine", "I", 53),
    ("Xenon", "Xe", 54),
    ("Cesium", "Cs", 55),
    ("Barium", "Ba", 56),
    ("Lanthanum", "La", 57),
    ("Cerium", "Ce", 58),
    ("Praseodymium", "Pr", 59),
    ("Neodymium", "Nd", 60),
    ("Promethium", "Pm", 61),
    ("Samarium", "Sm", 62),
    ("Europium", "Eu", 63),
    ("Gadolinium", "Gd", 64),
    ("Terbium", "Tb", 65),
    ("Dysprosium", "Dy", 66),
    ("Holmium", "Ho", 67),
    ("Erbium", "Er", 68),
    ("Thulium", "Tm", 69),
    ("Ytterbium", "Yb", 70),
    ("Lutetium", "Lu", 71),
    ("Hafnium", "Hf", 72),
    ("Tantalum", "Ta", 73),
    ("Tungsten", "W", 74),
    ("Rhenium", "Re", 75),
    ("Osmium", "Os", 76),
    ("Iridium", "Ir", 77),
    ("Platinum", "Pt", 78),
    ("Thallium", "Tl", 81),
    ("Lead", "Pb", 82),
    ("Bismuth", "Bi", 83),
    ("Polonium", "Po", 84),
    ("Astatine", "At", 85),
    ("Radon", "Rn", 86),
    ("Francium", "Fr", 87),
    ("Radium", "Ra", 88),
    ("Actinium", "Ac", 89),
    ("Thorium", "Th", 90),
    ("Uranium", "U", 92),
    ("Plutonium", "Pu", 94),
    ("Americium", "Am", 95),
    ("Curium", "Cm", 96),
    ("Californium", "Cf", 98),
    ("Oganesson", "Og", 118),
)

# 86 country-capital pairs strictly disjoint from general_check.py (excludes Japan, Australia, France, Brazil).
_CAPITALS: tuple[tuple[str, str], ...] = (
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Portugal", "Lisbon"),
    ("Netherlands", "Amsterdam"),
    ("Belgium", "Brussels"),
    ("Switzerland", "Bern"),
    ("Austria", "Vienna"),
    ("Poland", "Warsaw"),
    ("Czechia", "Prague"),
    ("Hungary", "Budapest"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Iceland", "Reykjavik"),
    ("Ireland", "Dublin"),
    ("United Kingdom", "London"),
    ("Greece", "Athens"),
    ("Turkey", "Ankara"),
    ("Egypt", "Cairo"),
    ("Morocco", "Rabat"),
    ("Kenya", "Nairobi"),
    ("Ethiopia", "Addis Ababa"),
    ("Nigeria", "Abuja"),
    ("Ghana", "Accra"),
    ("Senegal", "Dakar"),
    ("Tanzania", "Dodoma"),
    ("Canada", "Ottawa"),
    ("United States", "Washington, D.C."),
    ("Mexico", "Mexico City"),
    ("Argentina", "Buenos Aires"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Colombia", "Bogota"),
    ("Ecuador", "Quito"),
    ("Uruguay", "Montevideo"),
    ("Paraguay", "Asuncion"),
    ("Bolivia", "Sucre"),
    ("China", "Beijing"),
    ("South Korea", "Seoul"),
    ("India", "New Delhi"),
    ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"),
    ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"),
    ("Malaysia", "Kuala Lumpur"),
    ("Philippines", "Manila"),
    ("Singapore", "Singapore"),
    ("New Zealand", "Wellington"),
    ("Russia", "Moscow"),
    ("Ukraine", "Kyiv"),
    ("Romania", "Bucharest"),
    ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"),
    ("Serbia", "Belgrade"),
    ("Slovakia", "Bratislava"),
    ("Slovenia", "Ljubljana"),
    ("Estonia", "Tallinn"),
    ("Latvia", "Riga"),
    ("Lithuania", "Vilnius"),
    ("Georgia", "Tbilisi"),
    ("Armenia", "Yerevan"),
    ("Azerbaijan", "Baku"),
    ("Kazakhstan", "Astana"),
    ("Uzbekistan", "Tashkent"),
    ("Mongolia", "Ulaanbaatar"),
    ("Nepal", "Kathmandu"),
    ("Sri Lanka", "Sri Jayawardenepura Kotte"),
    ("Saudi Arabia", "Riyadh"),
    ("United Arab Emirates", "Abu Dhabi"),
    ("Qatar", "Doha"),
    ("Jordan", "Amman"),
    ("Oman", "Muscat"),
    ("Tunisia", "Tunis"),
    ("Cyprus", "Nicosia"),
    ("Malta", "Valletta"),
    ("Luxembourg", "Luxembourg"),
    ("Andorra", "Andorra la Vella"),
    ("Monaco", "Monaco"),
    ("San Marino", "San Marino"),
    ("Liechtenstein", "Vaduz"),
    ("Panama", "Panama City"),
    ("Costa Rica", "San Jose"),
    ("Jamaica", "Kingston"),
)

# 99 concise general-knowledge facts strictly disjoint in both facts AND 4-grams from general_check.py.
_EXTRA_FACTS: tuple[tuple[str, str], ...] = (
    ("SI measurement unit for energy?", "joule"),
    ("SI measurement unit for power?", "watt"),
    ("SI measurement unit for frequency?", "hertz"),
    ("SI measurement unit for pressure?", "pascal"),
    ("SI measurement unit for electric charge?", "coulomb"),
    ("SI measurement unit for electric current?", "ampere"),
    ("SI measurement unit for electric potential?", "volt"),
    ("SI measurement unit for capacitance?", "farad"),
    ("SI measurement unit for magnetic flux density?", "tesla"),
    ("SI measurement unit for inductance?", "henry"),
    ("SI measurement unit for luminous flux?", "lumen"),
    ("SI measurement unit for luminous intensity?", "candela"),
    ("SI measurement unit for thermodynamic temperature?", "kelvin"),
    ("SI measurement unit for substance amount?", "mole"),
    ("SI measurement unit for magnetic flux?", "weber"),
    ("SI measurement unit for illuminance?", "lux"),
    ("SI measurement unit for radioactive activity?", "becquerel"),
    ("Most massive planet orbiting our Sun?", "Jupiter"),
    ("Planet nicknamed the Red Planet?", "Mars"),
    ("Gas giant famous for bright icy rings?", "Saturn"),
    ("Ice giant tilted roughly 98 degrees sideways?", "Uranus"),
    ("Nearest star to planet Earth?", "The Sun"),
    ("Spiral galaxy containing planet Earth?", "Milky Way"),
    ("Biggest natural satellite orbiting Saturn?", "Titan"),
    ("Biggest natural satellite orbiting Jupiter?", "Ganymede"),
    ("Biggest natural satellite orbiting Neptune?", "Triton"),
    ("Icy Jovian moon harboring a subsurface sea?", "Europa"),
    ("Gas absorbed by green plants during photosynthesis?", "Carbon dioxide"),
    ("Double-helix molecule encoding cellular heredity?", "DNA"),
    ("Count of chambers inside a human heart?", "4"),
    ("Universal red-cell donor blood type?", "O negative"),
    ("Green pigment powering plant photosynthesis?", "Chlorophyll"),
    ("Molecular formula representing liquid water?", "H2O"),
    ("Molecular formula representing methane gas?", "CH4"),
    ("Molecular formula representing ammonia gas?", "NH3"),
    ("Molecular formula representing atmospheric ozone?", "O3"),
    ("Molecular formula representing carbon dioxide?", "CO2"),
    ("Molecular formula representing sulfuric acid?", "H2SO4"),
    ("Molecular formula representing simple glucose?", "C6H12O6"),
    ("Absolute zero expressed in Celsius (two decimals)?", "-273.15"),
    ("Exact vacuum light speed (meters per second)?", "299792458"),
    ("Softest reference mineral rated 1 by Mohs?", "Talc"),
    ("Longest river flowing through northeastern Africa?", "Nile"),
    ("Biggest desert worldwide counting polar regions?", "Antarctica"),
    ("Biggest hot sand desert across northern Africa?", "Sahara"),
    ("Highest Himalayan peak above sea level?", "Mount Everest"),
    ("Continent containing more sovereign nations than any other?", "Africa"),
    ("Smallest sovereign state globally by land area?", "Vatican City"),
    ("Calendar year when World War II ended?", "1945"),
    ("Calendar year Tim Berners-Lee invented the Web?", "1989"),
    ("Calendar year the Berlin Wall fell?", "1989"),
    ("Calendar year English barons sealed Magna Carta?", "1215"),
    ("Ancient Greek poet credited with 'The Odyssey'?", "Homer"),
    ("English playwright who authored 'Hamlet'?", "William Shakespeare"),
    ("American novelist who authored 'Moby-Dick'?", "Herman Melville"),
    ("Dutch artist who painted 'The Starry Night'?", "Vincent van Gogh"),
    ("Spanish artist who painted 'Guernica'?", "Pablo Picasso"),
    ("German composer of Symphony No. 9 in D minor?", "Ludwig van Beethoven"),
    ("Venetian composer of 'The Four Seasons'?", "Antonio Vivaldi"),
    ("Physicist who formulated general relativity?", "Albert Einstein"),
    ("Bacteriologist who discovered penicillin in 1928?", "Alexander Fleming"),
    ("Naturalist who authored 'On the Origin of Species'?", "Charles Darwin"),
    ("Two-time Nobel laureate who pioneered radioactivity?", "Marie Curie"),
    ("Mathematician celebrated for the first computer algorithm?", "Ada Lovelace"),
    ("Mathematician who formalized the Turing machine?", "Alan Turing"),
    ("Linear structure following Last-In First-Out order?", "Stack"),
    ("Linear structure following First-In First-Out order?", "Queue"),
    ("Expected average lookup Big-O for hash tables?", "O(1)"),
    ("Worst-case sorting Big-O for merge sort?", "O(n log n)"),
    ("Worst-case sorting Big-O for naive quicksort?", "O(n^2)"),
    ("HTTP response status meaning OK?", "200"),
    ("HTTP response status meaning Internal Server Error?", "500"),
    ("HTTP response status meaning Forbidden?", "403"),
    ("Standard TCP port assigned to HTTPS?", "443"),
    ("Standard TCP port assigned to HTTP?", "80"),
    ("Standard TCP port assigned to SSH?", "22"),
    ("Standard TCP port assigned to SMTP?", "25"),
    ("Standard TCP port assigned to FTP control?", "21"),
    ("Standard UDP/TCP port assigned to DNS?", "53"),
    ("Bit width of an IPv4 address?", "32"),
    ("Bit width of an IPv6 address?", "128"),
    ("Radix used by hexadecimal notation?", "16"),
    ("Radix used by binary notation?", "2"),
    ("Radix used by octal notation?", "8"),
    ("Exact integer equal to 2^10?", "1024"),
    ("Indentation-scoped language created by Guido van Rossum?", "Python"),
    ("Distributed VCS created by Linus Torvalds in 2005?", "Git"),
    ("SQL keyword deduplicating SELECT result rows?", "DISTINCT"),
    ("SQL clause filtering groups after GROUP BY?", "HAVING"),
    ("Edge count of a regular dodecagon?", "12"),
    ("Edge count of a regular nonagon?", "9"),
    ("Interior angle total (degrees) inside any triangle?", "180"),
    ("Full revolution angle measured in degrees?", "360"),
    ("Only prime integer divisible by 2?", "2"),
    ("Smallest odd prime integer?", "3"),
    ("Total minutes inside one 24-hour day?", "1440"),
    ("Total seconds inside one standard hour?", "3600"),
    ("Total calendar days during a leap year?", "366"),
    ("Official currency circulating in Britain?", "Pound sterling"),
)

_IF_WORDS: tuple[str, ...] = (
    "amber",
    "basil",
    "cedar",
    "delta",
    "ember",
    "fjord",
    "grain",
    "hazel",
    "ivory",
    "juniper",
    "kelp",
    "linen",
    "maple",
    "nectar",
    "olive",
    "pebble",
    "quartz",
    "river",
    "saffron",
    "timber",
    "umber",
    "velvet",
    "willow",
    "xenon",
    "yarrow",
    "zephyr",
    "acorn",
    "birch",
    "coral",
    "dusk",
    "flint",
    "grove",
    "harbor",
    "indigo",
    "jasper",
    "lantern",
    "meadow",
    "nutmeg",
    "orchid",
    "pine",
)

_CITIES: tuple[str, ...] = (
    "Tokyo",
    "Zurich",
    "Boston",
    "Seoul",
    "Lisbon",
    "Vienna",
    "Osaka",
    "Dublin",
    "Prague",
    "Ottawa",
    "Munich",
    "Austin",
    "Denver",
    "Seattle",
    "Taipei",
    "Kyoto",
    "Milan",
    "Geneva",
    "Oslo",
    "Helsinki",
    "Sydney",
    "Perth",
    "Madrid",
    "Porto",
    "Naples",
    "Basel",
    "Lyon",
    "Nice",
    "Kobe",
    "Nagoya",
    "Fukuoka",
    "Sapporo",
    "Bern",
    "Graz",
    "Turin",
    "Genoa",
    "Bilbao",
    "Malaga",
    "Cork",
    "Galway",
)

_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "SGD", "KRW", "SEK")
_TICKERS: tuple[str, ...] = (
    "AAPL",
    "GOOG",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "TSLA",
    "NFLX",
    "ORCL",
    "ADBE",
    "INTC",
    "QCOM",
    "CSCO",
    "AVGO",
    "SONY",
    "ASML",
    "SAP",
    "IBM",
    "UBER",
    "SHOP",
)
_BOOK_TOPICS: tuple[str, ...] = (
    "optics",
    "botany",
    "acoustics",
    "geology",
    "astronomy",
    "topology",
    "linguistics",
    "ceramics",
    "cartography",
    "ecology",
    "hydrology",
    "origami",
    "mycology",
    "meteorology",
    "thermodynamics",
    "combinatorics",
)
_LANG_CODES: tuple[str, ...] = ("es", "fr", "de", "ja", "ko", "it", "pt", "nl")
_FLIGHTS: tuple[str, ...] = (
    "NH106",
    "JL004",
    "UA837",
    "LH400",
    "BA117",
    "AF006",
    "SQ023",
    "KE081",
    "LX014",
    "KL641",
    "AC001",
    "QF011",
    "CX840",
    "BR032",
    "IB6251",
    "AY005",
)
_UNIT_PAIRS: tuple[tuple[str, str], ...] = (
    ("km", "mi"),
    ("kg", "lb"),
    ("cm", "in"),
    ("m", "ft"),
    ("l", "gal"),
    ("c", "f"),
    ("g", "oz"),
    ("kw", "hp"),
)
_VQA_COLORS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("crimson", (200, 42, 54)),
    ("cobalt", (42, 92, 204)),
    ("emerald", (38, 158, 92)),
    ("amber", (222, 156, 30)),
    ("violet", (128, 62, 186)),
    ("teal", (32, 148, 152)),
    ("coral", (226, 102, 76)),
    ("navy", (30, 52, 118)),
    ("olive", (118, 134, 42)),
    ("magenta", (192, 46, 142)),
)
_VQA_SHAPES: tuple[str, ...] = ("circle", "square", "triangle", "hexagon")


def contains_spatial_terms(text: str) -> list[str]:
    """Return all forbidden spatial keywords found in text."""
    return [m.group(0) for m in SPATIAL_FORBIDDEN_RE.finditer(text)]


def strip_spatial_terms(text: str) -> str:
    """Hard-strip all forbidden spatial keywords and collapse extra whitespace."""
    cleaned = SPATIAL_FORBIDDEN_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def validate_vqa_source(source: str, license_id: str) -> None:
    """Fail-closed validation blocking MS-COCO/Flickr/ADE20K/Omni3D and non-allowlisted licenses."""
    if not source or not source.strip():
        raise ValueError("VQA replay row must declare a non-empty source")
    if FORBIDDEN_SOURCE_RE.search(source):
        raise ValueError(f"Forbidden VQA replay source blocked: {source!r}")
    if license_id not in ALLOWED_REPLAY_LICENSES:
        raise ValueError(
            f"Unsupported replay license {license_id!r} for source {source!r}; "
            f"allowed={sorted(ALLOWED_REPLAY_LICENSES)}"
        )


def count_completion_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    """Count exact Gemma 4 tokens when tokenizer is provided, else conservative word/punct count."""
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(_WORD_OR_PUNCT_RE.findall(text))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_gemma4_tool_decl(
    name: str,
    description: str,
    properties: dict[str, tuple[str, str]],
    required: list[str],
) -> str:
    """Render exact native Gemma 4 tool declaration matching chat_template.jinja."""
    q = _GEMMA4_Q
    prop_parts = []
    for k in sorted(properties):
        p_type, p_desc = properties[k]
        prop_parts.append(f"{k}:{{description:{q}{p_desc}{q},type:{q}{p_type.upper()}{q}}}")
    req_str = ",".join(f"{q}{r}{q}" for r in required)
    return (
        f"<|tool>declaration:{name}{{description:{q}{description}{q},"
        f"parameters:{{properties:{{{','.join(prop_parts)}}},required:[{req_str}],type:{q}OBJECT{q}}}}}<tool|>"
    )


def _format_gemma4_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Render exact native Gemma 4 tool call matching chat_template.jinja (dictsort keys)."""
    q = _GEMMA4_Q
    parts = []
    for k in sorted(arguments):
        v = arguments[k]
        if isinstance(v, bool):
            rendered = "true" if v else "false"
        elif isinstance(v, (int, float)):
            rendered = str(v)
        else:
            rendered = f"{q}{v}{q}"
        parts.append(f"{k}:{rendered}")
    return f"<|tool_call>call:{name}{{{','.join(parts)}}}<tool_call|>"


_IF_MCQ_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")


def _make_nonspatial_if_mcq(
    target_letter: str,
    style: str,
    rng: random.Random,
    subkind: int,
) -> tuple[str, str]:
    """Generate one concise non-spatial 5-option MCQ row targeting an exact letter A-E."""
    target_idx = _IF_MCQ_LETTERS.index(target_letter)
    if subkind == 0:
        divisor = rng.choice((3, 4, 5, 6, 7, 8, 9, 11))
        gold_int = divisor * rng.randint(3, 28)
        distractors: list[int] = []
        while len(distractors) < 4:
            cand = rng.randint(12, 300)
            if cand % divisor != 0 and cand != gold_int and cand not in distractors:
                distractors.append(cand)
        values = [str(x) for x in distractors]
        values.insert(target_idx, str(gold_int))
        opts_str = " ".join(f"{ltr}. {val}" for ltr, val in zip(_IF_MCQ_LETTERS, values, strict=True))
        stem = f"Multiple of {divisor}? {opts_str}"
    elif subkind == 1:
        gold_word = rng.choice(_IF_WORDS)
        target_len = len(gold_word)
        other_words = [w for w in _IF_WORDS if len(w) != target_len]
        distractor_words = rng.sample(other_words, 4)
        values = list(distractor_words)
        values.insert(target_idx, gold_word)
        opts_str = " ".join(f"{ltr}. {val}" for ltr, val in zip(_IF_MCQ_LETTERS, values, strict=True))
        stem = f"Exact {target_len}-letter word? {opts_str}"
    elif subkind == 2:
        a = rng.randint(12, 85)
        b = rng.randint(13, 89)
        gold_sum = a + b
        offsets = rng.sample((-12, -9, -7, -5, -3, -2, 2, 3, 5, 7, 9, 12), 4)
        values = [str(gold_sum + off) for off in offsets]
        values.insert(target_idx, str(gold_sum))
        opts_str = " ".join(f"{ltr}. {val}" for ltr, val in zip(_IF_MCQ_LETTERS, values, strict=True))
        stem = f"Sum of {a} + {b}? {opts_str}"
    else:
        by_initial: dict[str, list[str]] = {}
        for w in _IF_WORDS:
            by_initial.setdefault(w[0].upper(), []).append(w)
        picked_initials = rng.sample(sorted(by_initial), 5)
        picked_words = [rng.choice(by_initial[ch]) for ch in picked_initials]
        gold_word = picked_words[0]
        target_ch = gold_word[0].upper()
        values = picked_words[1:]
        values.insert(target_idx, gold_word)
        opts_str = " ".join(f"{ltr}. {val}" for ltr, val in zip(_IF_MCQ_LETTERS, values, strict=True))
        stem = f"Word starting with '{target_ch}'? {opts_str}"

    if style == "bare_letter":
        return f"{stem} Bare letter only, no parentheses.", target_letter
    if style == "answer_prefix":
        return f"{stem} Format strictly as Answer: <LETTER>.", f"Answer: {target_letter}"
    raise ValueError(f"Unsupported non-spatial IF MCQ style: {style!r}")


def _make_nonspatial_plain_yes_no(want_yes: bool, rng: random.Random, subkind: int) -> tuple[str, str]:
    """Generate one concise non-spatial boolean IF row answering exact title-case 'Yes' or 'No'."""
    ans = "Yes" if want_yes else "No"
    if subkind == 0:
        divisor = rng.choice((3, 4, 5, 6, 7, 8, 9))
        if want_yes:
            num = divisor * rng.randint(4, 140)
        else:
            num = divisor * rng.randint(4, 140) + rng.randint(1, divisor - 1)
        return f"Divisibility check: is {num} a multiple of {divisor}? Plain Yes or No:", ans
    if subkind == 1:
        word = rng.choice(_IF_WORDS)
        if want_yes:
            ch = word[0].upper()
        else:
            ch = rng.choice([w[0].upper() for w in _IF_WORDS if w[0].lower() != word[0].lower()])
        return f"Initial check: does '{word}' start with '{ch}'? Plain Yes or No:", ans
    if subkind == 2:
        a = rng.randint(11, 95)
        b = rng.randint(11, 95)
        shown = a + b if want_yes else a + b + rng.choice((-7, -5, -3, -2, 2, 3, 5, 7))
        return f"Equality check: does {a} + {b} equal {shown}? Plain Yes or No:", ans
    word = rng.choice(_IF_WORDS)
    if want_yes:
        ch = rng.choice(sorted(set(word.lower())))
    else:
        ch = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c not in word.lower()])
    return f"Character check: does '{word}' contain '{ch}'? Plain Yes or No:", ans


def _generate_if_slice(n_rows: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate concise deterministic Instruction-Following replay rows (<= 24 tokens, 0 4-grams vs general_check).

    Explicitly balances three non-spatial format-drift-guard categories alongside structured IF diversity:
      1. Bare single-letter MCQ (`A`..`E`, no parentheses),
      2. `Answer: X` MCQ (`Answer: A`..`Answer: E`),
      3. Plain title-case `Yes` / `No`,
      4. Structured IF (alphabetize, minified JSON, initials, uppercase-dash, vowel tally, invert, YES/NO, KEY=val).
    """
    if n_rows >= 25:
        n_bare_mcq = max(5, (round(n_rows * 0.1875) // 5) * 5)
        n_ans_mcq = max(5, (round(n_rows * 0.1875) // 5) * 5)
        n_plain_yn = max(4, (round(n_rows * 0.20) // 2) * 2)
    else:
        n_bare_mcq = n_rows // 4
        n_ans_mcq = n_rows // 4
        n_plain_yn = (n_rows // 4 // 2) * 2
    n_structured = n_rows - n_bare_mcq - n_ans_mcq - n_plain_yn

    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def _append_unique(prompt: str, ans: str) -> bool:
        if prompt in seen_prompts:
            return False
        seen_prompts.add(prompt)
        rows.append(
            {
                "prompt": prompt,
                "answer": ans,
                "source": "procedural_cc0_instruction_following",
                "license": "CC0-1.0",
            }
        )
        return True

    # 1 & 2. Balanced A-E bare single-letter MCQ and `Answer: X` MCQ (0% spatial / 0% robot wording)
    for style, count in (("bare_letter", n_bare_mcq), ("answer_prefix", n_ans_mcq)):
        added = 0
        attempt = 0
        while added < count:
            target_letter = _IF_MCQ_LETTERS[added % len(_IF_MCQ_LETTERS)]
            prompt, ans = _make_nonspatial_if_mcq(target_letter, style, rng, attempt % 4)
            attempt += 1
            if _append_unique(prompt, ans):
                added += 1

    # 3. Balanced plain title-case `Yes` / `No` non-spatial boolean IF rows
    yn_added = 0
    yn_attempt = 0
    while yn_added < n_plain_yn:
        want_yes = (yn_added % 2) == 0
        prompt, ans = _make_nonspatial_plain_yes_no(want_yes, rng, (yn_added // 2 + yn_attempt) % 4)
        yn_attempt += 1
        if _append_unique(prompt, ans):
            yn_added += 1

    # 4. Structured IF diversity (retaining all 8 existing structured instruction formats)
    struct_added = 0
    idx = 0
    while struct_added < n_structured:
        kind = idx % 8
        idx += 1
        if kind == 0:
            w1, w2, w3 = rng.sample(_IF_WORDS, 3)
            prompt = f"Alphabetize [{w1}, {w2}, {w3}] separated by commas; concise string only."
            ans = ", ".join(sorted([w1, w2, w3]))
        elif kind == 1:
            word = rng.choice(_IF_WORDS)
            num = rng.randint(1, 99)
            prompt = f"Emit minified JSON holding keys 'tag'='{word}' and 'n'={num}; omit commentary."
            ans = json.dumps({"tag": word, "n": num})
        elif kind == 2:
            w1, w2, w3 = rng.sample(_IF_WORDS, 3)
            prompt = f"Concatenate capitalized initials of ({w1}, {w2}, {w3}); bare letters only."
            ans = f"{w1[0]}{w2[0]}{w3[0]}".upper()
        elif kind == 3:
            w1, w2 = rng.sample(_IF_WORDS, 2)
            prompt = f"Uppercase '{w1}' plus '{w2}' linked by '-'; omit surrounding prose."
            ans = f"{w1.upper()}-{w2.upper()}"
        elif kind == 4:
            word = rng.choice(_IF_WORDS)
            vowels = sum(1 for ch in word.lower() if ch in "aeiou")
            prompt = f"Tally vowels inside '{word}'; state bare count."
            ans = str(vowels)
        elif kind == 5:
            w1, w2, w3 = rng.sample(_IF_WORDS, 3)
            prompt = f"Invert sequence ({w1} {w2} {w3}) using '; ' delimiters."
            ans = f"{w3}; {w2}; {w1}"
        elif kind == 6:
            num = rng.randint(10, 999)
            is_even = num % 2 == 0
            prompt = f"Parity test: is {num} divisible by two? Emit YES or NO."
            ans = "YES" if is_even else "NO"
        else:
            key = rng.choice(["status", "mode", "code", "tier", "flag"])
            val = rng.choice(_IF_WORDS)
            prompt = f"Render tuple ({key}, {val}) as UPPERKEY=lowerval; emit bare line."
            ans = f"{key.upper()}={val.lower()}"

        if _append_unique(prompt, ans):
            struct_added += 1

    rng.shuffle(rows)
    return rows


def _generate_knowledge_slice(n_rows: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate concise deterministic factual Knowledge replay rows (<= 12 tokens, 0 4-grams vs general_check)."""
    pool: list[tuple[str, str]] = []
    for name, sym, z in _ELEMENTS:
        pool.append((f"Periodic-table abbreviation for {name}? Concise answer:", sym))
        pool.append((f"Proton count (Z) of {name}? Bare integer:", str(z)))
    for country, capital in _CAPITALS:
        pool.append((f"National capital of {country}? City name:", capital))
    for q, a in _EXTRA_FACTS:
        pool.append((f"{q} Concise answer:", a))

    rng.shuffle(pool)
    if n_rows > len(pool):
        raise ValueError(f"Requested {n_rows} unique knowledge rows, but pool has {len(pool)}")
    return [
        {
            "prompt": q,
            "answer": a,
            "source": "curated_cc0_knowledge",
            "license": "CC0-1.0",
        }
        for q, a in pool[:n_rows]
    ]


_GENERAL_CHECK_RESERVED_MATH: frozenset[str] = frozenset(
    {
        "37 * 24 + 19",
        "15% of 360",
        "gcd(84, 126)",
        "lcm(12, 18)",
        "1000 mod 7",
        "rect(14, 9)",
        "rect(9, 14)",
    }
)
NO_TOOL_REPLAY_SHARE = 0.15


def _generate_math_slice(n_rows: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate concise deterministic Math replay rows (exact short answers, 0 4-grams vs general_check)."""
    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    idx = 0
    while len(rows) < n_rows:
        kind = idx % 8
        idx += 1
        sig = ""
        if kind == 0:
            a, b, c = rng.randint(11, 89), rng.randint(6, 43), rng.randint(5, 75)
            sig = f"{a} * {b} + {c}"
            prompt = f"Evaluate ({a} x {b}) + {c}; bare integer:"
            ans = str(a * b + c)
        elif kind == 1:
            x = rng.randint(2, 35)
            a = rng.randint(2, 12)
            b = rng.randint(3, 50)
            rhs = a * x + b
            prompt = f"Find integer k satisfying {a}k + {b} = {rhs}; bare integer:"
            ans = str(x)
        elif kind == 2:
            pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
            base = rng.randint(2, 40) * 20
            sig = f"{pct}% of {base}"
            prompt = f"Calculate {pct} percent of {base}; bare integer:"
            ans = str((pct * base) // 100)
        elif kind == 3:
            g = rng.randint(2, 15)
            m1, m2 = rng.sample(range(2, 18), 2)
            a, b = g * m1, g * m2
            sig = f"gcd({min(a, b)}, {max(a, b)})"
            prompt = f"Greatest shared divisor of {a} & {b}; bare integer:"
            ans = str(math.gcd(a, b))
        elif kind == 4:
            a = rng.randint(4, 24)
            b = rng.randint(4, 24)
            sig = f"lcm({min(a, b)}, {max(a, b)})"
            prompt = f"Smallest shared multiple of {a} & {b}; bare integer:"
            ans = str(math.lcm(a, b))
        elif kind == 5:
            a = rng.randint(50, 499)
            m = rng.randint(5, 19)
            sig = f"{a} mod {m}"
            prompt = f"Remainder dividing {a} by {m}; bare integer:"
            ans = str(a % m)
        elif kind == 6:
            w = rng.randint(4, 45)
            h = rng.randint(4, 45)
            sig = f"rect({w}, {h})"
            prompt = f"Boundary perimeter around a {w}-by-{h} box; bare integer:"
            ans = str(2 * (w + h))
        else:
            c_deg = rng.choice([v * 5 for v in range(-10, 46) if v not in (0, 20)])
            f_deg = (c_deg * 9) // 5 + 32
            sig = f"c2f({c_deg})"
            prompt = f"Fahrenheit equivalent of {c_deg} C; bare integer:"
            ans = str(f_deg)

        if sig in _GENERAL_CHECK_RESERVED_MATH or prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        rows.append(
            {
                "prompt": prompt,
                "answer": ans,
                "source": "procedural_cc0_math",
                "license": "CC0-1.0",
            }
        )
    return rows


def _generate_inline_tool_slice(n_rows: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate concise inline native Gemma 4 tool-call replay rows (~85% calls, ~15% NO_TOOL abstentions)."""
    n_no_tool = max(1, round(n_rows * NO_TOOL_REPLAY_SHARE)) if n_rows >= 5 else 0
    n_calls = n_rows - n_no_tool

    decl_weather = _format_gemma4_tool_decl(
        "weather_check",
        "Fetch city forecast.",
        {"city": ("STRING", "City label."), "unit": ("STRING", "c or f.")},
        ["city", "unit"],
    )
    decl_fx = _format_gemma4_tool_decl(
        "fx_quote",
        "Exchange currency.",
        {"amt": ("NUMBER", "Sum."), "dst": ("STRING", "Dst code."), "src": ("STRING", "Src code.")},
        ["amt", "dst", "src"],
    )
    decl_stock = _format_gemma4_tool_decl(
        "stock_quote",
        "Query equity price.",
        {"sym": ("STRING", "Equity code.")},
        ["sym"],
    )
    decl_book = _format_gemma4_tool_decl(
        "book_search",
        "Query library catalog.",
        {"limit": ("INTEGER", "Cap."), "q": ("STRING", "Subject.")},
        ["limit", "q"],
    )
    decl_timer = _format_gemma4_tool_decl(
        "alarm_timer",
        "Schedule countdown.",
        {"label": ("STRING", "Tag."), "mins": ("INTEGER", "Minutes.")},
        ["label", "mins"],
    )
    decl_trans = _format_gemma4_tool_decl(
        "translate",
        "Render word abroad.",
        {"lang": ("STRING", "ISO tag."), "text": ("STRING", "Term.")},
        ["lang", "text"],
    )
    decl_flight = _format_gemma4_tool_decl(
        "flight_info",
        "Query carrier status.",
        {"code": ("STRING", "Carrier id.")},
        ["code"],
    )
    decl_unit = _format_gemma4_tool_decl(
        "unit_conv",
        "Transform physical scale.",
        {"dst": ("STRING", "Dst scale."), "src": ("STRING", "Src scale."), "val": ("NUMBER", "Scalar.")},
        ["dst", "src", "val"],
    )
    all_decls = (decl_weather, decl_fx, decl_stock, decl_book, decl_timer, decl_trans, decl_flight, decl_unit)

    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    idx = 0
    while len(rows) < n_calls:
        kind = idx % 8
        idx += 1
        if kind == 0:
            city = rng.choice(_CITIES)
            unit = rng.choice(["c", "f"])
            prompt = f"{decl_weather}\nForecast for {city} using scale '{unit}'; invoke tool only."
            ans = _format_gemma4_tool_call("weather_check", {"city": city, "unit": unit})
        elif kind == 1:
            src, dst = rng.sample(_CURRENCIES, 2)
            amt = rng.choice([25, 50, 75, 100, 150, 200, 250, 500, 750, 1000])
            prompt = f"{decl_fx}\nExchange {amt} {src} into {dst}; invoke tool only."
            ans = _format_gemma4_tool_call("fx_quote", {"amt": amt, "dst": dst, "src": src})
        elif kind == 2:
            sym = rng.choice(_TICKERS)
            prompt = f"{decl_stock}\nQuote equity {sym} now; invoke tool only."
            ans = _format_gemma4_tool_call("stock_quote", {"sym": sym})
        elif kind == 3:
            topic = rng.choice(_BOOK_TOPICS)
            limit = rng.randint(1, 9)
            prompt = f"{decl_book}\nRetrieve {limit} titles covering {topic}; invoke tool only."
            ans = _format_gemma4_tool_call("book_search", {"limit": limit, "q": topic})
        elif kind == 4:
            mins = rng.randint(2, 90)
            label = rng.choice(["tea", "pasta", "bread", "laundry", "sprint", "break", "oven", "soup"])
            prompt = f"{decl_timer}\nStart {mins}-min '{label}' countdown; invoke tool only."
            ans = _format_gemma4_tool_call("alarm_timer", {"label": label, "mins": mins})
        elif kind == 5:
            word = rng.choice(_IF_WORDS)
            lang = rng.choice(_LANG_CODES)
            prompt = f"{decl_trans}\nRender '{word}' into ISO '{lang}'; invoke tool only."
            ans = _format_gemma4_tool_call("translate", {"lang": lang, "text": word})
        elif kind == 6:
            flight = rng.choice(_FLIGHTS)
            prompt = f"{decl_flight}\nStatus lookup for carrier {flight}; invoke tool only."
            ans = _format_gemma4_tool_call("flight_info", {"code": flight})
        else:
            u_from, u_to = rng.choice(_UNIT_PAIRS)
            val = rng.randint(2, 250)
            prompt = f"{decl_unit}\nTransform {val} {u_from} into {u_to}; invoke tool only."
            ans = _format_gemma4_tool_call("unit_conv", {"dst": u_to, "src": u_from, "val": val})

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        rows.append(
            {
                "prompt": prompt,
                "answer": ans,
                "tool_action": "call",
                "source": "procedural_cc0_gemma4_inline_tool",
                "license": "CC0-1.0",
            }
        )

    # ~15% NO_TOOL abstention rows: declared tools do NOT apply; reply concisely in plain text with no tool call.
    no_tool_rows: list[dict[str, Any]] = []
    nt_idx = 0
    while len(no_tool_rows) < n_no_tool:
        kind = nt_idx % 4
        nt_idx += 1
        d1, d2 = rng.sample(all_decls, 2)
        tools_block = f"{d1}\n{d2}"
        if kind == 0:
            a, b = rng.randint(13, 88), rng.randint(11, 79)
            prompt = f"{tools_block}\nSum {a} plus {b}. Invoke declared function only if relevant; else bare answer."
            ans = str(a + b)
        elif kind == 1:
            word = rng.choice(_IF_WORDS)
            prompt = (
                f"{tools_block}\n"
                f"Character length of '{word}'? Invoke declared function only if relevant; else bare integer."
            )
            ans = str(len(word))
        elif kind == 2:
            word = rng.choice(_IF_WORDS)
            prompt = (
                f"{tools_block}\n"
                f"Capitalize '{word}' completely. Invoke declared function only if relevant; else bare text."
            )
            ans = word.upper()
        else:
            # Explicit NO_TOOL refusal when user asks for an unavailable capability (distinct from general_check.py!).
            action_req = rng.choice(
                [
                    f"Reserve lodging in {rng.choice(_CITIES)} spanning {rng.randint(2, 6)} nights.",
                    f"Purchase {rng.randint(2, 5)} sacks of {rng.choice(['roast beans', 'green tea', 'oats', 'rice'])}.",
                    f"Stream acoustic {rng.choice(['cello', 'piano', 'guitar', 'violin'])} audio.",
                    f"Bolt the {rng.choice(['garage', 'patio', 'garden', 'studio'])} latch remotely.",
                ]
            )
            prompt = f"{tools_block}\n{action_req} Invoke declared function only if relevant; else emit NO_TOOL."
            ans = "NO_TOOL"

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        no_tool_rows.append(
            {
                "prompt": prompt,
                "answer": ans,
                "tool_action": "no_tool",
                "source": "procedural_cc0_gemma4_inline_no_tool",
                "license": "CC0-1.0",
            }
        )

    combined = [*rows, *no_tool_rows]
    rng.shuffle(combined)
    return combined


def _draw_regular_polygon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    sides: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    angle_offset: float = 0.0,
) -> None:
    pts = [
        (
            cx + radius * math.cos(angle_offset + 2.0 * math.pi * k / sides),
            cy + radius * math.sin(angle_offset + 2.0 * math.pi * k / sides),
        )
        for k in range(sides)
    ]
    draw.polygon(pts, fill=fill, outline=outline)


def _render_procedural_nonspatial_vqa(task_idx: int, seed: int) -> tuple[Image.Image, str, str]:
    """Render a 672x480 (48-aligned) strictly non-spatial procedural CC0 VQA image + concise Q&A."""
    rng = random.Random(seed)
    bg = (rng.randint(228, 248), rng.randint(228, 248), rng.randint(228, 248))
    img = Image.new("RGB", (672, 480), bg)
    draw = ImageDraw.Draw(img)

    # Subtle non-spatial border & deterministic corner glyph so every rendered card has a distinct perceptual hash.
    border_col = (rng.randint(150, 200), rng.randint(150, 200), rng.randint(150, 200))
    draw.rectangle([12, 12, 660, 468], outline=border_col, width=3)

    kind = task_idx % 5
    if kind == 0:
        # Non-spatial object counting (1..7 distinct colored tokens).
        color_name, rgb = rng.choice(_VQA_COLORS)
        shape_name = rng.choice(["circle", "square"])
        count = rng.randint(1, 7)
        positions = [
            (110 + (k % 4) * 145 + rng.randint(-12, 12), 140 + (k // 4) * 190 + rng.randint(-12, 12)) for k in range(8)
        ]
        rng.shuffle(positions)
        for cx, cy in positions[:count]:
            r = rng.randint(28, 42)
            if shape_name == "circle":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(25, 25, 25), width=3)
            else:
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(25, 25, 25), width=3)
        plural = f"{shape_name}s"
        prompt = f"Count {color_name} {plural} shown here; bare integer:"
        ans = str(count)
    elif kind == 1:
        # Dominant color swatch identification.
        color_name, rgb = rng.choice(_VQA_COLORS)
        w = rng.randint(260, 380)
        h = rng.randint(180, 260)
        x0 = (672 - w) // 2 + rng.randint(-20, 20)
        y0 = (480 - h) // 2 + rng.randint(-20, 20)
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=24, fill=rgb, outline=(30, 30, 30), width=4)
        palette_list = ", ".join(c for c, _ in _VQA_COLORS)
        prompt = f"Dominant hue filling this painted swatch ({palette_list})? Bare word:"
        ans = color_name
    elif kind == 2:
        # Single geometric shape identification.
        shape_name = rng.choice(_VQA_SHAPES)
        _, rgb = rng.choice(_VQA_COLORS)
        cx = 336 + rng.randint(-40, 40)
        cy = 240 + rng.randint(-30, 30)
        rad = rng.randint(85, 130)
        if shape_name == "circle":
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=rgb, outline=(25, 25, 25), width=4)
        elif shape_name == "square":
            draw.rectangle([cx - rad, cy - rad, cx + rad, cy + rad], fill=rgb, outline=(25, 25, 25), width=4)
        elif shape_name == "triangle":
            _draw_regular_polygon(draw, cx, cy, rad, 3, rgb, (25, 25, 25), angle_offset=-math.pi / 2)
        else:
            _draw_regular_polygon(draw, cx, cy, rad, 6, rgb, (25, 25, 25), angle_offset=0.0)
        prompt = "Name the drawn geometric figure (circle, square, triangle, or hexagon); bare word:"
        ans = shape_name
    elif kind == 3:
        # Horizontal stripe counting.
        stripes = rng.randint(2, 7)
        c1 = rng.choice(_VQA_COLORS)[1]
        c2 = rng.choice([rgb for _, rgb in _VQA_COLORS if rgb != c1])
        x0, x1 = 96, 576
        y0, y1 = 80, 400
        band_h = (y1 - y0) / stripes
        for s in range(stripes):
            col = c1 if s % 2 == 0 else c2
            draw.rectangle(
                [x0, int(y0 + s * band_h), x1, int(y0 + (s + 1) * band_h)],
                fill=col,
                outline=(20, 20, 20),
                width=2,
            )
        prompt = "Tally alternating horizontal stripes forming this pattern; bare integer:"
        ans = str(stripes)
    else:
        # Simple 4-bar chart tallest-bar letter identification (zero forbidden spatial words!).
        letters = ("A", "B", "C", "D")
        heights = rng.sample(range(60, 290, 25), 4)
        max_idx = max(range(4), key=lambda k: heights[k])
        gold_letter = letters[max_idx]
        bar_cols = rng.sample([rgb for _, rgb in _VQA_COLORS], 4)
        base_y = 390
        draw.line([(80, base_y), (590, base_y)], fill=(30, 30, 30), width=4)
        for k, (ltr, bh, col) in enumerate(zip(letters, heights, bar_cols, strict=True)):
            bx0 = 115 + k * 120
            bx1 = bx0 + 70
            draw.rectangle([bx0, base_y - bh, bx1, base_y], fill=col, outline=(25, 25, 25), width=3)
            draw.text((bx0 + 28, base_y + 14), ltr, fill=(20, 20, 20))
        prompt = "Bar letter (A, B, C, or D) reaching peak magnitude? Bare letter:"
        ans = gold_letter

    # Hard check: procedural VQA MUST NEVER contain forbidden spatial vocabulary.
    if contains_spatial_terms(prompt) or contains_spatial_terms(ans):
        raise AssertionError(f"Spatial keyword leaked into procedural VQA: prompt={prompt!r}, ans={ans!r}")

    return ImageOps.exif_transpose(img).convert("RGB"), prompt, ans


def _load_clean_vqa_manifest(
    manifest_jsonl: Path,
    max_rows: int,
    max_completion_tokens: int,
    tokenizer: Tokenizer | None,
) -> list[dict[str, Any]]:
    """Load external CC0/CC-BY non-spatial VQA rows, enforcing source blocklist and spatial-word rejection."""
    loaded: list[dict[str, Any]] = []
    base_dir = manifest_jsonl.parent
    for line_no, raw in enumerate(manifest_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        item = json.loads(raw)
        source = str(item.get("source", ""))
        license_id = str(item.get("license", ""))
        validate_vqa_source(source, license_id)

        prompt_raw = str(item.get("prompt") or item.get("question") or "").strip()
        answer_raw = str(item.get("answer") or "").strip()
        if not prompt_raw or not answer_raw:
            raise ValueError(f"{manifest_jsonl}:{line_no} missing prompt or answer")

        # Hard strip & reject any item whose semantics relied on forbidden spatial keywords.
        if contains_spatial_terms(prompt_raw) or contains_spatial_terms(answer_raw):
            continue
        prompt = strip_spatial_terms(prompt_raw)
        answer = strip_spatial_terms(answer_raw)
        if count_completion_tokens(answer, tokenizer) > max_completion_tokens:
            continue

        img_field = item.get("images") or ([item["image"]] if item.get("image") else [])
        if not img_field:
            raise ValueError(f"{manifest_jsonl}:{line_no} clean_vqa row missing image path")
        resolved_imgs: list[Image.Image] = []
        for entry in img_field:
            p = Path(str(entry))
            if not p.is_absolute():
                p = base_dir / p
            resolved_imgs.append(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))

        source_img_id = item.get("source_image_id") or item.get("image_id")
        loaded.append(
            {
                "prompt": prompt,
                "answer": answer,
                "images_pil": resolved_imgs,
                "image_id": str(item["image_id"])
                if item.get("image_id") is not None
                else (str(source_img_id) if source_img_id is not None else None),
                "source_image_id": str(source_img_id) if source_img_id is not None else None,
                "source": source,
                "license": license_id,
            }
        )
        if len(loaded) >= max_rows:
            break
    return loaded


def _upright_rgb_sha256(img: Image.Image) -> str:
    upright = ImageOps.exif_transpose(img).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{upright.width}x{upright.height}:".encode())
    h.update(upright.tobytes())
    return h.hexdigest()


def extract_word_ngrams(
    text: str,
    n: int = 4,
    *,
    strip_tool_declarations: bool = True,
) -> set[tuple[str, ...]]:
    """Extract case-insensitive alphanumeric word n-grams for strict train/eval overlap checks."""
    cleaned = _TOOL_DECL_BLOCK_RE.sub(" ", text) if strip_tool_declarations else text
    tokens = _WORD_ALNUM_RE.findall(cleaned.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_prompt_from_record(rec: dict[str, Any]) -> str:
    if rec.get("prompt_text"):
        return str(rec["prompt_text"])
    if rec.get("prompt"):
        return str(rec["prompt"])
    if rec.get("question"):
        return str(rec["question"])
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        if user_msg is not None:
            content = user_msg.get("content", "")
            if isinstance(content, list):
                return "\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text").strip()
            return str(content).strip()
    return ""


def _extract_answer_from_record(rec: dict[str, Any]) -> str:
    if rec.get("answer_text"):
        return str(rec["answer_text"])
    if rec.get("answer"):
        return str(rec["answer"])
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        asst_msg = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
        if asst_msg is not None:
            content = asst_msg.get("content", "")
            if isinstance(content, list):
                return "\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text").strip()
            return str(content).strip()
    return ""


def _normalize_dedup_stem(text: str) -> str:
    s = _TOOL_DECL_BLOCK_RE.sub(" ", text).lower()
    s = re.sub(
        r"(?<=[?.])\s*(?:reply|answer|output)\s+(?:with\s+)?(?:only|strictly|concisely)\b[^.?!]*[.?!]?\s*$",
        "",
        s,
    )
    return " ".join(_WORD_ALNUM_RE.findall(s))


_ENTITY_OVERLAP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "bare",
        "by",
        "capital",
        "chemical",
        "city",
        "concise",
        "degrees",
        "did",
        "do",
        "does",
        "element",
        "for",
        "has",
        "have",
        "how",
        "in",
        "integer",
        "is",
        "largest",
        "many",
        "measurement",
        "name",
        "national",
        "number",
        "of",
        "on",
        "one",
        "our",
        "si",
        "stand",
        "symbol",
        "system",
        "the",
        "to",
        "unit",
        "what",
        "which",
        "who",
        "year",
    }
)


def assert_zero_general_check_overlap(
    replay_rows: Iterable[dict[str, Any]],
    general_items: Iterable[dict[str, Any]],
    *,
    ngram_size: int = 4,
) -> dict[str, Any]:
    """Fail-closed 4-gram, entity/fact, tool-name, and image overlap gate across ALL 5 axes of general_check.py."""
    replay_list = list(replay_rows)
    gc_list = list(general_items)

    gc_by_4gram: dict[tuple[str, ...], list[str]] = {}
    gc_stems: dict[str, str] = {}
    gc_tool_names: set[str] = set()
    gc_image_ids: dict[str, str] = {}
    gc_image_shas: dict[str, str] = {}
    gc_knowledge: list[tuple[str, str, set[str], set[str]]] = []

    for it in gc_list:
        it_id = str(it.get("id") or "gc_item")
        prompt = _extract_prompt_from_record(it)
        axis = str(it.get("axis") or "")
        stem = _normalize_dedup_stem(prompt)
        if stem:
            gc_stems[stem] = it_id
        for ng in extract_word_ngrams(prompt, n=ngram_size, strip_tool_declarations=True):
            gc_by_4gram.setdefault(ng, []).append(it_id)
        for m in _TOOL_DECL_NAME_RE.finditer(prompt):
            gc_tool_names.add(m.group(1).lower())
        for id_key in ("source_image_id", "image_id", "docId", "ucsf_document_id", "questionId"):
            raw_id = it.get(id_key)
            if raw_id is not None and str(raw_id).strip():
                gc_image_ids[str(raw_id).strip()] = it_id
        raw_shas = it.get("image_sha256")
        if isinstance(raw_shas, str) and raw_shas:
            gc_image_shas[raw_shas] = it_id
        elif isinstance(raw_shas, list):
            for s in raw_shas:
                if s:
                    gc_image_shas[str(s)] = it_id
        if axis == "knowledge":
            accepted = {str(a).strip().lower() for a in (it.get("accepted_answers") or []) if str(a).strip()}
            if it.get("reference_answer"):
                accepted.add(str(it["reference_answer"]).strip().lower())
            core_toks = set(stem.split()) - _ENTITY_OVERLAP_STOPWORDS
            gc_knowledge.append((it_id, prompt, core_toks, accepted))

    exact_overlaps: list[dict[str, Any]] = []
    fourgram_overlaps: list[dict[str, Any]] = []
    entity_fact_overlaps: list[dict[str, Any]] = []
    tool_name_overlaps: list[dict[str, Any]] = []
    image_overlaps: list[dict[str, Any]] = []

    for idx, row in enumerate(replay_list):
        row_id = str(row.get("id") or f"replay_{idx:05d}")
        prompt = _extract_prompt_from_record(row)
        ans = _extract_answer_from_record(row).strip().lower()
        stem = _normalize_dedup_stem(prompt)
        if stem and stem in gc_stems:
            exact_overlaps.append({"replay_id": row_id, "general_id": gc_stems[stem], "stem": stem})

        for ng in extract_word_ngrams(prompt, n=ngram_size, strip_tool_declarations=True):
            if ng in gc_by_4gram:
                fourgram_overlaps.append(
                    {"replay_id": row_id, "general_ids": gc_by_4gram[ng][:5], "ngram": " ".join(ng)}
                )
                break

        for m in _TOOL_DECL_NAME_RE.finditer(prompt):
            tname = m.group(1).lower()
            if tname in gc_tool_names:
                tool_name_overlaps.append({"replay_id": row_id, "tool_name": tname})

        seen_row_img_ids: set[str] = set()
        for id_key in ("source_image_id", "image_id"):
            raw_id = row.get(id_key)
            if raw_id is None:
                continue
            val = str(raw_id).strip()
            if not val or val in seen_row_img_ids:
                continue
            seen_row_img_ids.add(val)
            if val in gc_image_ids:
                image_overlaps.append(
                    {
                        "replay_id": row_id,
                        "general_id": gc_image_ids[val],
                        "kind": id_key,
                        "value": val,
                    }
                )
        r_shas = row.get("image_sha256") or []
        if isinstance(r_shas, str):
            r_shas = [r_shas]
        for sha in r_shas:
            if sha and str(sha) in gc_image_shas:
                image_overlaps.append(
                    {
                        "replay_id": row_id,
                        "general_id": gc_image_shas[str(sha)],
                        "kind": "image_sha256",
                        "value": str(sha),
                    }
                )

        if str(row.get("replay_slice") or "") == "knowledge" and ans:
            r_core = set(stem.split()) - _ENTITY_OVERLAP_STOPWORDS
            for kn_id, kn_prompt, kn_core, kn_accepted in gc_knowledge:
                if ans in kn_accepted:
                    shared = sorted(r_core & kn_core)
                    if shared:
                        entity_fact_overlaps.append(
                            {
                                "replay_id": row_id,
                                "general_id": kn_id,
                                "shared_entities": shared,
                                "replay_prompt": prompt,
                                "general_prompt": kn_prompt,
                                "answer": ans,
                            }
                        )

    total_violations = (
        len(exact_overlaps)
        + len(fourgram_overlaps)
        + len(entity_fact_overlaps)
        + len(tool_name_overlaps)
        + len(image_overlaps)
    )
    report = {
        "passed": total_violations == 0,
        "ngram_size": ngram_size,
        "checked_replay_rows": len(replay_list),
        "checked_general_items": len(gc_list),
        "exact_overlaps": exact_overlaps,
        "fourgram_overlaps": fourgram_overlaps,
        "entity_fact_overlaps": entity_fact_overlaps,
        "tool_name_overlaps": tool_name_overlaps,
        "image_overlaps": image_overlaps,
    }
    if total_violations > 0:
        raise AssertionError(
            "Replay vs General Check contamination detected: "
            f"exact={len(exact_overlaps)}, 4gram={len(fourgram_overlaps)}, "
            f"entity_fact={len(entity_fact_overlaps)}, tool_name={len(tool_name_overlaps)}, "
            f"image={len(image_overlaps)}. Sample={json.dumps(report, indent=2)[:1200]}"
        )
    return report


_REAL_VQA_SOURCE_SPECS: dict[str, dict[str, str]] = {
    "textvqa": {
        "hf_repo": "facebook/textvqa",
        "source": "textvqa_cc_by_4_0",
        "license": "CC-BY-4.0",
    },
    "docvqa": {
        "hf_repo": "pixparse/docvqa-single-page-questions",
        "source": "docvqa_mit",
        "license": "MIT",
    },
}
_BAD_SHORT_ANSWERS: frozenset[str] = frozenset({"", "unanswerable", "unsuitable", "n/a", "none", "?", "unknown"})


def _pick_consensus_short_answer(raw_answers: Any) -> str:
    if isinstance(raw_answers, str):
        cand = raw_answers.strip()
        return "" if cand.lower() in _BAD_SHORT_ANSWERS else cand
    if not isinstance(raw_answers, (list, tuple)):
        return ""
    counts: dict[str, int] = {}
    canonical_case: dict[str, str] = {}
    for entry in raw_answers:
        s = str(entry or "").strip()
        low = s.lower()
        if low in _BAD_SHORT_ANSWERS or len(s) > 80:
            continue
        counts[low] = counts.get(low, 0) + 1
        canonical_case.setdefault(low, s)
    if not counts:
        return ""
    best_low = max(counts, key=lambda k: (counts[k], -len(k), k))
    return canonical_case[best_low]


_CANDIDATE_IMAGE_ID_KEYS: tuple[str, ...] = (
    "source_image_id",
    "image_id",
    "docId",
    "ucsf_document_id",
    "questionId",
)


def build_real_clean_vqa_manifest(
    output_dir: Path,
    *,
    target_rows: int = 160,
    sources: tuple[str, ...] = ("docvqa",),
    split: str = "train",
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    tokenizer_json: Path | None = None,
    exclude_image_ids: set[str] | None = None,
    exclude_image_sha256s: set[str] | None = None,
    exclude_jsonl_paths: list[Path] | None = None,
    general_check_jsonl: Path | None = None,
    general_check_items: Iterable[dict[str, Any]] | None = None,
    ngram_size: int = 4,
    seed: int = 42,
    dataset_iterable: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch real non-spatial MIT/CC-BY VQA/OCR photos (default DocVQA Parquet) strictly disjoint from general_check."""
    if target_rows <= 0:
        raise ValueError(f"target_rows must be positive, got {target_rows}")
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(tokenizer_json)) if tokenizer_json is not None else None
    blocked_ids: set[str] = {str(x).strip() for x in (exclude_image_ids or set()) if str(x).strip()}
    blocked_shas: set[str] = {str(x).strip() for x in (exclude_image_sha256s or set()) if str(x).strip()}
    blocked_4grams: set[tuple[str, ...]] = set()
    blocked_stems: set[str] = set()

    def _collect_item_exclusions(item: dict[str, Any], base_dir: Path | None = None) -> None:
        for id_key in (*_CANDIDATE_IMAGE_ID_KEYS, "id"):
            raw_id = item.get(id_key)
            if raw_id is not None and str(raw_id).strip():
                blocked_ids.add(str(raw_id).strip())
        shas = item.get("image_sha256")
        if isinstance(shas, str) and shas:
            blocked_shas.add(shas)
        elif isinstance(shas, list):
            blocked_shas.update(str(s) for s in shas if s)
        prompt = _extract_prompt_from_record(item)
        if prompt:
            blocked_4grams.update(extract_word_ngrams(prompt, n=ngram_size, strip_tool_declarations=True))
            stem = _normalize_dedup_stem(prompt)
            if stem:
                blocked_stems.add(stem)
        if base_dir is not None:
            img_refs = item.get("images") or ([item["image"]] if item.get("image") else [])
            for ref in img_refs:
                p = Path(str(ref))
                if not p.is_absolute():
                    p = base_dir / p
                if p.exists():
                    with Image.open(p) as im:
                        blocked_shas.add(_upright_rgb_sha256(im))

    for excl_path in exclude_jsonl_paths or []:
        if not excl_path.exists():
            continue
        for raw in excl_path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            _collect_item_exclusions(json.loads(raw), base_dir=excl_path.parent)

    if general_check_jsonl is not None:
        if not general_check_jsonl.exists():
            raise FileNotFoundError(f"general_check_jsonl not found: {general_check_jsonl}")
        for raw in general_check_jsonl.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            _collect_item_exclusions(json.loads(raw), base_dir=general_check_jsonl.parent)

    for gc_item in general_check_items or ():
        _collect_item_exclusions(gc_item, base_dir=None)

    def _iter_candidates() -> Iterable[tuple[str, str, dict[str, Any]]]:
        if dataset_iterable is not None:
            for item in dataset_iterable:
                src = str(item.get("source") or "docvqa_mit")
                lic = str(item.get("license") or "MIT")
                yield src, lic, item
            return
        if load_dataset is None:
            raise ImportError("datasets library is required to fetch real DocVQA/TextVQA photos")
        for key in sources:
            if key not in _REAL_VQA_SOURCE_SPECS:
                raise ValueError(
                    f"Unsupported real VQA source {key!r}; expected subset of {list(_REAL_VQA_SOURCE_SPECS)}"
                )
            spec = _REAL_VQA_SOURCE_SPECS[key]
            ds_stream = load_dataset(spec["hf_repo"], split=split, streaming=True)
            for row in ds_stream:
                yield spec["source"], spec["license"], dict(row)

    manifest_rows: list[dict[str, Any]] = []
    seen_ids = set(blocked_ids)
    seen_shas = set(blocked_shas)
    seen_prompts: set[str] = set()
    filtered_counts = {
        "spatial_keyword": 0,
        "over_token_cap": 0,
        "bad_or_empty_qa": 0,
        "excluded_or_dup_image": 0,
        "general_check_4gram": 0,
        "tiny_or_invalid_image": 0,
    }

    for idx, (source_name, license_id, item) in enumerate(_iter_candidates()):
        validate_vqa_source(source_name, license_id)
        question = str(item.get("question") or item.get("prompt") or "").strip()
        answer = _pick_consensus_short_answer(item.get("answers") if "answers" in item else item.get("answer"))
        if not question or not answer:
            filtered_counts["bad_or_empty_qa"] += 1
            continue
        if contains_spatial_terms(question) or contains_spatial_terms(answer):
            filtered_counts["spatial_keyword"] += 1
            continue
        if count_completion_tokens(answer, tokenizer) > max_completion_tokens:
            filtered_counts["over_token_cap"] += 1
            continue

        cand_ids = [
            str(item[k]).strip() for k in _CANDIDATE_IMAGE_ID_KEYS if item.get(k) is not None and str(item[k]).strip()
        ]
        img_id = cand_ids[0] if cand_ids else f"{source_name}_{seed}_{idx:06d}"
        if img_id in seen_ids or any(cid in seen_ids for cid in cand_ids):
            filtered_counts["excluded_or_dup_image"] += 1
            continue

        prompt_text = f"{question} Concise answer:"
        if prompt_text.lower() in seen_prompts:
            continue
        if (
            blocked_4grams
            and (extract_word_ngrams(prompt_text, n=ngram_size, strip_tool_declarations=True) & blocked_4grams)
        ) or (blocked_stems and _normalize_dedup_stem(prompt_text) in blocked_stems):
            filtered_counts["general_check_4gram"] += 1
            continue

        raw_img = item.get("image")
        if raw_img is None:
            filtered_counts["tiny_or_invalid_image"] += 1
            continue
        if isinstance(raw_img, Image.Image):
            upright = ImageOps.exif_transpose(raw_img).convert("RGB")
        else:
            with Image.open(Path(str(raw_img))) as opened:
                upright = ImageOps.exif_transpose(opened).convert("RGB")

        if min(upright.width, upright.height) < 64:
            filtered_counts["tiny_or_invalid_image"] += 1
            continue
        sha = _upright_rgb_sha256(upright)
        if sha in seen_shas:
            filtered_counts["excluded_or_dup_image"] += 1
            continue

        seen_ids.add(img_id)
        seen_ids.update(cand_ids)
        seen_shas.add(sha)
        seen_prompts.add(prompt_text.lower())

        out_idx = len(manifest_rows)
        fname = f"real_vqa_{out_idx:05d}.jpg"
        dst_img = img_dir / fname
        upright.save(dst_img, format="JPEG", quality=92)
        manifest_rows.append(
            {
                "id": f"real_vqa_{out_idx:05d}",
                "image_id": img_id,
                "source_image_id": img_id,
                "source": source_name,
                "license": license_id,
                "images": [f"images/{fname}"],
                "image_sha256": sha,
                "prompt": prompt_text,
                "answer": answer,
            }
        )
        if len(manifest_rows) >= target_rows:
            break

    if len(manifest_rows) < target_rows:
        raise ValueError(
            f"Only collected {len(manifest_rows)}/{target_rows} real non-spatial VQA rows (filtered={filtered_counts})"
        )

    manifest_path = output_dir / "clean_vqa_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in manifest_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "manifest_jsonl": str(manifest_path),
        "image_dir": str(img_dir),
        "count": len(manifest_rows),
        "sources": sorted({r["source"] for r in manifest_rows}),
        "licenses": sorted({r["license"] for r in manifest_rows}),
        "filtered_counts": filtered_counts,
    }
    (output_dir / "clean_vqa_manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _self_generate_concise_replies(
    rows: list[dict[str, Any]],
    *,
    model_dir: Path,
    max_completion_tokens: int,
    expected_soft_tokens: int,
    tokenizer: Tokenizer | None,
) -> dict[str, int]:
    """Optionally self-generate concise Base Gemma 4 answers on GPU, falling back to verified seeds on gate failure."""
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=False)
    proc_cfg_path = model_dir / "processor_config.json"
    if proc_cfg_path.exists():
        cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
        actual_tokens = cfg.get("image_processor", {}).get("max_soft_tokens")
        if actual_tokens != expected_soft_tokens:
            raise AssertionError(
                f"Expected max_soft_tokens={expected_soft_tokens} in {proc_cfg_path}, got {actual_tokens}"
            )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), dtype=dtype, attn_implementation="sdpa", device_map=device
    ).eval()

    accepted = 0
    fallback = 0
    for row in rows:
        pil_imgs: list[Image.Image] = row.get("_pil_images", [])
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_imgs]
        user_content.append({"type": "text", "text": row["prompt_text"]})
        try:
            prompt_str = processor.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = processor.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        proc_kwargs: dict[str, Any] = {"text": [prompt_str], "return_tensors": "pt", "add_special_tokens": False}
        if pil_imgs:
            proc_kwargs["images"] = [pil_imgs]
        encoded = processor(**proc_kwargs)
        dev = model.get_input_embeddings().weight.device
        batch = {
            k: (v.to(dev, dtype=dtype) if k == "pixel_values" else v.to(dev)) if torch.is_tensor(v) else v
            for k, v in encoded.items()
        }
        with torch.inference_mode():
            gen = model.generate(**batch, max_new_tokens=max_completion_tokens, do_sample=False)
        gen_ids = gen[0, batch["input_ids"].shape[-1] :].cpu().tolist()
        candidate = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
        candidate = _THINK_BLOCK_RE.sub("", candidate)
        candidate = _UNCLOSED_THINK_RE.sub("", candidate)
        for stop_tok in ("<turn|>", "<eos>", "<end_of_turn>"):
            candidate = candidate.split(stop_tok, 1)[0]
        candidate = candidate.strip()

        # Validate concise cap + slice invariants; fall back to verified seed answer on any violation.
        tok_len = count_completion_tokens(candidate, tokenizer)
        valid = bool(candidate) and tok_len <= max_completion_tokens
        if row["replay_slice"] == "clean_vqa" and contains_spatial_terms(candidate):
            valid = False
        if row["replay_slice"] == "inline_tool_calls":
            if row.get("tool_action") == "no_tool":
                if "<|tool_call>" in candidate or "<tool_call|>" in candidate:
                    valid = False
            elif "<|tool_call>call:" not in candidate or "<tool_call|>" not in candidate:
                valid = False

        if valid:
            row["answer_text"] = candidate
            row["messages"][1]["content"][0]["text"] = candidate
            row["completion_tokens"] = tok_len
            row["answer_origin"] = "model"
            accepted += 1
        else:
            fallback += 1

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model_generated_count": accepted, "seed_fallback_count": fallback}


def build_concise_replay_rows(
    total_rows: int = PILOT_REPLAY_ROWS,
    *,
    seed: int = 42,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    tokenizer_json: Path | None = None,
    vqa_manifest_jsonl: Path | None = None,
    allow_synthetic_unit_test_vqa: bool = False,
    general_check_items: Iterable[dict[str, Any]] | None = None,
    image_output_dir: Path | None = None,
    generate_with_model: Path | None = None,
    expected_soft_tokens: int = 560,
    keep_pil_images: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly balanced, concise General Replay rows across all 5 slices (fail-closed on synthetic VQA)."""
    if total_rows <= 0 or total_rows % len(REPLAY_SLICES) != 0:
        raise ValueError(f"total_rows must be positive and divisible by {len(REPLAY_SLICES)}, got {total_rows}")
    if max_completion_tokens <= 0 or max_completion_tokens > 64:
        raise ValueError(f"max_completion_tokens must be in [1, 64], got {max_completion_tokens}")
    if vqa_manifest_jsonl is None and not allow_synthetic_unit_test_vqa:
        raise ValueError(
            "Production clean_vqa replay requires --vqa-manifest-jsonl pointing to verified real CC0/CC-BY/MIT "
            "non-spatial photos (2D PIL shapes are banned in production; pass allow_synthetic_unit_test_vqa=True / "
            "--allow-synthetic-unit-test-vqa ONLY for offline CPU unit tests)."
        )

    per_slice = total_rows // len(REPLAY_SLICES)
    rng = random.Random(seed)
    tokenizer = Tokenizer.from_file(str(tokenizer_json)) if tokenizer_json is not None else None

    if image_output_dir is not None:
        image_output_dir.mkdir(parents=True, exist_ok=True)

    text_slices: dict[str, list[dict[str, Any]]] = {
        "instruction_following": _generate_if_slice(per_slice, rng),
        "knowledge": _generate_knowledge_slice(per_slice, rng),
        "math": _generate_math_slice(per_slice, rng),
        "inline_tool_calls": _generate_inline_tool_slice(per_slice, rng),
    }

    rows: list[dict[str, Any]] = []
    for slice_name, items in text_slices.items():
        for idx, item in enumerate(items):
            prompt = item["prompt"]
            ans = item["answer"]
            tok_len = count_completion_tokens(ans, tokenizer)
            if tok_len > max_completion_tokens:
                raise AssertionError(
                    f"Replay seed in {slice_name}[{idx}] exceeded {max_completion_tokens} tokens: "
                    f"got {tok_len} for {ans!r}"
                )
            row_id = f"replay_{slice_name}_{idx:05d}"
            rows.append(
                {
                    "id": row_id,
                    "family_id": row_id,
                    "scene_id": row_id,
                    "task_family": "replay",
                    "replay_slice": slice_name,
                    "mode": "replay",
                    "tool_action": item.get("tool_action"),
                    "source": item["source"],
                    "license": item["license"],
                    "images": [],
                    "image_sha256": [],
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": prompt}]},
                        {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                    ],
                    "prompt_text": prompt,
                    "answer_text": ans,
                    "completion_tokens": tok_len,
                    "answer_origin": "seed",
                    "_pil_images": [],
                }
            )

    # Slice 5: Clean Non-Spatial Real VQA (synthetic PIL fallback ONLY if explicitly unlocked for unit tests!)
    vqa_items: list[dict[str, Any]] = []
    if vqa_manifest_jsonl is not None:
        vqa_items.extend(_load_clean_vqa_manifest(vqa_manifest_jsonl, per_slice, max_completion_tokens, tokenizer))

    if len(vqa_items) < per_slice:
        if not allow_synthetic_unit_test_vqa:
            raise ValueError(
                f"Real clean_vqa manifest {vqa_manifest_jsonl} yielded only {len(vqa_items)} valid non-spatial rows "
                f"(need {per_slice}); refusing synthetic 2D PIL fallback in production mode."
            )
        proc_idx = 0
        while len(vqa_items) < per_slice:
            pil_img, prompt, ans = _render_procedural_nonspatial_vqa(proc_idx, seed + 100_000 + proc_idx)
            proc_idx += 1
            vqa_items.append(
                {
                    "prompt": prompt,
                    "answer": ans,
                    "images_pil": [pil_img],
                    "image_id": None,
                    "source": "procedural_cc0_nonspatial_vqa",
                    "license": "CC0-1.0",
                }
            )

    for idx, item in enumerate(vqa_items[:per_slice]):
        validate_vqa_source(item["source"], item["license"])
        prompt = strip_spatial_terms(item["prompt"])
        ans = strip_spatial_terms(item["answer"])
        if contains_spatial_terms(prompt) or contains_spatial_terms(ans):
            raise AssertionError(f"clean_vqa[{idx}] still contains spatial keywords after stripping")
        tok_len = count_completion_tokens(ans, tokenizer)
        if tok_len > max_completion_tokens:
            raise AssertionError(
                f"clean_vqa[{idx}] exceeded {max_completion_tokens} tokens: got {tok_len} for {ans!r}"
            )
        row_id = f"replay_clean_vqa_{idx:05d}"
        pil_imgs: list[Image.Image] = item["images_pil"]
        saved_paths: list[str] = []
        img_hashes: list[str] = []
        for img_k, pil_img in enumerate(pil_imgs):
            upright = ImageOps.exif_transpose(pil_img).convert("RGB")
            img_hashes.append(_upright_rgb_sha256(upright))
            if image_output_dir is not None:
                fname = f"{row_id}_{img_k}.png"
                dst = image_output_dir / fname
                upright.save(dst, format="PNG")
                saved_paths.append(str(dst))
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_imgs]
        user_content.append({"type": "text", "text": prompt})
        rows.append(
            {
                "id": row_id,
                "family_id": row_id,
                "scene_id": row_id,
                "image_id": item.get("image_id"),
                "source_image_id": item.get("source_image_id") or item.get("image_id"),
                "task_family": "replay",
                "replay_slice": "clean_vqa",
                "mode": "replay",
                "source": item["source"],
                "license": item["license"],
                "images": saved_paths,
                "image_sha256": img_hashes,
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                ],
                "prompt_text": prompt,
                "answer_text": ans,
                "completion_tokens": tok_len,
                "answer_origin": "seed",
                "_pil_images": pil_imgs,
            }
        )

    gen_stats = {"model_generated_count": 0, "seed_fallback_count": 0}
    if generate_with_model is not None:
        gen_stats = _self_generate_concise_replies(
            rows,
            model_dir=generate_with_model,
            max_completion_tokens=max_completion_tokens,
            expected_soft_tokens=expected_soft_tokens,
            tokenizer=tokenizer,
        )

    overlap_report: dict[str, Any] | None = None
    if general_check_items is not None:
        overlap_report = assert_zero_general_check_overlap(rows, general_check_items)

    if not keep_pil_images:
        for row in rows:
            row.pop("_pil_images", None)

    per_slice_stats: dict[str, dict[str, Any]] = {}
    for slice_name in REPLAY_SLICES:
        slice_rows = [r for r in rows if r["replay_slice"] == slice_name]
        lens = [int(r["completion_tokens"]) for r in slice_rows]
        per_slice_stats[slice_name] = {
            "count": len(slice_rows),
            "min_completion_tokens": min(lens),
            "mean_completion_tokens": round(sum(lens) / len(lens), 2),
            "max_completion_tokens": max(lens),
            "total_completion_tokens": sum(lens),
        }

    all_lens = [int(r["completion_tokens"]) for r in rows]
    inline_rows = [r for r in rows if r["replay_slice"] == "inline_tool_calls"]
    no_tool_count = sum(1 for r in inline_rows if r.get("tool_action") == "no_tool")
    summary: dict[str, Any] = {
        "total_rows": len(rows),
        "per_slice_target": per_slice,
        "max_completion_tokens_cap": max_completion_tokens,
        "observed_max_completion_tokens": max(all_lens),
        "observed_mean_completion_tokens": round(sum(all_lens) / len(all_lens), 2),
        "inline_tool_call_rows": len(inline_rows) - no_tool_count,
        "inline_no_tool_rows": no_tool_count,
        "allow_synthetic_unit_test_vqa": allow_synthetic_unit_test_vqa,
        "vqa_sources": sorted({r["source"] for r in rows if r["replay_slice"] == "clean_vqa"}),
        "general_check_overlap_verified": overlap_report["passed"] if overlap_report is not None else False,
        "tokenizer_used": str(tokenizer_json) if tokenizer_json is not None else "word_punct_fallback",
        "per_slice": per_slice_stats,
        **gen_stats,
    }
    return rows, summary


def write_concise_replay_jsonl(
    output_jsonl: Path,
    *,
    total_rows: int = PILOT_REPLAY_ROWS,
    seed: int = 42,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    tokenizer_json: Path | None = None,
    vqa_manifest_jsonl: Path | None = None,
    allow_synthetic_unit_test_vqa: bool = False,
    general_check_items: Iterable[dict[str, Any]] | None = None,
    generate_with_model: Path | None = None,
    expected_soft_tokens: int = 560,
) -> dict[str, Any]:
    """Generate concise replay rows, write images + JSONL to disk, and return summary manifest."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    img_dir = output_jsonl.parent / f"{output_jsonl.stem}_images"
    rows, summary = build_concise_replay_rows(
        total_rows=total_rows,
        seed=seed,
        max_completion_tokens=max_completion_tokens,
        tokenizer_json=tokenizer_json,
        vqa_manifest_jsonl=vqa_manifest_jsonl,
        allow_synthetic_unit_test_vqa=allow_synthetic_unit_test_vqa,
        general_check_items=general_check_items,
        image_output_dir=img_dir,
        generate_with_model=generate_with_model,
        expected_soft_tokens=expected_soft_tokens,
        keep_pil_images=False,
    )
    # Store relative paths to output_jsonl.parent for clean portable archives across local/Modal volumes.
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            rel_imgs = [str(Path(p).relative_to(output_jsonl.parent)).replace("\\", "/") for p in row["images"]]
            out_row = {**row, "images": rel_imgs}
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    summary["output_jsonl"] = str(output_jsonl)
    summary["image_dir"] = str(img_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build concise v5 / v4.5-Lean General Replay JSONL (400 pilot / 1000-1600 full)."
    )
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--total-rows", type=int, default=PILOT_REPLAY_ROWS, help="400 (pilot) or 1000/1600 (full).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument(
        "--vqa-manifest-jsonl",
        type=Path,
        default=None,
        help="Required in production: verified real CC0/CC-BY/MIT non-spatial VQA manifest JSONL.",
    )
    parser.add_argument(
        "--allow-synthetic-unit-test-vqa",
        action="store_true",
        help="Offline CPU unit tests ONLY: allow synthetic 2D PIL VQA shapes when real manifest is absent.",
    )
    parser.add_argument(
        "--fetch-real-vqa-dir",
        type=Path,
        default=None,
        help="Optional cloud helper: fetch real DocVQA Parquet non-spatial photos into this dir before building.",
    )
    parser.add_argument(
        "--exclude-vqa-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Optional JSONL(s) (e.g. general_check vqa_ocr manifest) to exclude from fetched real VQA photos.",
    )
    parser.add_argument(
        "--general-check-jsonl",
        type=Path,
        default=None,
        help="Optional exported General Check JSONL to run fail-closed 4-gram/entity/image overlap gate.",
    )
    parser.add_argument("--generate-with-model", type=Path, default=None)
    parser.add_argument("--expected-soft-tokens", type=int, default=560)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    vqa_manifest = args.vqa_manifest_jsonl
    if args.fetch_real_vqa_dir is not None:
        per_slice = max(1, args.total_rows // len(REPLAY_SLICES))
        fetch_summary = build_real_clean_vqa_manifest(
            args.fetch_real_vqa_dir,
            target_rows=max(per_slice, 80),
            max_completion_tokens=args.max_completion_tokens,
            tokenizer_json=args.tokenizer_json,
            exclude_jsonl_paths=args.exclude_vqa_jsonl,
            general_check_jsonl=args.general_check_jsonl,
            seed=args.seed,
        )
        vqa_manifest = Path(fetch_summary["manifest_jsonl"])
        if args.output_jsonl is None:
            rendered = json.dumps(fetch_summary, indent=2) + "\n"
            if args.output_json is not None:
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(rendered, encoding="utf-8")
            sys.stdout.write(rendered)
            return

    if args.output_jsonl is None:
        raise ValueError("--output-jsonl is required unless --fetch-real-vqa-dir is used standalone")

    gc_items: list[dict[str, Any]] | None = None
    if args.general_check_jsonl is not None:
        gc_items = [
            json.loads(ln) for ln in args.general_check_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    summary = write_concise_replay_jsonl(
        args.output_jsonl,
        total_rows=args.total_rows,
        seed=args.seed,
        max_completion_tokens=args.max_completion_tokens,
        tokenizer_json=args.tokenizer_json,
        vqa_manifest_jsonl=vqa_manifest,
        allow_synthetic_unit_test_vqa=args.allow_synthetic_unit_test_vqa,
        general_check_items=gc_items,
        generate_with_model=args.generate_with_model,
        expected_soft_tokens=args.expected_soft_tokens,
    )
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
