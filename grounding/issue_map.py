"""P9.1 / P9.2 / G9.2: read and check grounding/issue_map.yaml. PyYAML only.  (PLAN P9, DEC-68 (a).)

The file has one entry per issue class of the NGAFID benchmark subset, in `target_class` order (entry k is class k, output k - 1 of the issue head).
The PLAN fields are the only fields: class, ata_chapter, poh_section, poh_page, expected_channels, ntsb_codes, verified.
`validate` checks the shape of the entries and that every expected channel is a monitoring or mixed channel of configs/channels_ngafid.yaml.
`check_names_against_data_card` checks the order and the spelling of the class names against docs/data_card_ngafid.md.
`gate_g92` is the gate: every entry has `verified: true`. Nothing here says that an entry is right; only the user's `verified: true` does (P9.3).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ISSUE_MAP = ROOT / "grounding" / "issue_map.yaml"
CHANNELS = ROOT / "configs" / "channels_ngafid.yaml"
DATA_CARD = ROOT / "docs" / "data_card_ngafid.md"
N_CLASSES = 19
FIELDS = ("class", "ata_chapter", "poh_section", "poh_page", "expected_channels", "ntsb_codes", "verified")
HEALTH_GROUPS = ("monitoring", "mixed")


def load(path=ISSUE_MAP):
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or "entries" not in d:
        raise ValueError(f"{path}: no 'entries' list")
    return d["entries"]


def channel_groups(path=CHANNELS):
    """{channel name: group} from configs/channels_ngafid.yaml."""
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {c["name"]: c["group"] for c in d["channels"]}


def validate(entries, groups):
    """List of problems (empty = the shape is right). `groups` = channel_groups()."""
    if not isinstance(entries, list) or len(entries) != N_CLASSES:
        return [f"expected {N_CLASSES} entries, found {len(entries) if isinstance(entries, list) else type(entries).__name__}"]
    p, names = [], set()
    for i, e in enumerate(entries, start=1):
        tag = f"entry {i}"
        if not isinstance(e, dict) or tuple(sorted(e)) != tuple(sorted(FIELDS)):
            p.append(f"{tag}: the fields are {sorted(e) if isinstance(e, dict) else e!r}, expected {sorted(FIELDS)}")
            continue
        if not isinstance(e["class"], str) or not e["class"].strip():
            p.append(f"{tag}: class must be the dataset's issue name")
        elif e["class"] in names:
            p.append(f"{tag}: class name {e['class']!r} appears twice")
        else:
            names.add(e["class"])
        if e["ata_chapter"] is not None and not (isinstance(e["ata_chapter"], str) and e["ata_chapter"].strip()):
            p.append(f"{tag}: ata_chapter must be null or a non-empty string")
        for k in ("poh_section", "poh_page"):
            if not isinstance(e[k], str):
                p.append(f"{tag}: {k} must be a string (empty until P9.3)")
        if isinstance(e["poh_section"], str) and isinstance(e["poh_page"], str) and bool(e["poh_section"].strip()) != bool(e["poh_page"].strip()):
            p.append(f"{tag}: poh_section and poh_page must be both filled or both empty")
        ch = e["expected_channels"]
        if not isinstance(ch, list) or not all(isinstance(c, str) for c in ch) or len(set(ch)) != len(ch):
            p.append(f"{tag}: expected_channels must be a list of distinct channel names")
        else:
            for c in ch:
                if c not in groups:
                    p.append(f"{tag}: expected channel {c!r} is not a channel of configs/channels_ngafid.yaml")
                elif groups[c] not in HEALTH_GROUPS:
                    p.append(f"{tag}: expected channel {c!r} is in group {groups[c]!r}; only monitoring and mixed channels are allowed")
        codes = e["ntsb_codes"]
        if not isinstance(codes, list) or not all(isinstance(c, str) and c.strip() for c in codes) or len(set(codes)) != len(codes):
            p.append(f"{tag}: ntsb_codes must be a list of distinct non-empty strings")
        if not isinstance(e["verified"], bool):
            p.append(f"{tag}: verified must be true or false")
    return p


def gate_g92(entries):
    """G9.2: each class has an entry with verified: true. Returns a list of problems (empty = PASS)."""
    p = [f"entry {i}: verified is not true" for i, e in enumerate(entries, start=1) if e.get("verified") is not True]
    if len(entries) != N_CLASSES:
        p.append(f"{len(entries)} entries, expected {N_CLASSES}")
    return p


CARD_HEADING = "### Flight class in the 2days header"


def data_card_classes(card_text):
    """{target_class: issue name} for target_class 1 to 19, from the table under the heading 'Flight class in the 2days header'
    of docs/data_card_ngafid.md (rows '| 1 | baffle tie/tie rod loose or damage | 144 |'). Only that table is read."""
    i = card_text.find(CARD_HEADING)
    if i < 0:
        return {}
    j = card_text.find("\n#", i + len(CARD_HEADING))
    section = card_text[i:j if j >= 0 else len(card_text)]
    out = {}
    for m in re.finditer(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*\d+\s*\|\s*$", section, flags=re.M):
        k = int(m.group(1))
        if 1 <= k <= N_CLASSES and k not in out:
            out[k] = m.group(2)
    return out


def check_names_against_data_card(entries, card_text):
    """Entry k must carry the name of target_class k in the data card (this fixes the order and the spelling)."""
    want = data_card_classes(card_text)
    p = [f"the data card has no row for target_class {k}" for k in range(1, N_CLASSES + 1) if k not in want]
    for i, e in enumerate(entries, start=1):
        if i in want and e.get("class") != want[i]:
            p.append(f"entry {i}: class is {e.get('class')!r}; the data card says {want[i]!r}")
    return p


def class_names(entries):
    """Names in issue-head order: element k - 1 is class k."""
    return [e["class"] for e in entries]


def by_name(entries):
    return {e["class"]: e for e in entries}
