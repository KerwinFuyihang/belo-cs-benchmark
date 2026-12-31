"""Read the BELO2 workbook by validated column identity. Never alter source cells."""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

import openpyxl

from belo_cr.matching import clean_gt_candidate_label, section_label

def split_figure_refs(figure_text: Any) -> List[str]:
    if not figure_text:
        return []
    text = str(figure_text).strip()
    if not text:
        return []

    # Extract explicit figure tokens and expand common shorthand used in the GT
    # table, including "Fig 1a,b", "Fig 1b-e", "Fig 1b, 2a", and "Fig 3,4".
    explicit_pattern = re.compile(
        r"(?i)\bfig(?:ure)?\.?\s*[_-]?\s*(\d+)(?:\s*([a-z])(?![a-z]))?"
    )
    explicit_matches = list(explicit_pattern.finditer(text))
    if explicit_matches:
        refs: List[str] = []

        def add_ref(number: str, suffix: str = "") -> None:
            refs.append(f"Fig {number}{suffix.lower()}")

        for match_index, match in enumerate(explicit_matches):
            base_number = match.group(1)
            base_suffix = (match.group(2) or "").lower()
            add_ref(base_number, base_suffix)

            tail_end = (
                explicit_matches[match_index + 1].start()
                if match_index + 1 < len(explicit_matches)
                else len(text)
            )
            tail = text[match.end():tail_end]
            stop_positions = [
                pos
                for marker in ("\n", "]", ")", "[", ";")
                if (pos := tail.find(marker)) >= 0
            ]
            if stop_positions:
                tail = tail[: min(stop_positions)]

            # Range shorthand whose first panel was captured by the explicit
            # token, for example "Fig 1b-e" or "Fig 2 c-f".
            leading_range = re.match(r"(?i)^\s*-\s*([a-z])(?![a-z])", tail)
            if base_suffix and leading_range:
                range_end = leading_range.group(1).lower()
                if base_suffix <= range_end:
                    for codepoint in range(ord(base_suffix) + 1, ord(range_end) + 1):
                        add_ref(base_number, chr(codepoint))
                tail = tail[leading_range.end():]

            shorthand_pattern = re.compile(
                r"(?i)(?<![a-z0-9])"
                r"(?:(?:(\d+)\s*)?([a-z])(?:\s*-\s*([a-z]))?|(\d+))"
                r"(?![a-z0-9])"
            )
            for shorthand in shorthand_pattern.finditer(tail):
                number_with_suffix = shorthand.group(1)
                suffix_start = shorthand.group(2)
                suffix_end = shorthand.group(3)
                number_only = shorthand.group(4)
                if number_only:
                    add_ref(number_only)
                    continue

                target_number = number_with_suffix or base_number
                start_letter = suffix_start.lower()
                add_ref(target_number, start_letter)
                if suffix_end:
                    end_letter = suffix_end.lower()
                    if start_letter <= end_letter:
                        for codepoint in range(ord(start_letter) + 1, ord(end_letter) + 1):
                            add_ref(target_number, chr(codepoint))

        return list(dict.fromkeys(refs))

    return []


@dataclass(frozen=True)
class Entry:
    index: int
    label: str
    text: str
    images: tuple


@dataclass
class Case:
    row: int
    id: str
    presentation: str
    images: tuple
    diagnostic: list
    initial: list
    update: str
    update_images: tuple
    revised: list
    gt: dict
    issues: list
    references: dict = field(default_factory=dict)


def numbered(text):
    starts = list(re.finditer(r"(?m)^[ \t]*(\d+)\.\s*(?=[a-zA-Z])", text))
    if not starts:
        return {1: text} if text else {}
    sections = {}
    prefix = text[:starts[0].start()].strip()
    if prefix:
        if starts[0][1] != "2":
            raise ValueError(f"Unnumbered prefix: {text[:50]}")
        sections[1] = prefix
    for i, m in enumerate(starts):
        key = int(m[1])
        if key in sections:
            raise ValueError(f"Duplicate entry {key}: {text[:60]}")
        end = starts[i+1].start() if i+1 < len(starts) else len(text)
        sections[key] = text[m.end():end].strip()
    return sections


def load_case(row, cells, root):
    cid = cells[0]
    pmc = re.match(r"PMC\d+", cid)[0]
    folder = Path(root) / pmc
    issues = []
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}:
            continue
        token = re.search(r"(?i)(?:^|_)fig(\d+[a-z]?)(?:_HTML)?\.?$", path.stem)
        if token:
            files.setdefault("Fig " + token[1].lower(), []).append(str(path))

    def resolve(refs, col):
        paths = []
        for ref in refs:
            hits = files.get(ref, [])
            if len(hits) != 1:
                issues.append(f"{col}: missing or ambiguous {ref}")
            else:
                paths.extend(hits)
        return tuple(dict.fromkeys(paths))

    def entries(j):
        text, figures = cells[j:j+2]
        col = chr(66+j)
        if not text or text.lower().startswith("no diagnostic stud"):
            return []
        if pmc == "PMC6408777" and j == 4:
            # Two successive items numbered 3; F explicitly has four positions.
            text = text.replace("3. Diagnostic Studies: pa", "4. Diagnostic Studies: pa")
        sections = numbered(text)
        if j == 4 and pmc == "PMC5719567" and text.startswith("Bacterial cultures were negative. "):
            # Unnumbered combined laboratory/culture results: do not expose both for one match.
            culture, labs = text.split(". ", 1)
            sections = {1: "Diagnostic Studies: laboratory examination\n" + labs,
                        2: "Diagnostic Studies: bacterial cultures\n" + culture + "."}
        refs = split_figure_refs(figures)
        grouped = numbered(figures) if re.match(r"^\d+\.", figures) else {}
        out = []
        assigned = set()
        for idx, block in sections.items():
            label = clean_gt_candidate_label(section_label(block, "Diagnostic Studies" if j == 4 else "Treatment"))
            if not label and pmc == "PMC3737109" and idx == 3:
                label = block.splitlines()[0].rstrip(" :")
            if not label:
                raise ValueError(f"{cid}: empty label in column {j+1}")
            if grouped:
                linked = split_figure_refs(grouped.get(idx, ""))
            elif len(sections) == 1:
                linked = refs
            else:
                # Unnumbered multi-study lists require explicit in-section evidence.
                linked = [ref for ref in refs if ref in split_figure_refs(block)]
                if pmc == "PMC4177153" and idx == 1 and j == 4 and "OCT" in label:
                    # Only OCT references Fig 1, and F specifies panel 1a.
                    linked = [ref for ref in refs if ref == "Fig 1a"]
            assigned.update(linked)
            out.append(Entry(idx, label, block, resolve(linked, col)))
        for ref in sorted(set(refs) - assigned):
            issues.append(f"{col}: unassigned {ref}")
        return out

    case = Case(row, cid, cells[2], resolve(split_figure_refs(cells[3]), "D"),
                entries(4), entries(6), cells[8], resolve(split_figure_refs(cells[9]), "J"),
                entries(10), dict(zip("1 2 3 4 5 6 7 8 8b 9 10".split(), cells[12:23])), issues)
    case.references = case.gt.copy()
    if bool(case.update) != bool(case.gt["8b"]) or bool(case.update) != bool(case.revised):
        raise ValueError(f"{cid}: inconsistent Q8b eligibility (I/K/U)")
    # GT rationales can contain retrospective outcome descriptions. Only carry
    # the actual items into later tasks, never the rubric or rationale fields.
    for q, entries in (("5", case.diagnostic), ("8", case.initial), ("8b", case.revised)):
        # Q8's annotation can include the *revised* plan. Use the same
        # time-specific GT labels in both arms, never the outcome bodies.
        case.gt[q] = "\n".join(e.label for e in entries)
    for q in ("6", "7"):
        raw = case.gt[q]
        if not raw or raw.lower().startswith("no diagnostic"):
            continue
        lines = re.findall(
            r"(?mi)^[ \t]*(?:\d+\.|•)?[ \t]*(?:diagnosis|(?:the )?most likely diagnosis)\s*:[ \t]*(.+)$",
            raw)
        if not lines:
            raise ValueError(f"Missing GT item: {cid} Q{q}")
        case.gt[q] = "\n".join(clean_gt_candidate_label(line) for line in lines)
    diag = {p for e in case.diagnostic for p in e.images}
    outcomes = {p for e in case.initial + case.revised for p in e.images}
    later = diag | outcomes | set(case.update_images)
    if diag & (outcomes | set(case.update_images)) or outcomes.intersection(case.update_images):
        issues.append("F/H/J/L: conflicting image stages; check temporal assignment")
    if later.intersection(case.images):
        issues.append("D: presentation image also assigned to later evidence; withheld initially")
        case.images = tuple(p for p in case.images if p not in later)
    if re.search(r"(?im)^\s*fig(?:ure)?\.?\s*\d", case.presentation):
        issues.append("C: figure caption in presentation; review for advance clues")
    return case


def load_cases(excel, root):
    if not Path(root).is_dir():
        raise FileNotFoundError(root)
    wb = openpyxl.load_workbook(excel, read_only=True, data_only=True)
    try:
        rows = wb.worksheets[0].values
        header = next(rows)
        expected = ["PMC IDs", "Subspecialty", "Case Presentation", "Figure to be presented in case",
                    "Result of Diagnostic", "Figure to be presented in diagnostic studies",
                    "Outcome of treatment plan/Q8", "Figure to be presented in treatment outcome/Q8",
                    "Post intervention findings", "Figure to be presented in post intervention",
                    "Outcome of revised treatment plan/Q8b", "Figure to be presented in revised treatment"]
        expected += [f"Qn {i}." for i in range(1,5)] + [q+"." for q in "5 6 7 8 8b 9 10".split()]
        for i, prefix in enumerate(expected):
            if not str(header[i]).strip().startswith(prefix):
                raise ValueError(f"Unexpected column {i+1}: expected {prefix}")
        cases = []
        for i, row in enumerate(rows):
            if not row[0]:
                continue
            cells = ["" if v is None or str(v).strip().upper() in {"NA","N/A"} else str(v).strip()
                     for v in row]
            cases.append(load_case(i, cells, root))
        if len(set(c.id for c in cases)) != len(cases):
            raise ValueError("Duplicate case ID")
        return cases
    finally:
        wb.close()
