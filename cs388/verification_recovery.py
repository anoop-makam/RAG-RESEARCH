"""Conservative, deterministic recovery helpers; no HTTP/model operations.

Formatting alignment changes representation only. Ellipsis expansion is never an
accepted repair: a uniquely anchored enclosing context is only a review candidate.
"""

import json
import re

VERSION = "cs388-step3-validation-recovery-v1"
PUNCTUATION = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                           "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-"})


class RecoveryError(ValueError):
    pass


def normalized_text(text):
    """Limited formatting equivalence plus reversible original-character mapping.

    Case, letters, numbers, periods, commas, negation and dash multiplicity stay
    unchanged. Whitespace is collapsed; spaces adjoining a dash are ignored.
    No accent stripping, word substitution, fuzzy similarity or semantic matching.
    """
    chars, spans = [], []
    for i, char in enumerate(text):
        value = " " if char.isspace() else char.translate(PUNCTUATION)
        if value == " " and chars and chars[-1] == " ":
            spans[-1] = (spans[-1][0], i + 1)
        else:
            chars.append(value); spans.append((i, i + 1))
    kept = [i for i, char in enumerate(chars) if not (
        char == " " and (i == 0 or i == len(chars) - 1 or chars[i - 1] == "-" or chars[i + 1] == "-"))]
    return "".join(chars[i] for i in kept), [spans[i] for i in kept]


def _locations(needle, text):
    positions, offset = [], 0
    while needle:
        start = text.find(needle, offset)
        if start < 0:
            break
        end = start + len(needle)
        # Never recover a word fragment from inside a different word.
        left_ok = not (needle[0].isalnum() and start and (text[start - 1].isalnum() or text[start - 1] == "_"))
        right_ok = not (needle[-1].isalnum() and end < len(text) and (text[end].isalnum() or text[end] == "_"))
        if left_ok and right_ok:
            positions.append((start, end))
        offset = start + 1
    return positions


def align_quote(quote, passage):
    result = {"original_quote": quote, "recovered_quote": None, "start": None, "end": None,
              "status": "unresolved", "reason": None, "matching_rule": None}
    if not isinstance(quote, str) or not quote.strip() or not isinstance(passage, str):
        return dict(result, reason="invalid_quote_or_passage")
    exact = _locations(quote, passage)
    if len(exact) == 1:
        start, end = exact[0]
        return dict(result, status="original_exact", recovered_quote=passage[start:end],
                    start=start, end=end, matching_rule="unique_literal_match")
    if len(exact) > 1:
        return dict(result, reason="ambiguous_literal_matches")
    if "..." in quote or "\u2026" in quote:
        return dict(result, reason="ellipsis_omits_source_content_not_formatting")
    normalized_quote, _ = normalized_text(quote)
    normalized_passage, mapping = normalized_text(passage)
    matches = _locations(normalized_quote, normalized_passage)
    if len(matches) != 1:
        return dict(result, reason="ambiguous_formatting_matches" if matches else "no_formatting_equivalent_span")
    a, b = matches[0]
    start, end = mapping[a][0], mapping[b - 1][1]
    recovered = passage[start:end]
    if normalized_text(recovered)[0] != normalized_quote:
        return dict(result, reason="normalization_boundary_mismatch")
    return dict(result, status="recovered_formatting", recovered_quote=recovered, start=start, end=end,
                matching_rule="unique_whitespace_typographic_punctuation_and_dash_spacing_match")


def ellipsis_review_candidate(quote, passage):
    """Expose omitted source context without accepting/replacing an ellipsis quote."""
    pieces = re.split(r"\.{3}|\u2026", quote)
    if len(pieces) < 2 or any(not p.strip() for p in pieces):
        return None
    anchors = [align_quote(piece.strip(), passage) for piece in pieces]
    if any(a["status"] == "unresolved" for a in anchors):
        return None
    if any(a["end"] > b["start"] for a, b in zip(anchors, anchors[1:])):
        return None
    start, end = anchors[0]["start"], anchors[-1]["end"]
    return {"candidate_only": True, "automatically_accepted": False,
            "start": start, "end": end, "exact_source_context": passage[start:end],
            "anchors": anchors,
            "omitted_source_gaps": [{"start": a["end"], "end": b["start"],
                                      "text": passage[a["end"]:b["start"]]}
                                     for a, b in zip(anchors, anchors[1:])],
            "warning": "Contains source content absent from the model quote; human review only, not a recovered judgment."}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RecoveryError("duplicate_json_key")
        result[key] = value
    return result


def _constant(value):
    raise RecoveryError("nonfinite_json_constant")


def strict_json(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_constant)


def _outside_string(text, position):
    inside, escaped = False, False
    for char in text[:position]:
        if inside:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                inside = False
        elif char == '"':
            inside = True
    return not inside


def recover_json(text):
    """Only remove stray escape characters around a quote-value's delimiters.

    No general JSON repair, closing incomplete objects, invented values, global
    unescaping, or correction of a predicted label/explanation is permitted.
    """
    result = {"original_text": text, "recovered_text": None, "status": "unresolved",
              "edits": [], "reason": None, "parsed": None}
    try:
        parsed = strict_json(text)
    except RecoveryError as exc:
        return dict(result, reason=str(exc))
    except (ValueError, TypeError):
        pass
    else:
        return dict(result, status="original_valid_json", recovered_text=text, parsed=parsed)
    if not isinstance(text, str):
        return dict(result, reason="not_text")
    # Narrow observed defect: `"quote": \"literal text\"`. Embedded quotes,
    # backslashes, newline content, or other malformed fields are not repaired.
    pattern = re.compile(r'"quote"\s*:\s*(?P<left>\\)"[^"\\\r\n]*(?P<right>\\)"(?=\s*[,}])')
    current, positions, edits = text, list(range(len(text))), []
    for _ in range(32):
        candidates = [m for m in pattern.finditer(current) if _outside_string(current, m.start())]
        if len(candidates) != 1:
            return dict(result, reason="no_unique_narrow_delimiter_repair", edits=edits)
        match = candidates[0]
        deletion_positions = (match.start("left"), match.start("right"))
        for index in deletion_positions:
            edits.append({"original_start": positions[index], "original_end": positions[index] + 1,
                          "deleted_text": "\\", "inserted_text": "",
                          "reason": "stray_escape_on_quote_value_delimiter"})
        keep = [i for i in range(len(current)) if i not in deletion_positions]
        current = "".join(current[i] for i in keep)
        positions = [positions[i] for i in keep]
        try:
            parsed = strict_json(current)
        except RecoveryError as exc:
            return dict(result, reason=str(exc), edits=edits)
        except ValueError:
            continue
        return dict(result, status="recovered_delimiter_escaping", recovered_text=current,
                    parsed=parsed, edits=edits)
    return dict(result, reason="repair_bound_exceeded", edits=edits)


def support_review_flags(record):
    """Independent entailment-review annotations, never replacement labels."""
    target_claims = {
        "The Hallmark Channel is on DirecTV channel 1312 (HD)",
        "The Hallmark Channel is on DirecTV channel 312 (SD)",
    }
    flagged = record["claim_text"] in target_claims
    passages = {p["passage_id"]: p["text"] for p in record["evidence"]}
    checks = [{"passage_id": c["passage_id"], "quote": c["quote"],
               "exact_substring": c["passage_id"] in passages and c["quote"] in passages[c["passage_id"]]}
              for c in record.get("citations", [])]
    return {"requires_targeted_support_review": flagged,
            "flags": ["channel_numbers_without_explicit_channel_identity"] if flagged else [],
            "quote_provenance": "checked_separately_from_entailment",
            "original_quote_checks": checks,
            "all_original_citations_exact": all(c["exact_substring"] for c in checks) if checks else None,
            "full_claim_support": "requires_human_review" if flagged else "not_independently_assessed",
            "outside_corpus_factual_truth": "not_assessed",
            "original_model_label_retained": True,
            "reason": ("The cited DirecTV-number fragment does not name Hallmark Channel. The other Hallmark "
                       "Movies & Mysteries passage does not explicitly link Hallmark Channel to 1312/312. "
                       "Exact quotation validity does not establish that entity-number relationship.") if flagged else ""}
