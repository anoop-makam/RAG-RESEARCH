# CS388 Step 3 Validation Recovery

## Outcome

Recovered **one of the five invalid responses**, without another API call:
the Stormbreaker judgment had a complete JSON object with two stray escape
characters around the citation value's string delimiters. The original model's
`supported` label, explanation and literal quotation were retained.

The other **four remain unresolved**. Their quotes contain ellipses that omit
source material, rather than merely harmless whitespace or punctuation variants.
Uniquely anchored enclosing source contexts are supplied as **review candidates
only**; no source expansion is silently accepted as the model's quotation.

The 16 originally valid judgments remain unchanged. The derived representation
contains **17 usable structured model judgments: 16 supported and one
insufficient_evidence**, plus four unresolved cases. These are not 17 independently
verified facts. The two Hallmark Channel judgments retain their original supported
labels but carry explicit, independent full-claim support-review flags.

No paid API calls, model loading, retrieval, answer revision, or evaluation-set
execution occurred during recovery.

## 1. Sources inspected before implementation

Original live Step 3 run:

```text
cs388/results/verification/cs388-claim-verification-v1/
  verification_aca4315c185b7dbd8ded1524cc0417f92e8ffddfac84144ddbb3bbcfd4d0a527/
```

Inspected the original `pilot/verification_results.jsonl`, individual sealed
`pilot/records/*.json`, and all five invalid responses' exact model text,
quotations, retrieved passage IDs/full text, validation errors, finish reasons,
token counts and cached responses. Cache files are under
`cache/claim_verification/atomic_claim_extraction/<cache_key>.json`, reflecting
the documented legacy transport channel. The raw content, request payload,
response identity, finish reason and usage agree between records and caches.

All five calls completed with **finish reason `stop`**, with no truncation flag.
The failures were local quotation/JSON validation failures, not API request
failures or output-token exhaustion.

| Claim | Original failure | Input / output tokens | Diagnosis | Recovery |
|---|---|---:|---|---|
| Central Powers — Germany | `quotation_not_in_passage` | 879 / 173 | Two ellipses omit source content | Unresolved |
| Central Powers — Austria-Hungary | `quotation_not_in_passage` | 891 / 179 | Same two ellipses | Unresolved |
| Central Powers — Ottoman Empire | `quotation_not_in_passage` | 927 / 164 | Same two ellipses | Unresolved |
| Central Powers — Bulgaria | `quotation_not_in_passage` | 967 / 167 | Same two ellipses | Unresolved |
| Alex Pettyfer / Stormbreaker | `malformed_json` | 936 / 133 | Stray escapes on quotation-value delimiters | Recovered |

Exact original model text and all retrieved passages are preserved in the new
`diagnostics/<claim_id>.json` and `invalid_response_diagnostics.jsonl`, with cache
locations and matching-content checks. No original cache or record was edited.

## 2. Exact case identities

Recovered:

- `cs388_c_4508d59f1f7c78ee0873363dd44217e05c0b58933472d4f808888cc9046cc808`
  — Alex Pettyfer plays Alex Rider in the movie Stormbreaker.

Unresolved:

- `cs388_c_be82a0439c6583506bfb180dd1160c301753991591d69605dbbbb3acd44b9780`
  — The Central Powers in World War I were Germany.
- `cs388_c_0c12bfb2c19172b7bdbec10851b9754375c20a863fef963f4bdc4df6cb3830b7`
  — The Central Powers in World War I were Austria-Hungary.
- `cs388_c_49da9a6415824f83544fb52f435a9e50749c6691ec61e4b0508a0e21390a4d0b`
  — The Central Powers in World War I were the Ottoman Empire.
- `cs388_c_65ffac280a6804877cd64410ed9454a333c666ac8cb70eaccfa3066af651898b`
  — The Central Powers in World War I were Bulgaria.

Claim text and IDs remain exactly as stored in records; sentence-ending periods
above are display punctuation, not edits to the stored claims.

## 3. Quotation diagnosis and conservative alignment policy

All four invalid quotes cite:

```text
p_c88301bc246fd09fe74de9fce63055fd97ae5567e75aff6f748fdaeb8cb1d269
```

The original quotation shared by the four responses is:

```text
The Central Powers ... consisting of Germany, Austria - Hungary, the Ottoman Empire and Bulgaria -- hence also known as the Quadruple Alliance ... was one of the two main factions during World War I (1914 -- 18).
```

The source does not contain these ellipses. The first omission includes the
parenthetical list of translated names; the second includes `(German: Vierbund)
and a dash. The quote already uses the source's spaced `Austria - Hungary` form,
so a hyphen-spacing repair would not fix the actual failure.

The three quoted fragments each align uniquely and in order. Their enclosing
literal source context occupies Python-character offsets **[0, 385)**. The omitted
source gaps are **[18, 178)** and **[297, 320)**. The diagnostic records contain
the complete exact context, each anchor, both omitted strings and their offsets.
These are candidate source contexts, not accepted replacements or proof of support.

The implemented conservative matcher permits only:

- A unique literal span; or
- A unique span after whitespace collapse, typographic quote/dash mapping and
  removal of spaces adjoining an existing dash.

It preserves case, letters, numbers, negation, periods/commas and dash multiplicity.
It uses no fuzzy matching, spelling correction, entity substitutions or external
facts. Original and recovered quotations, exact source character offsets, matching
rule and ambiguity/failure reason are recorded. Repeated or unmatched spans stay
unresolved. An ellipsis cannot be normalized away, because expanding omitted
content exceeds formatting recovery. Actual expansion, if later accepted by a
human reviewer, must remain a separately documented decision.

Thus, **zero of the four actual quotation failures was automatically recovered**.
The formatting matcher is tested on synthetic whitespace/punctuation cases but
those synthetic successes are not counted as actual pilot recoveries.

## 4. Stormbreaker JSON recovery

The original response contains this malformed value:

```text
"quote": \"The film stars Alex Pettyfer as Alex Rider\"
```

The full object is complete, including the original `label: supported`, explanation,
citation ID, relation and closing delimiters. Parsing failed at character **371**,
where a backslash appears outside a string before the opening quote-value delimiter.

The narrow repair removes only the two stray backslashes at raw-response offsets
**[371, 372)** and **[415, 416)**. It inserts no content, labels, keys, braces or
explanations. A strict JSON parser then succeeds, and the unmodified Step 3
validator accepts the resulting judgment and exact citation.

The recovered quotation is:

```text
The film stars Alex Pettyfer as Alex Rider
```

It occurs uniquely at **[247, 289)** in retrieved rank-1 passage:

```text
p_9f5b9b88280c20b058e37bbe8fb046c4603cb47c438a9b2ba42ad9bfce2975d3
```

The original response, recovered JSON text, deleted characters and original offsets
are all retained. The algorithm only recognizes misplaced escapes on a `quote`
value's outer delimiters; it does not globally unescape JSON, change substantive
values, guess a label, complete truncated objects, or recover ambiguous malformed
responses. Duplicate keys and nonfinite JSON constants remain invalid.

## 5. Hallmark support-review flags

The following original judgments remain **supported**, exactly as the model labeled
them; no automated relabeling was performed:

- `cs388_c_07fbb322ae330f91ccacbe32d150a76bfe06c29cd5c975c4a9fcd4db48f50e65`
  — Hallmark Channel / DirecTV 1312 (HD).
- `cs388_c_3e8d814340d9ab8c7b6a143b3d73c8cb145a07379c9c574c487db8f7d0c0954a`
  — Hallmark Channel / DirecTV 312 (SD).

Both cite the exact 26-character passage:

```text
DirecTV 1312 (HD) 312 (SD)
```

Passage ID: `p_a15ee66a767eb3ea8040846a36e1986aba04ac5e1015a44ca5288c07b3a99bb9`.
The quote is literally valid at **[0, 26)**. However, that passage does not name
Hallmark Channel. Another retrieved passage describes Hallmark Movies & Mysteries
and channel 565, and mentions Hallmark Channel as a sister channel, but does not
explicitly establish the Hallmark Channel-to-1312/312 relationship.

The derived records and worksheet distinguish:

| Dimension | Recorded state |
|---|---|
| Original model prediction | Supported; unchanged |
| Literal quotation validity | True, checked directly against source text |
| Whether evidence establishes the full entity-number claim | Requires human review |
| Real-world factual truth outside this corpus | Not assessed |

The targeted flag is `channel_numbers_without_explicit_channel_identity`. It is
independent of extraction flags and quotation-recovery status, and is not a new
NLI prediction or gold judgment. All human-review fields remain blank. Existing
human entries from the original worksheet, if present, are separately preserved
as prior review data rather than copied into new judgments as if newly inspected.

## 6. New code, derived outputs and schemas

New implementation:

- `cs388/verification_recovery.py`: reversible formatting alignment, exact source
  mapping, review-only ellipsis candidates, strict/narrow JSON recovery and
  independent support-review flags.
- `cs388/experiments/recover_verification.py`: input/cache integrity checks,
  independent derived records, diagnostics, worksheet, source/code manifest and
  summary. It imports validation utilities but instantiates no API client.
- `cs388/tests/test_verification_recovery.py`: offline regression coverage.

Actual output directory:

```text
cs388/results/verification_recovery/cs388-step3-validation-recovery-v1/
  verification_aca4315c185b7dbd8ded1524cc0417f92e8ffddfac84144ddbb3bbcfd4d0a527/
    records/<claim_id>.json
    diagnostics/<invalid_claim_id>.json
    recovered_verification_results.jsonl
    invalid_response_diagnostics.jsonl
    verification_review.csv
    summary.json
    manifest.json
```

Derived records retain claim/answer/question identity, the original verification
status/label/error/citations/digest, raw response and historical usage metadata,
retrieved evidence, extraction flags, original proposed model label, derived status,
label/citations, JSON edit log, quote-alignment log and independent support flags.
`unresolved` records have null derived labels, even when raw model text says
supported. `recovered_judgment` means a representation was recoverable, not that
the model's support reasoning became factually correct.

The new review worksheet shows original versus derived statuses/labels, original
and derived citations, exact source evidence, recovery traces and support flags.
Human fields include quote-alignment acceptance, full-claim support and external
factual truth separately, plus notes/reviewer/reviewed. New human fields are blank
and preserved on rerun. Original claim/evidence associations cannot silently change.

The manifest hashes original response records, JSONL, summary, worksheet, caches,
source run manifest and new recovery code. The 16 valid originals are carried
forward unchanged in meaning. No original prediction, response or file is replaced.

## 7. Counts and interpretation

| Measure | Count |
|---|---:|
| Original claims | 21 |
| Originally valid judgments | 16 |
| Originally invalid responses | 5 |
| Invalid responses recovered | 1 |
| Invalid responses still unresolved | 4 |
| Derived structured judgments available | 17 |
| Derived model labels: supported | 16 |
| Derived model labels: insufficient_evidence | 1 |
| Targeted independent Hallmark support-review flags | 2 |
| New API calls | 0 |
| Evaluation questions executed | 0 |

The original experiment still has **16 valid and five invalid responses**. The
17 structured judgments are a separately versioned derived dataset. No change to
original performance measurements or hallucination-reduction claim is implied.

## 8. Tests, reproduction and preservation

Actual regression result:

```text
Ran 13 tests in 0.008s
OK
```

Coverage includes unique/ambiguous spans, reversible whitespace/Unicode/dash
formatting, missing/non-equivalent spans, unchanged valid JSON, exact two-character
delimiter repair, incomplete/other malformed JSON rejection, duplicate-key
rejection, unchanged original model judgments, independent Hallmark support flags,
truncation rejection and the actual five saved responses. Tests block network
access and make no paid requests.

From repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest cs388.tests.test_verification_recovery -v
```

Reproduce offline recovery:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.recover_verification
```

The command requires exactly one existing live pilot unless `--source-run` is
provided. Outputs are immutable except preserved human worksheet entries;
repeated recovery uses the same sources/policy, not new model responses.

CS391 preservation check:

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

All **230 pre-existing CS388 files** captured before recovery remain unchanged,
including original Step 3 records/caches/worksheets, frozen Step 2 configuration,
answers and claims. Original Step 3 and Step 2 source hashes remain valid. The
CS391 check retains **1,737 unchanged baseline entries** in its defined scope;
private `.env` is checked by metadata only, and environments/Git/caches/symlinks
are excluded by that check. Additional source-artifact hashes are checked before
and after this recovery.

The four unresolved cases require explicit human source/entailment review or a
separately authorized future protocol; no automatic expansion or new paid calls
were used. Answer revision and the 50-question evaluation remain unexecuted.
