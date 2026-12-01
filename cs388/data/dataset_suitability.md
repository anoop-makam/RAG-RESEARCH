# Dataset suitability for the proposed CS388 experiment

Inspected November 30, 2026. This is a development-data inspection, not a
factuality evaluation. No answers were generated, no retrieval quality was
measured, and no gold claim labels were manufactured.

## Inspected material and selection status

The source is the existing processed `LLukas22/nq-simplified` dataset, revision
`d0b4aa2c6b142fda852d4f4f371c1134560b69fa`. Inspection covered the 50 validation
question texts, context-length statistics, source excerpts, and the complete
contexts of all ten questions selected by the new seed-42 development proposal.
The corpus has 696 exact-deduplicated contexts from 700 CS391 questions. The
validation source contexts range from 26 to 14,088 characters, with a median of
525.5; three are shorter than 100 characters. The whole corpus ranges from 9 to
48,026 characters. Length alone is not an evidence sufficiency measure.

The new default proposal samples ten development questions from CS391 validation
and 50 evaluation questions from CS391 training. Neither pool is automatically
pristine: both participated in the earlier research. CS391 test questions are
excluded by configuration and reader guards. Selection is deterministic but
**not frozen or approved as a final holdout**. No evaluation-question outcomes
were inspected and no selection file was written. Any later expanded questions
need their own IDs, documented provenance, and a finalized evaluation protocol.

## Concrete development examples

The ID prefixes below refer to original question IDs, not new annotations.
Context observations describe what the stored text says; they are not independent
real-world truth judgments or counted atomic-claim labels.

| Original ID prefix | Question/topic | Context observations | Suitability implication |
|---|---|---|---|
| `q_c6ea44e8` | Who won the 2014 FIFA World Cup? | 431 characters: winner, opponent, score, title history, and regional tournament context. | Several related facts are available, although the original question asks for one entity. Avoid requiring unrelated elaboration. |
| `q_0fe0f087` | Adobe Illustrator file format | 232 characters: AI format, developer, vector drawings, EPS/PDF representation, extension. | A brief explanation can contain multiple propositions; a long paragraph would exceed the supplied content. |
| `q_095924bb` | Why did the First World War break out? | 488 characters: assassination, date/location, ultimatum, and alliance escalation. | Better suited to a short multi-sentence explanation than a simple entity question; causal simplification still requires careful review. |
| `q_3c1b423b` | Who rebuilt Jerusalem's walls in the Bible? | 440 characters: Nehemiah, textual/historical setting, governorship, name/pronunciation. | Some contextual facts exist, but the question is attribution-based. Distinguish statements about a text from independent historical verification. |
| `q_362719d8` | Telescope ability to see detail | 376 characters: optical limits and empty magnification. | The context does not directly provide a clean definition matching the question's wording. Do not force several assertions or assume annotation completeness proves sufficiency. |
| `q_34c62acf` | Actor playing Alex Rider in Stormbreaker | 551 characters: cast, film year/director, novel adaptation, production countries. | Several related facts are present, but requested answer length should remain bounded and relevant to the actor question. |
| `q_10437448` | Writer of Don't Take the Girl | 483 characters: writers, performer, release, album, chart facts. | Potential for a short source-grounded description; added biography or motivations would need other evidence. |
| `q_0f3dc42b` | Central Powers in World War I | 768 characters: members, opposing alliance, origins and joining chronology. | Multiple related claims are plausible subjects for a bounded explanatory answer. Retain temporal qualifications. |
| `q_b33adb11` | Hallmark channels on DirecTV | Only 26 characters: `DirecTV 1312 (HD) 312 (SD)`. | Poor candidate for forced multi-sentence generation; minimal context, provider/date ambiguity, no supporting background. |
| `q_0eb5951b` | Performer of I Won't Give Up | 518 characters of infobox-style text: performer, album, release, recording, genre, credits. | Multiple fields exist, but flattened table structure and repeated entries can cause incorrect associations during claim extraction. |

Other inspected validation examples illustrate additional risks. A Cracker Barrel
store count is explicitly dated September 18, 2012. Questions about upcoming TV
episodes rely on old release announcements. A 67-character Home and Away context
uses only the surname “Schmid,” leaving entity resolution underspecified.
These are reasons to preserve dates, ambiguity, and abstention rather than judge
all historical statements against an implicit present-day interpretation.

## Can these questions support multi-sentence answers?

Some can support two or three relevant sentences; others naturally call for a
single name, number, or date. The evidence does not justify a universal minimum
sentence or claim count. Requiring every answer to contain three to five claims
would encourage unsupported background, irrelevant facts, repetition, or loss of
important qualifiers. Sentence count also does not equal atomic claim count.

Existing references are extractive answer spans with character offsets. They are
not complete multi-claim answers, exhaustive evidence judgments, or a paragraph
factuality gold standard. Best-reference EM/F1 cannot establish factual accuracy
for new explanatory material.

## Evidence limitations

- The corpus consists of answer-bearing contexts, rather than an unbiased
  Wikipedia collection with independently sampled distractors. It shares sources
  across the earlier CS391 splits.
- A source relevant to the original question need not support every generated
  claim. Claim retrieval may find no evidence simply because the corpus lacks it.
- Semantic retrieval embeds at most the cached model's 256-token input window,
  while returning the full context. Long flattened tables and later facts can be
  poorly represented. No chunking was added in Step 1.
- Source IDs preserve exact text identity, but processed rows lack article URLs,
  titles, revision dates, and broad contradictory evidence.
- A high cosine score is lexical/semantic proximity, not entailment. Absence of
  evidence must not be converted into a contradiction label.

## Recommendation before freezing evaluation

Keep all ten proposed development questions visible as a suitability pilot rather
than silently replacing weak cases. Decide in development whether to allow short
answers/abstention or introduce clearly marked expanded questions. A possible
future task asks for a direct answer plus only closely related context supported
by retrieved text, without imposing a minimum number of facts. That prompt is a
proposal and has not been implemented or tested.

The existing data can support a limited, retrospective evidence-verification
study. A robust multi-claim evaluation may require separately defined expanded
questions or another dataset, plus independent claim-level human annotations.
Any expansion or eligibility filtering must be documented before evaluation
outcomes, with new identifiers and stable source mappings. Do not select cases
because verification happened to improve them. Keep evidence-supportedness,
real-world factual correctness, coverage, uncertainty, and false corrections
separate in later evaluation.
