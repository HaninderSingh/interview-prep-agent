# Interview notes: retrieval systems

Working notes for a retrieval-heavy interview. Written for recall, not for
publication, so sections are uneven in depth.

## Chunking

Boundary-aware splitting beats fixed-width. Prefer paragraph breaks, then line
breaks, then sentence ends, then spaces. A fixed cut lands mid-sentence and the
chunk reads as a fragment.

Measured on a table-heavy corpus: at 500 characters a single chunk held eight
separate concepts, so queries about any one of them returned whichever concept
dominated the embedding. At 250 the concepts separated but chunks began
mid-sentence. Settled on 350.

### Heading breadcrumbs

Prefix each chunk with its heading path. A table row on its own carries no
subject, so it never matches a query naming the system it belongs to. Adding the
path made a previously unretrievable table the top hit.

Overlap does not substitute for this. Overlap reaches back a fixed short
distance; a heading can be 1,500 characters above the chunk.

## Retrieval

Cosine similarity has no absolute floor. Unrelated text scored about 0.40 against
a query where the correct chunk scored about 0.46 — a lead of 0.06. Absolute
thresholds are therefore unusable on this corpus, and the retriever cannot report
that nothing relevant exists.

Query composition matters more than expected. Querying on a question alone drifts
toward generic material, because the question's vocabulary is generic. Topic plus
question keeps the anchor and adds the refinement.

## Evaluation

| Metric            | What it measures                                     |
| ----------------- | ---------------------------------------------------- |
| Faithfulness      | Whether the answer is supported by retrieved context |
| Answer relevance  | Whether the response addresses the question          |
| Context precision | Whether the retrieved context is relevant            |
| Context recall    | Whether the necessary information was retrieved      |

Precision scores chunks independently, so every chunk can be relevant while the
set is missing the one that links them. High precision with low answer relevance
points at generation or at missing recall, not at ranking.

### Cheap diagnostic

Hand the model the chunks you believe are correct and ask the same question. If
the answer improves, retrieval was the problem. If it does not, generation is.
One experiment, no new instrumentation.

## Structured output

Nested response models emit $defs and $ref in the generated JSON schema, and the
model returns an empty object. Flat schemas only. Print the schema when a
structured call returns nothing — guessing at the cause wastes more time than
reading it.

On a truncated response the tool-use block is cut and only partial JSON arrives.
Required fields turn that into a validation error; optional fields let half a
result through silently. Check the stop reason before parsing.
