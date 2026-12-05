# Interview Prep Agent

A mock technical interviewer that builds its questions from a job description and
your own notes, scores your answers, adapts the difficulty as it goes, and ends
with a study plan for the topics you were weakest on.

It is a **deterministic workflow with three LLM-backed nodes**, not a multi-agent
system. Routing, difficulty and topic progression are plain code. The model is
used for three things only: reading a job description, asking a question, and
judging an answer.

---

## Running it

```bash
uv sync
```

Create a `.env` file in the repo root containing `ANTHROPIC_API_KEY=your-key`.

From a job description, which decides the role and the topic list:

```bash
uv run interview-prep-agent --jd data/sample_jd.txt --notes data/sample_notes.md
```

Or a single topic, for any subject at all — the prompts carry no domain of their own:

```bash
uv run interview-prep-agent --role "Product Owner" --topic "stakeholder prioritisation" --notes my_notes.md
```

`--debug` prints the retrieved chunks and the per-answer gap lists.

---

## How it works

```
START
  → retrieve_context            notes relevant to the current topic
  → ask_question                one question, at the current difficulty
  → collect_answer              interrupt(); waits for the candidate
  → retrieve_evaluation_context notes relevant to this question
  → evaluate_answer             score, feedback, gaps
  → route                       adjust difficulty, advance topic
      ├── continue → retrieve_context
      └── done     → coach → END
```

The interrupt is a real pause: a checkpointer holds the state, and the CLI
resumes the graph with `Command(resume=answer_text)`. The same mechanism would
let a web frontend pick a session up later.

Retrieval is Qdrant in local file mode with `fastembed`
(`BAAI/bge-small-en-v1.5`, 384 dimensions). Nothing leaves the machine except
the model calls.

---

## Decisions worth explaining

### Asking questions

**Difficulty changes the reasoning an answer needs, not the number of things
asked.** The first version produced 80-word questions with four asks joined by
"and", because the only lever the model had for making a question harder was
making it bigger. Saying that difficulty is about depth, capping the length, and
forbidding joined asks brought questions to around 20 words with one ask — and
the difficulty-5 question is now shorter than the difficulty-3 one.

**The same rule was ignored in the system prompt and followed in the user
message.** The rubric prescribed a different form of question at each level, and
at the top level the model kept producing another diagnosis instead of a
decision. As one line among two dozen system rules it was ignored three times.
Computing the required form per call and placing it immediately before the
instruction, at the end of the user message, made it hold first time. Same
words, different position.

### Retrieval

**Every chunk carries its heading path.** A chunk cut out of a markdown table is
a row with no subject — `| Retrieval results | Top-5 relevant results |` says
nothing about which system it belongs to. Prefixing the heading breadcrumb
(`12. Your Project > Technical points`) gives the chunk its position back.
Measured: the table holding a project's own implementation details was not
retrievable at all before this, and is the top hit after.

**Overlap and breadcrumbs solve different problems.** Overlap looks back a fixed
short distance and protects a sentence that straddles a cut. A breadcrumb reaches
the structural parent however far away it is. With a 350-character chunk and a
heading 1,500 characters above it, overlap cannot reach the heading — the two are
not substitutes.

**Chunk size is 350, measured rather than chosen.** At 500, a single chunk held
eight RAG concepts in one vector, so no query could separate them: asking about
reranking returned the chunk-size definition. At 250, discrimination improved and
the reranking content surfaced, but chunks began mid-sentence. 350 is the point
where both costs are tolerable on this corpus. Breadcrumbs are what made the
smaller sizes viable at all, since the heading now travels with the fragment.

**The evaluation query is the topic plus the question, not either alone.** The
question alone drifts: its generic vocabulary pulls in generic sections and the
anchor to the specific subject is lost. The topic alone is too broad to tell one
question from another. Concatenating them keeps the anchor and adds the refinement.

### Structured output

**Response schemas are flat.** A nested Pydantic model makes
`model_json_schema()` emit `$defs` and `$ref`, and the model returns `{}`.
Printing the schema is what proved it, after two wrong guesses about the cause.
The learning plan is now generated one topic at a time against a flat schema.

**Truncation is a silent failure, so it is checked explicitly.** When a response
hits `max_tokens`, the `tool_use` block is cut off and the SDK surfaces whatever
partial JSON it can parse. `call_structured` inspects `stop_reason` before
parsing and raises with the tool name and the budget in the message.

**A field in the schema beats a rule in the prompt.** A prompt rule saying to use
the notes "when the material actually covers the question" was ignored — the
escape clause became the default. Adding `missed_from_notes` to the response
model forced the model to read the material in order to fill it, because a forced
tool call has no option to skip a key it is given.

**A field defaults where empty is legitimate and is required where empty means
something broke.** `missed_from_notes` is empty whenever the notes do not cover
the question, which is an ordinary outcome, so it has a default and an omission
does not crash a run. `missed_points` being empty on a mid-scoring answer means
the evaluator found no gaps in an incomplete answer, which is not ordinary, so it
stays required.

### Evaluation and coaching

**The evaluator tests; the coach teaches.** The same feedback cannot both withhold
the answer and supply it. Resolved by phase: during the interview, feedback names
what the answer did not address and stops there, and a non-answer gets a score and
one sentence. After the interview, the coach has the gaps and the notes and is free
to be explicit.

**The router has no LLM in it.** Difficulty changes on score bands and topics
advance on a count, both in code. Routing that is deterministic is testable, and
`should_continue` is a pure predicate — LangGraph may call a conditional edge more
than once, so a side effect there would move the topic twice.

**Empty answers are scored in code, not by the model.** On an empty string the
model anchored to the middle of the rubric and returned a 4 or 5. A deterministic
guard returns 1 without spending a call.

**Topic classification uses the median, not the mean.** Three answers of 7, 9 and 1
average to 5.67 and mark an otherwise strong topic weak, because one skipped
question is not evidence of weakness. The median ignores a single outlier. This
only holds for an odd number of questions per topic, which is why that constant is 3.

**The plan covers the three weakest topics, not all of them.** Eight topics with
five action items each is forty items, and each item is hours of work. All weak
topics are still reported; only the worst three get a plan.

**The rubric scores coverage as well as correctness.** A one-sentence answer to a
multi-part question scored 7: it mentioned a tradeoff, and that satisfied the band
for mechanics and tradeoffs. Nothing in the rubric asked whether the answer
covered what was asked. Capping partial answers moves it into the shallow band
where it belongs.

The first attempt rewrote the band boundaries as well, which shifted every score
down a point and pushed a good answer out of range — a change of scale rather
than a new dimension. The cap is a separate line now and the bands are untouched.

### Mechanics

**The embedding model and the vector client are created lazily.** Importing the
retriever used to load the model and open the local store, which is why
`--help` raised an `ImportError` from the client's finaliser at interpreter
shutdown: printing a usage message should not touch a database. The same
import-time work made the test suite 76x slower before `__init__.py` was emptied.

**Extraction that comes back empty raises rather than returning nothing.** A
scanned PDF has no text layer, so a silent empty result would ingest zero chunks
and run a whole interview on no context, with generic questions and no error to
explain them. Same family as the truncation case: the failure has to be made loud
at the point it happens.

---

## How a bug was actually found

The evaluator was ignoring the notes. The first theory was the prompt, so the
prompt rule was rewritten. The second was the schema, so a required field was
added. Neither worked.

The third step was to print the retrieved chunks. The material was never in the
context: the valuable content lived in markdown tables, tables chunk badly, and
their embeddings never matched the query. The field had been reporting honestly
all along — there was nothing in the context to report.

Two assumptions, both plausible, both wrong, and the answer came from
instrumentation rather than reasoning. The `--debug` flag exists because of this.

---

## Tests and evals

```bash
uv run pytest                      # 45 tests, no API calls
uv run python evals/run_evals.py   # 7 cases, 7 API calls
```

The split is deliberate. Everything that can be checked without a model call is a
test: chunking, breadcrumbs, median classification, focus-topic selection,
retrieval against a committed fixture, and the feedback rule checker. Only score
calibration needs the model, so it lives in `evals/` and is never collected by
pytest — a test suite that costs money gets run less often.

The eval cases build their context by ingesting a committed notes file and
retrieving on topic plus question, which is the same path the graph takes. An
earlier version hand-fed the context and every case passed on the first run,
because a case handed perfect context is easier than production.

Two of the tests are worth singling out. One asserts that a table row is
retrievable through a query that matches only its breadcrumb; delete the
breadcrumb logic and it fails. Another asserts that an unrelated query still
returns chunks. That one passes because cosine similarity has no floor, and it is
written to fail the day a relevance gate is added.

---

## Known limitations

**Scores move by a point between runs.** The same answer has scored 5 and 6 on
different runs, and another has scored 7, 8 and 9. The eval ranges are therefore
aligned to the rubric's own bands rather than to exact numbers, because a range
narrower than the variance measures noise instead of quality. Resolving a
one-point difference would need each case run several times with the median taken.

**The rule checker catches leak shapes, not leaks.** Feedback that reveals part of
the answer in plain prose, using no banned phrase and no parenthetical list,
passes it. Three prompt revisions and two checker revisions each closed one shape
and missed the next, and one checker rule fired on a grammatical comma rather
than a list. The lexical approach was stopped rather than extended: catching this
properly needs a model judging a model, which would itself need validating
against labelled examples first.

**Questions on a narrow topic still overlap.** Three questions about one metrics
table tend toward the same diagnosis in different words. The form rule separates
them by difficulty, but a corpus with little to say about a topic limits how
different three questions can be.

**Similarity has no floor.** An unrelated query still returns chunks — measured at
roughly 0.40 for text with nothing to do with the query, against a lead of about
0.06 for the correct answer. There is no relevance gate yet, so the prompt asks
the model to ignore material that does not fit, which is a mitigation and not a fix.

**PDF notes work but retrieve worse than markdown.** The heading breadcrumb that
makes a chunk retrievable comes from markdown headings, and a PDF gives flat text
with none, so chunks fall back to carrying no subject. A job description as a PDF
is unaffected, since it is read once for its role and topics rather than
retrieved from.

**Notes made of definitions add nothing.** Retrieval only helps where the notes
contain something the model does not already know. A glossary of standard terms is
already in the training data; a project's own numbers and decisions are not.

**Notes with embedded image URLs put noise in chunks.** Plain markdown works best.

**The vector index is rebuilt from each session's upload.** Qdrant runs in local
file mode and the app ingests the user's notes at the start of every session, so
the index is never expected to survive a restart. That is why an ephemeral deploy
filesystem is not a problem here. A variant that served a persistent shared corpus
instead would need a volume or a managed instance.

**Only one process can use the vector store at a time.** Local file mode takes an
exclusive lock on its directory, so the retrieval tests fail while the app is
running, two app instances cannot share a machine, and a restarting worker can
collide with the one it replaces. Per-session collections isolate data between
users but do not make the store concurrent.

**Terminal input truncates long answers.** Pasting a long multi-line answer into
the CLI loses content before the program sees it. The web UI is the fix, not a
change to the reader.

---

## Web UI

```bash
uv run streamlit run app.py
```

Upload your notes, then either a job description or a role and one topic. Long
answers go in a text area, so nothing is truncated. Each browser session gets its
own Qdrant collection, so concurrent users do not overwrite each other's notes.
Interview state is held in memory: restarting the server loses in-flight sessions.

Setting `APP_PASSWORD` puts a shared password in front of the app. It exists to stop
a public URL spending the owner's API budget, not to secure anything. Leaving it
unset disables the gate.

### Voice

Optional. Typing works exactly as before and nothing needs configuring: no API
key, no new setting, no paid service.

- **Hear the question.** A speaker button next to each question reads it aloud
  using the browser's built-in `speechSynthesis`. If the browser lacks it, the
  button is hidden and the question is still on screen.
- **Dictate an answer.** A Dictate button uses the browser's built-in speech
  recognition (language `en-IN`). The transcript is appended to the answer box, so
  you can speak, correct, and speak again.

Dictation works in **Chrome and Edge only**. In Safari and Firefox the control is
hidden and the app says voice input needs Chrome or Edge.

The transcript is never submitted automatically. It lands in the answer box as
ordinary editable text, and you press Submit as usual. Browser recognition is less
accurate than a paid model, especially on technical terms, so reviewing and
correcting it before it is scored is the point of the design.

**Privacy:** recognition is not local. Chrome and Edge send the audio to their
vendor's speech service to transcribe it. Nothing is sent to this app's server
except the resulting text. Do not dictate anything you would not send to that
service.

The answer box is a plain text area with a Submit button, not a Streamlit form,
so that dictation can append to text you have already typed.

_Screenshot: TODO_