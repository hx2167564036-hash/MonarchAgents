# Example: what a run looks like

## Sample question

> What is the current state of multi-agent LLM systems, and what are their
> main limitations?

Run it with:

```bash
python -m researchcrew.main "What is the current state of multi-agent LLM systems, and what are their main limitations?" -o output/report.md
```

## Expected output shape

The report is a Markdown file produced by the Writer agent (and revised if
the Critic asks for changes). It is **not** a fixed template — the Writer
chooses section headings to fit the question — but a typical report looks
like this:

```markdown
# <title derived from the question>

<2-3 sentence summary answering the question directly>

## <Section 1: e.g. How multi-agent systems work>

...

## <Section 2: e.g. Where they are used>

...

## <Section 3: e.g. Limitations and open problems>

...

## Sources

- https://...
- https://...
```

Notes on the shape:

- The summary comes first, then sections with headings, then a **Sources**
  section listing the URLs the Researchers actually used.
- Every claim should be traceable to a finding; the Writer is instructed
  not to invent facts, numbers or sources. If the evidence is thin on a
  point, the report says so instead of filling the gap.
- The report is written in the same language as the question.
- The Critic may send the draft back for up to `max_revisions` rounds
  (default 2, see `config.yaml`); the saved file is the final draft.

The sketch above is illustrative only — it is not the output of a real run.
