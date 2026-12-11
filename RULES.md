# RULES

Rules for anyone working in this repository, human or AI agent. Read this before changing anything.

## Structure is fixed

```
law-docs-retrieval/
├── teacher_notes.md      grading rubric: read-only
├── slides/               course slides: read-only
├── datasets/             read-only data
│   ├── cranfield/        docs.txt, queries.txt, qrels.json, qsrc.json, map_scores.json
│   └── vbpl/             docs-00.txt, docs-01.txt, queries.txt, qrels.json, qsrc.json
├── source-code/
│   ├── terms/terms.py    library: term strategies (text -> terms)
│   ├── index/index.py    library: indexing strategy, stores the index somewhere
│   ├── query/query.py    library: query-answering strategy, reads the stored index
│   ├── pipeline.py       wiring of terms / index / query, scored by eval/eval.py
│   ├── eval/eval.py      scores pipeline.py against a dataset
│   └── app.py            UI/UX on top of pipeline.py
└──

- Do not create, rename, move or delete top-level folders, or any file or folder listed above.
- Put code in the file that owns that job. A helper used by one library goes inside that library's folder
  (e.g. `terms/vi_stopwords.py`), never at the top of `source-code/` or the repo root.
- No new top-level scripts, notebooks, config files or folders without the repo owner's approval.
- Built indexes are stored by `InvertedIndex` in `source-code/index/storage/` as `*.pkl` (committed).
- Other generated output (run results, caches) goes in `miscellaneous/`, never in `datasets/` or `source-code/`.

## Data

- `datasets/` is read-only. Never edit, re-format, re-split or add files there.
- Format (same for every dataset):
  - `docs*.txt`: one document per line, `<docid>\t<text>`
  - `queries.txt`: one query per line, `<qid>\t<text>`
  - `qrels.json`: `{qid: {docid: 1}}` (binary relevance)
  - `qsrc.json`: `{qid: source collection}`
- `datasets/vbpl/` documents are split into `docs-00.txt`, `docs-01.txt` (each under 100 MiB for GitHub).
  Read them in order as one corpus; do not merge them back into one file in the repo.
- `datasets/cranfield/` mixes 7 collections; `qsrc.json` says which (`"cran"` = Cranfield proper).
- Never commit a file larger than 99 MiB.

## Scope: follow the course

- Grading follows `teacher_notes.md` and the formulas in `slides/`. Use the slide conventions, not library defaults.
- Build the inverted index and query processing by hand. Do not use a search library (Whoosh, Lucene,
  Elasticsearch, rank_bm25, FAISS, …) for the parts being graded.
