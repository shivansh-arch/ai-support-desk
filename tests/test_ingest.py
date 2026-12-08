from app.ingest import chunk_markdown, load_docs

DOC = """# Returns & Refunds

Intro line about returns.

## Return window
You can return most items within 30 days.

## Refund timing
Refunds take 5–7 business days.

### Bank delays
Banks may take longer.

## Empty section
"""


def test_sections_become_chunks_with_heading_paths():
    chunks = chunk_markdown("returns", DOC)
    assert [(c.section, c.text) for c in chunks] == [
        ("", "Intro line about returns."),
        ("Return window", "You can return most items within 30 days."),
        ("Refund timing", "Refunds take 5–7 business days."),
        ("Refund timing > Bank delays", "Banks may take longer."),
    ]


def test_title_comes_from_h1_and_chunk_ids_are_unique():
    chunks = chunk_markdown("returns", DOC)
    assert {c.title for c in chunks} == {"Returns & Refunds"}
    assert {c.doc_id for c in chunks} == {"returns"}
    assert len({c.id for c in chunks}) == len(chunks)


def test_missing_h1_falls_back_to_doc_id_as_title():
    chunks = chunk_markdown("faq", "## Question\nAnswer.")
    assert chunks[0].title == "faq"
    assert chunks[0].section == "Question"


def test_long_section_splits_under_the_limit_without_losing_text():
    sentences = [f"Sentence number {i} talks about shipping." for i in range(1, 31)]
    chunks = chunk_markdown("long", "# Long\n\n## Big\n" + " ".join(sentences), max_chars=300)

    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    for s in sentences:
        assert any(s in c.text for c in chunks), f"lost: {s}"


def test_consecutive_pieces_of_a_long_section_overlap_by_a_sentence():
    sentences = [f"Sentence number {i} talks about shipping." for i in range(1, 31)]
    chunks = chunk_markdown("long", "# Long\n\n## Big\n" + " ".join(sentences), max_chars=300)

    for prev, nxt in zip(chunks, chunks[1:]):
        shared = [s for s in sentences if s in prev.text and s in nxt.text]
        assert shared, "neighbouring chunks should share at least one sentence"


def test_load_docs_reads_only_markdown_files(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## One\nAlpha text.")
    (tmp_path / "b.md").write_text("# B\n\n## Two\nBeta text.")
    (tmp_path / "notes.txt").write_text("not a doc")

    chunks = load_docs(tmp_path)

    assert sorted(c.doc_id for c in chunks) == ["a", "b"]
