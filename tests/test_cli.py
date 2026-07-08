"""Tests for the cairn command line: build, ask, and serve."""

from __future__ import annotations

import pytest

from cairn import __version__
from cairn.cli import load_documents, main


@pytest.fixture
def corpus(tmp_path):  # type: ignore[no-untyped-def]
    a = tmp_path / "a.txt"
    a.write_text(
        "Ada Lovelace worked with Charles Babbage on the Analytical Engine. "
        "Ada Lovelace wrote the first algorithm for the Analytical Engine."
    )
    b = tmp_path / "b.txt"
    b.write_text("Charles Babbage designed the Analytical Engine.")
    return tmp_path


class TestLoadDocuments:
    def test_reads_directory(self, corpus) -> None:  # type: ignore[no-untyped-def]
        docs = load_documents([str(corpus)])
        assert {d.id for d in docs} == {"a", "b"}

    def test_reads_single_file(self, corpus) -> None:  # type: ignore[no-untyped-def]
        docs = load_documents([str(corpus / "a.txt")])
        assert len(docs) == 1 and docs[0].id == "a"


class TestVersion:
    def test_version_flag(self, capsys) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        assert __version__ in capsys.readouterr().out


class TestBuild:
    def test_build_writes_bundle(self, corpus, capsys) -> None:  # type: ignore[no-untyped-def]
        out = corpus / "graph"
        rc = main(["build", "--docs", str(corpus), "--out", str(out)])
        assert rc == 0
        assert (out / "graph.json").exists()
        assert (out / "chunks.json").exists()
        assert "entities" in capsys.readouterr().out

    def test_build_no_documents(self, tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
        empty = tmp_path / "empty"
        empty.mkdir()
        rc = main(["build", "--docs", str(empty), "--out", str(tmp_path / "g")])
        assert rc == 1
        assert "no documents" in capsys.readouterr().err


class TestAsk:
    def test_ask_from_docs(self, corpus, capsys) -> None:  # type: ignore[no-untyped-def]
        rc = main(
            [
                "ask",
                "How are Ada Lovelace and the Analytical Engine connected?",
                "--docs",
                str(corpus),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "reasoning path" in out.lower()

    def test_ask_from_saved_graph(self, corpus, capsys) -> None:  # type: ignore[no-untyped-def]
        out = corpus / "graph"
        main(["build", "--docs", str(corpus), "--out", str(out)])
        capsys.readouterr()
        rc = main(["ask", "Who designed the Analytical Engine?", "--graph", str(out)])
        assert rc == 0
        assert "Babbage" in capsys.readouterr().out

    def test_ask_llm_without_key_falls_back(self, corpus, capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        rc = main(["ask", "Who was Ada Lovelace?", "--docs", str(corpus), "--llm"])
        assert rc == 0
        assert "answering offline" in capsys.readouterr().err


class TestServeDispatch:
    def test_serve_calls_server(self, corpus, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        captured: dict = {}

        import cairn.server

        monkeypatch.setattr(
            cairn.server, "serve", lambda rag, **kw: captured.update(kw, rag=rag), raising=True
        )
        rc = main(["serve", "--docs", str(corpus), "--port", "9091"])
        assert rc == 0
        assert captured["port"] == 9091
        assert captured["rag"].graph.num_entities > 0
