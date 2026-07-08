"""An optional web explorer for a cairn knowledge graph.

The server renders a built :class:`~cairn.engine.GraphRAG` as an interactive
force-directed graph and answers questions against it, highlighting the
retrieved subgraph and the reasoning path. It lives behind the ``server`` extra
so the core engine keeps its only runtime dependency as NumPy.
"""

from cairn.server.app import create_app, serve

__all__ = ["create_app", "serve"]
