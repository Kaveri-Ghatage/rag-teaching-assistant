"""MCP server that offers the lecture search as a tool.

An MCP client (another app or agent) can find the tool and call it.
Run: python mcp_server.py
"""
import contextlib
import json
import sys

from mcp.server.fastmcp import FastMCP

server = FastMCP("lecture-search")


def run_search(query):
    # Imported here so tests can run without loading the models.
    from tools import search_lectures
    return search_lectures(query)


@server.tool()
def search_lectures(query: str) -> str:
    """Search the Sigma Web Development course lectures for a topic."""
    # stdout carries MCP messages, so send any other printing to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        result = run_search(query)
    return json.dumps(result, default=str)


if __name__ == "__main__":
    server.run()
