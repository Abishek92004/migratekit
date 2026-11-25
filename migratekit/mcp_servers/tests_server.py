"""MCP server that runs the repo's tests in the Docker sandbox.

Run: python -m migratekit.mcp_servers.tests_server <repo_root>

Never print to stdout here: stdout carries the MCP protocol.
"""
import sys

from mcp.server.fastmcp import FastMCP

from migratekit.repo_tools import RepoTools


def build_server(repo_root: str) -> FastMCP:
    rt = RepoTools(repo_root)
    mcp = FastMCP("migratekit-tests", log_level="WARNING")  # no per-request INFO lines

    @mcp.tool()
    def run_tests(target: str = "") -> str:
        """Run the repository's tests in a sandbox. Optionally pass a test file or folder
        as 'target'. Returns PASSED or FAILED plus the output."""
        return rt.run_tests(target)

    return mcp


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: tests_server <repo_root>", file=sys.stderr)
        sys.exit(2)
    build_server(sys.argv[1]).run()  # stdio transport
