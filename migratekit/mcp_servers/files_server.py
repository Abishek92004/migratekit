"""MCP server for the guarded file tools.

Run: python -m migratekit.mcp_servers.files_server <repo_root>

Never print to stdout here: stdout carries the MCP protocol.
"""
import sys

from mcp.server.fastmcp import FastMCP

from migratekit.repo_tools import RepoTools


def build_server(repo_root: str) -> FastMCP:
    rt = RepoTools(repo_root)
    mcp = FastMCP("migratekit-files")

    @mcp.tool()
    def list_dir(path: str = ".") -> str:
        """List files and folders in a directory of the repository. Use '.' for the root."""
        return rt.list_dir(path)

    @mcp.tool()
    def read_file(path: str) -> str:
        """Read a text file from the repository."""
        return rt.read_file(path)

    @mcp.tool()
    def search(pattern: str, path: str = ".") -> str:
        """Search the repository with a regular expression. Returns path:line: text."""
        return rt.search(pattern, path)

    @mcp.tool()
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a source file with the full new content. Test files cannot be changed."""
        return rt.write_file(path, content)

    @mcp.tool()
    def replace_in_file(path: str, old: str, new: str) -> str:
        """Replace one exact piece of text in a file. 'old' must appear exactly once. Test files cannot be changed."""
        return rt.replace_in_file(path, old, new)

    return mcp


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: files_server <repo_root>", file=sys.stderr)
        sys.exit(2)
    build_server(sys.argv[1]).run()  # stdio transport
