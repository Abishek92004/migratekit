"""MCP server for the guarded file tools.

Run: python -m migratekit.mcp_servers.files_server <repo_root> [--writable a.py,b.py]

Never print to stdout here: stdout carries the MCP protocol.
"""
import argparse

from mcp.server.fastmcp import FastMCP

from migratekit.repo_tools import RepoTools


def build_server(repo_root: str, writable: list[str] | None = None) -> FastMCP:
    rt = RepoTools(repo_root, writable=writable)
    mcp = FastMCP("migratekit-files", log_level="WARNING")  # no per-request INFO lines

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
    def replace_in_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Replace an exact piece of text in a file. 'old' must appear exactly once, unless replace_all is true, which changes every occurrence. Test files cannot be changed."""
        return rt.replace_in_file(path, old, new, replace_all)

    return mcp


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="files_server")  # argparse errors go to stderr
    ap.add_argument("repo_root")
    ap.add_argument("--writable", help="comma-separated files this client may edit")
    args = ap.parse_args()
    writable = [w for w in args.writable.split(",") if w] if args.writable else None
    build_server(args.repo_root, writable).run()  # stdio transport
