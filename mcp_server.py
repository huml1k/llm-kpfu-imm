"""Private MCP over stdio. Public tools only; teacher access lives in Telegram."""
from mcp.server.fastmcp import FastMCP

from sources import call

app = FastMCP("mechmat")


@app.tool()
def schedule(group: str, day: str) -> dict:
    """Get the Mechmat XLSX snapshot for a group and weekday."""
    return call("student", "schedule", {"group": group, "day": day})


@app.tool()
def faq(query: str) -> dict:
    """Search Mechmat contacts and institute information."""
    return call("student", "faq", {"query": query})


@app.tool()
def search_docs(query: str) -> dict:
    """Search up to three cited university document fragments."""
    return call("student", "search_docs", {"query": query})


if __name__ == "__main__":
    app.run(transport="stdio")
