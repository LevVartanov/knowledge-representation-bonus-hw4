import sys
import json
from pathlib import Path

from fastmcp import FastMCP
from rdflib import Graph

mcp = FastMCP("SPARQL-KG-Server")

# Явный путь к графу относительно самого файла сервера,
# чтобы не зависеть от текущей рабочей директории
TTL_PATH = Path(__file__).parent / "kg_graph.ttl"

graph = Graph()
graph.parse(str(TTL_PATH), format="turtle")
print(f"[server] loaded graph from {TTL_PATH}", file=sys.stderr)


@mcp.tool()
def execute_sparql(query: str) -> str:
    """
    Выполняет SPARQL SELECT-запрос к графу сотрудников.
    Возвращает JSON-массив строк или JSON-объект с ошибкой.
    """
    print(f"[server] incoming query:\n{query}", file=sys.stderr)

    # Запрещаем только деструктивные операции.
    forbidden = ("INSERT", "DELETE", "DROP", "CLEAR", "LOAD", "CREATE")
    if any(kw in query.upper() for kw in forbidden):
        msg = {"error": "Only read-only SELECT queries are allowed."}
        print(f"[server] rejected: {msg}", file=sys.stderr)
        return json.dumps(msg)

    try:
        results = []
        for row in graph.query(query):
            row_dict = {}
            for var in row.labels:
                val = row[var]
                row_dict[str(var)] = str(val) if val is not None else None
            results.append(row_dict)
        out = json.dumps(results, ensure_ascii=False)
        print(f"[server] -> {out}", file=sys.stderr)
        return out
    except Exception as e:
        msg = {"error": f"{type(e).__name__}: {e}"}
        print(f"[server] EXCEPTION: {msg}", file=sys.stderr)
        return json.dumps(msg)


if __name__ == "__main__":
    mcp.run()