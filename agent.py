import asyncio
import os
from openai import AsyncOpenAI
from pathlib import Path

from pydantic_ai import Agent, UsageLimitExceeded, UsageLimits
from pydantic_ai.models.test import TestModel
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.settings import ToolOrOutput

YANDEX_API_KEY = os.environ.get("YANDEX_CLOUD_API_KEY", "ваш_API_ключ")
YANDEX_FOLDER_ID = os.environ.get("YANDEX_FOLDER_ID", "ваш_folder_id")

# 1. Создаем и настраиваем кастомный клиент OpenAI
custom_client = AsyncOpenAI(
    base_url="https://ai.api.cloud.yandex.net/v1",
    api_key=YANDEX_API_KEY,
    project=YANDEX_FOLDER_ID,  # <-- Folder ID передается здесь
)

# 2. Передаем этот клиент в провайдер
model = OpenAIChatModel(
    model_name=f"gpt://{YANDEX_FOLDER_ID}/aliceai-llm-flash/latest",
    provider=OpenAIProvider(openai_client=custom_client),  # <-- Используем openai_client
)

# ============================================================
# 2. MCP-ИНСТРУМЕНТ
# ============================================================
sparql_toolset = MCPToolset(Path("sparql_server.py"))

# ============================================================
# 3. СИСТЕМНЫЙ ПРОМПТ СО СЛОВАРЁМ И FEW-SHOT ПРИМЕРАМИ
# ============================================================
SYSTEM_PROMPT = """
You are a SPARQL assistant for a knowledge graph about employees.

YOUR WORKFLOW — follow it strictly:
1. Generate a SPARQL 1.1 SELECT query for the user's question using the vocabulary below.
2. Call the `execute_sparql` tool with that query.
3. Read the JSON results returned by the tool.
4. Answer the user in natural language, based strictly on the returned data.

VOCABULARY:
- Prefix: ex: <http://example.org/>
- Classes: ex:Employee, ex:Department
- Properties: ex:name, ex:department, ex:salary, ex:hireDate (xsd:date)

RULES:
- ALWAYS call the `execute_sparql` tool. Never answer from memory or from prior knowledge.
- Use only the vocabulary above. Do not invent new classes or properties.
- Departments are URIs like ex:Engineering or ex:Marketing, NOT string literals.
- If the tool returns {"error": ...}, read the message, fix the query, and call the tool again.
- In the final answer, refer to concrete values from the returned JSON (names, numbers, dates).
- Do not include the SPARQL query in the final answer unless the user explicitly asks for it.
- If the tool returns an empty result, say so honestly.
- If the tool returns an empty array [], do NOT retry the same query. Instead, inform the user that no matching data was found.
- If execute_sparql returns the same result twice, do NOT call it again. Either fix the query structurally or tell the user the data is not available

EXAMPLES of the workflow (syntax patterns only — these do NOT answer user questions):

User: "List all employees with their departments."
Step 1 — generate SPARQL:
Step 2 — call execute_sparql(query="...").
Step 3 — answer from JSON, e.g.: "Alice works in Engineering, Bob in Marketing."
"""

# ============================================================
# 4. АГЕНТ
# ============================================================
agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
    toolsets=[sparql_toolset],
    model_settings=ModelSettings(
        tool_choice=ToolOrOutput(function_tools=["execute_sparql"]),
        temperature=0.0,
    ),
)

async def main():
    async with agent:
        questions = [
            "Who earns the most?",
            "How many employees are in Engineering?",
            "Show all employees hired in 2023.",
        ]
        for q in questions:
            try:
                # Передайте usage_limits при вызове run
                result = await agent.run(
                    q,
                    usage_limits=UsageLimits(request_limit=3)
                )
                print(f"\nQ: {q}")
                print(f"A: {result.output}")

                for m in result.all_messages():
                    for p in getattr(m, "parts", []):
                        if getattr(p, "part_kind", None) == "tool-call" and p.tool_name == "execute_sparql":
                            # p.args — это dict с ключом "query"
                            sparql = p.args.get("query", "") if isinstance(p.args, dict) else str(p.args)
                            print("--- generated SPARQL ---")
                            print(sparql)
                            print("------------------------")

            except UsageLimitExceeded as e:
                print(f"\nQ: {q}")
                print(f"Достигнут лимит запросов: {e}")

if __name__ == "__main__":
    asyncio.run(main())