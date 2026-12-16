"""Small MCP client: starts the server over stdio, lists its tools and calls them.

    python -m hr_assistant.mcp_server.client            # search, profile and job matching (no LLM needed)
    python -m hr_assistant.mcp_server.client --ask      # also the cited answer tool (calls the LLM)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("server.py")


async def call(session: ClientSession, tool: str, **arguments) -> dict:
    """Call one tool and print a shortened version of its result."""
    print(f"\n>>> {tool}({json.dumps(arguments, ensure_ascii=False)})")
    result = await session.call_tool(tool, arguments)
    if result.isError:
        raise SystemExit(f"{tool} failed: {result.content[0].text}")
    data = json.loads(result.content[0].text)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    print(text if len(text) < 1200 else text[:1200] + "\n  ...")
    return data


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env=dict(os.environ))
    print("Starting the MCP server (loading the models takes a few seconds) ...")
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        print("Tools:", ", ".join(t.name for t in (await session.list_tools()).tools))
        found = await call(session, "search_candidates", query="Python SQL", min_years=5,
                           category="INFORMATION-TECHNOLOGY", top_k=3)
        if found["results"]:
            await call(session, "get_candidate_profile", candidate_id=found["results"][0]["candidate_id"])
        await call(session, "match_job_description", top_k=3, job_description=(
            "Senior Financial Analyst. Builds forecasts and budgets, variance analysis, advanced Excel."))
        if "--ask" in sys.argv:
            await call(session, "ask_hr_assistant", question="Which candidates have led onboarding programs?")
            await call(session, "ask_hr_assistant", question="Which candidates are certified airline pilots?")


if __name__ == "__main__":
    asyncio.run(main())
