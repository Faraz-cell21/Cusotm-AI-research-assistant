import asyncio

from mcp import Client


async def main():

    async with Client(
        "http://localhost:8000/mcp"
    ) as client:

        tools = await client.list_tools()

        print(tools)

        result = await client.call_tool(
            "calculate",
            {"expression": "25 * 4"}
        )

        print(result.structured_content)


asyncio.run(main())