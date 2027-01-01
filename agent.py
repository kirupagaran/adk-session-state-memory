# Stock Price Agent
#
# Setup:
# 1. Install dependencies: pip install google-adk python-dotenv
# 2. Set these values in the .env file beside this script:
#       GOOGLE_GENAI_USE_VERTEXAI=TRUE
#       GOOGLE_CLOUD_PROJECT=your-gcp-project-id
#       GOOGLE_CLOUD_LOCATION=your-supported-region
# 3. Authenticate with Google Cloud ADC:
#       gcloud auth application-default login
# 4. Run from this directory:
#       python agent.py
#
# Type "exit" in the chat to quit. The Google client libraries use ADC
# automatically; do not put credentials or API keys in this source file.

from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

required = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION")
missing = [name for name in required if not os.getenv(name)]
if missing:
    raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")

if os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() not in {"true", "1"}:
    raise RuntimeError("Set GOOGLE_GENAI_USE_VERTEXAI=TRUE in .env")

import asyncio

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


APP_NAME = "stocks_app"
USER_ID = "local_user"

world_stock_agent = Agent(
    name="stock_price_agent",
    model="gemini-3.5-flash",
    description="Stock price agent",
    instruction=(
        "Provide stock price and immediate price forecast for the stock for today or tomorrow in max 10 words."
        "Ask user to specify a stock name, crypto currency name, gold, etf or company name or the ticker symbol."
        "when the chat is starting,ask user to specify a stock name, crypto currency name, gold, etf or company name or the ticker symbol."
    ),
)

session_service = InMemorySessionService()

runner = Runner(
    agent=world_stock_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


async def main() -> None:
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )

    print("Specify a stock name, crypto currency name, gold, etf or company name or the ticker symbol. Type 'exit' to quit.")

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break

        if user_input.casefold() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            continue

        message = types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        )

        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=message,
        ):
            if event.is_final_response() and event.content:
                text = "".join(
                    part.text
                    for part in event.content.parts
                    if part.text
                )
                if text:
                    print(f"Agent: {text}")


if __name__ == "__main__":
    asyncio.run(main())