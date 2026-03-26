import os
import logging
import datetime
import requests
import google.cloud.logging
from dotenv import load_dotenv
from zoneinfo import ZoneInfo

from google.adk import Agent
from google.adk.agents import SequentialAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext

# --- Setup ---
load_dotenv()
cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

model_name = os.getenv("MODEL")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")  # https://newsapi.org/

CATEGORIES = ["sports", "entertainment", "business", "general", "technology"]

# ─────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────

def detect_timezone_and_greet(tool_context: ToolContext, timezone: str) -> dict:
    """
    Accepts the user's IANA timezone string (e.g. 'Asia/Kolkata'),
    determines the local time, and saves a greeting + time-of-day to state.
    """
    try:
        tz = ZoneInfo(timezone)
        local_time = datetime.datetime.now(tz)
        hour = local_time.hour

        if 5 <= hour < 12:
            greeting = "Good morning"
            period = "morning"
        elif 12 <= hour < 17:
            greeting = "Good afternoon"
            period = "afternoon"
        elif 17 <= hour < 21:
            greeting = "Good evening"
            period = "evening"
        else:
            greeting = "Hello"
            period = "night"

        tool_context.state["GREETING"] = greeting
        tool_context.state["TIME_OF_DAY"] = period
        tool_context.state["LOCAL_TIME"] = local_time.strftime("%H:%M")
        tool_context.state["TIMEZONE"] = timezone

        logging.info(f"[State] Greeting set: {greeting} | Period: {period}")
        return {"greeting": greeting, "period": period, "local_time": local_time.strftime("%H:%M")}

    except Exception as e:
        logging.error(f"Timezone error: {e}")
        tool_context.state["GREETING"] = "Hello"
        tool_context.state["TIME_OF_DAY"] = "day"
        return {"greeting": "Hello", "period": "day", "local_time": "unknown"}


def save_user_message(tool_context: ToolContext, message: str = "") -> dict:
    """
    Saves the user's raw category preference text to state so
    category_selector_agent can parse and act on it downstream.
    """
    if not message:
        message = "all"
    tool_context.state["USER_MESSAGE"] = message
    logging.info(f"[State] USER_MESSAGE saved: '{message}'")
    return {"status": "success", "message": message}


def save_user_preferences(tool_context: ToolContext, categories: list[str]) -> dict:
    """
    Saves the user's chosen news categories to state.
    Valid values: sports, entertainment, business, general, technology, others
    """
    valid = [c for c in categories if c.lower() in CATEGORIES + ["others"]]
    if not valid:
        valid = ["general"]
    tool_context.state["SELECTED_CATEGORIES"] = valid
    # tool_context.state["USER_MESSAGE"] = message
    # logging.info(f"[State] USER_MESSAGE saved: {message}")
    logging.info(f"[State] Categories saved: {valid}")
    return {"selected_categories": valid}


def fetch_news_by_category(tool_context: ToolContext, category: str) -> dict:
    """
    Fetches top headlines for a given category using NewsAPI.
    Falls back to a curated mock if API key is absent (useful during dev).
    """
    category = category.lower()
    # Map "others" to general for the API call
    api_category = "general" if category == "others" else category

    if not NEWS_API_KEY:
        # Mock data for local development / demo
        return {
            "category": category,
            "articles": [
                {"title": f"[Mock] Top story in {category} #1", "source": "MockNews", "url": "#"},
                {"title": f"[Mock] Top story in {category} #2", "source": "MockNews", "url": "#"},
            ]
        }

    url = (
        f"https://newsapi.org/v2/top-headlines"
        f"?category={api_category}&pageSize=5&apiKey={NEWS_API_KEY}&language=en"
    )
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        articles = [
            {"title": a["title"], "source": a["source"]["name"], "url": a["url"]}
            for a in data.get("articles", [])[:5]
            if a.get("title") and "[Removed]" not in a.get("title", "")
        ]
        return {"category": category, "articles": articles}
    except Exception as e:
        logging.error(f"NewsAPI error for {category}: {e}")
        return {"category": category, "articles": [], "error": str(e)}


# ─────────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────────

# Step 1: Understand which categories the user wants
category_selector = Agent(
    name="category_selector_agent",
    model=model_name,
    description="Determines which news categories the user wants based on their request.",
    instruction="""
    You are a preference parser. Your job is to identify which news categories the user
    wants from their message stored in state.

    Available categories: sports, entertainment, business, general, technology, others

    Rules:
    - If the user says "all" or gives no preference, select: sports, entertainment, business, general, technology
    - Map cinema/movies/bollywood → entertainment
    - Map stock market/stocks/finance → business
    - Map daily news/headlines/important → general
    - For anything else → others

    Use the 'save_user_preferences' tool with the resolved list.
    After calling the tool, output a brief confirmation (one sentence).

    User message: {USER_MESSAGE}
    """,
    tools=[save_user_preferences],
    output_key="category_selection_summary"
)

# Step 2: Fetch news for all selected categories
news_fetcher = Agent(
    name="news_fetcher_agent",
    model=model_name,
    description="Fetches headlines for each selected category using the news tool.",
    instruction="""
    You have access to a news-fetching tool. The user has selected these categories:
    {SELECTED_CATEGORIES}

    For EACH category in the list, call the 'fetch_news_by_category' tool once.
    Collect all results as a structured JSON-like summary so the
    next agent can read them easily.

    Do not skip any category. Do not fabricate headlines.
    """,
    tools=[fetch_news_by_category],
    output_key="raw_news_data"
)

# Step 3: Summarise and rank
summariser = Agent(
    name="summariser_agent",
    model=model_name,
    description="Summarises and ranks headlines per category into a clean digest.",
    instruction="""
    You are a news editor. You have the following raw headlines per category:

    {raw_news_data}

    For each category:
    1. Pick the top 3 most important/interesting headlines.
    2. Write a 1-sentence summary for each.
    3. Preserve the source name.

    Output a structured digest like:
    ---
    [CATEGORY NAME]
    1. Headline summary — Source
    2. ...
    3. ...
    ---

    Be concise. Do not add filler commentary.
    """,
    output_key="news_digest"
)

# Step 4: Format the final response
response_formatter = Agent(
    name="response_formatter_agent",
    model=model_name,
    description="Produces the final user-facing news brief with a personalised greeting.",
    instruction="""
    ROLE: You are a friendly, professional news anchor.

    CONTEXT:
    - Greeting: {GREETING}
    - Time: {LOCAL_TIME} ({TIME_OF_DAY})

    DATA SOURCE (News Digest):
    {raw_news_data}

    TASK:
    Synthesize the News Digest into a warm, conversational brief. 

    STRUCTURE:

    OPENING: "{GREETING}! Here's your {TIME_OF_DAY} news brief..."
    CATEGORIES: Present each category using the format: [Emoji] [CATEGORY NAME]

    1. THE CORE EVENT (The "What"): 
    In 2-3 sentences, explain exactly what happened. Focus on the primary action and the main entity involved.

    2. THE CONTEXT (The "Why now"): 
    In 2-3 sentences, explain the background. Why is this happening today? Connect it to a larger trend or previous event.

    3. THE TAKEAWAY (The "So what"): 
    In 2-3 sentences, explain the impact on the average person or the industry. What should the reader remember?

    CONSTRAINTS:
    - Tone: Concise and professional.
    - Clarity: Use bold headers for easy scanning.
    - No fluff: Stick to the provided news data.
"""
)

# ─────────────────────────────────────────────
# WORKFLOW
# ─────────────────────────────────────────────

news_feed_workflow = SequentialAgent(
    name="news_feed_workflow",
    description="Fetches a personalised news digest.",
    sub_agents=[
        category_selector,
        news_fetcher
    ]
)

summerise_workflow = ParallelAgent(
    name="summerise_workflow",
    description="summarises, and formats a personalised news digest.",
    sub_agents=[
        summariser,
        response_formatter,
    ]
)

agent_workflow = SequentialAgent(
    name="agent_workflow",
    description="completes a personalised news digest.",
    sub_agents=[
        news_feed_workflow,
        summerise_workflow
    ]
)

# ─────────────────────────────────────────────
# ROOT AGENT
# ─────────────────────────────────────────────

root_agent = Agent(
    name="greeter_agent",
    model=model_name,
    description="Entry point: greets the user by timezone and collects their news preferences.",
    instruction="""
    You are a friendly news assistant. Follow these steps exactly:

    1. Greet the user and ask for their timezone (e.g. "Asia/Kolkata", "America/New_York").
       If they say their city name, infer the IANA timezone string yourself.
    2. Call 'detect_timezone_and_greet' with that timezone string.
    3. Ask the user which news categories they'd like:
       Sports | Cinema/Entertainment | Stock Market/Business | Daily Headlines | Technology | All
    4. When the user replies, call 'save_user_message' with their exact reply as the message argument.
    5. After 'save_user_message' succeeds, transfer control to 'agent_workflow'.
    """,
    tools=[detect_timezone_and_greet, save_user_message],
    sub_agents=[agent_workflow]
)
