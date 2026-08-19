from agno.agent import Agent
from agno.models.groq import Groq
from dotenv import load_dotenv
from ddgs import DDGS

load_dotenv()


# ============================================================
# WEB SEARCH FUNCTION
# ============================================================

def web_search(query):

    try:

        with DDGS() as ddgs:

            results = ddgs.text(
                query,
                max_results=5
            )

            if results:
                return results

    except Exception as e:

        print(f"\nWeb search failed: {e}")

    return []


# ============================================================
# FORMAT SEARCH RESULTS
# ============================================================

def format_results(results):

    if not results:
        return "No web search results were found."

    text = ""

    for i, result in enumerate(results, 1):

        title = result.get(
            "title",
            "No title"
        )

        body = result.get(
            "body",
            "No description"
        )

        url = result.get(
            "href",
            "No URL"
        )

        text += f"""

SOURCE {i}

Title:
{title}

Information:
{body}

URL:
{url}

"""

    return text


# ============================================================
# CREATE AGENT
# ============================================================

agent = Agent(

    model=Groq(
        id="openai/gpt-oss-20b"
    ),

    description=(
        "You are a helpful general-purpose AI assistant. "
        "Answer questions clearly and accurately."
    ),

    instructions=[

        "Answer normal general-knowledge questions directly.",

        "Use the supplied web search results when available.",

        "For current, latest, recent, breaking, or time-sensitive "
        "questions, prioritize the web search results.",

        "Never invent current information.",

        "Never invent URLs.",

        "If web search results are available, use them to answer "
        "current questions.",

        "For programming questions, provide clear working code.",

        "Explain technical concepts simply.",

        "Use examples when useful."

    ],

    markdown=True
)


# ============================================================
# START CHAT
# ============================================================

print("=" * 65)
print("                 AI GENERAL PURPOSE AGENT")
print("=" * 65)

print()
print("Ask me anything.")
print("Type 'exit' to close the program.")
print()


while True:

    question = input("You: ").strip()

    if question.lower() == "exit":

        print("\nGoodbye!")
        break

    if not question:

        continue


    # --------------------------------------------------------
    # SEARCH WEB
    # --------------------------------------------------------

    print("\n🔎 Checking the web...\n")

    search_results = web_search(
        question
    )


    # --------------------------------------------------------
    # FORMAT RESULTS
    # --------------------------------------------------------

    web_information = format_results(
        search_results
    )


    # --------------------------------------------------------
    # CREATE PROMPT
    # --------------------------------------------------------

    prompt = f"""
User question:

{question}


Web search information:

{web_information}


Instructions:

Answer the user's question.

If this is a current or time-sensitive question,
use the web information above.

If this is a normal knowledge question,
answer it normally.

Do not invent information.

If the web information contains a source URL
relevant to the answer, include it.
"""


    # --------------------------------------------------------
    # GET AI RESPONSE
    # --------------------------------------------------------

    try:

        agent.print_response(
            prompt
        )

    except Exception as e:

        print("\n❌ AI error:")
        print(e)

    print()