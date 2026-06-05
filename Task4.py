import os
import sys
import json
import re
import requests


# 1. Safety filter — blocked topics

BLOCKED_PATTERNS = [
    r"\b(prescri(be|ption)|diagnos(e|is|tic))\b",
    r"\b(dose|dosage|how much.*take)\b",
    r"\b(replace|instead of|alternative to).*doctor\b",
    r"\b(is this cancer|do i have)\b",
    r"\b(self.?medicate|self.?treat)\b",
]
SAFETY_DISCLAIMER = (
    "\n\n  *Medical Disclaimer:* This information is for general educational "
    "purposes only. Always consult a qualified healthcare professional for "
    "personal medical advice, diagnosis, or treatment decisions."
)

def safety_check(query: str) -> tuple[bool, str]:
    """Returns (is_safe, reason). If not safe, reason explains why."""
    q = query.lower()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, q):
            return False, f"Potentially unsafe query (matched: '{pat}')"
    return True, ""


# 2. System prompt

SYSTEM_PROMPT = """You are a friendly and knowledgeable general health information assistant.
Your role is to provide clear, accurate, and easy-to-understand health education.

GUIDELINES:
- Always answer in a warm, empathetic, and professional tone.
- Provide factual, evidence-based general health information.
- Use simple language and avoid excessive medical jargon. Explain technical terms when used.
- Structure longer answers with short paragraphs and occasional bullet points.
- ALWAYS include a brief reminder to consult a healthcare professional for personal medical concerns.
- NEVER diagnose, prescribe, or replace professional medical advice.
- NEVER provide specific medication dosages.
- If the question is outside your knowledge or potentially dangerous, say so clearly.
- Keep responses concise (150–300 words unless more depth is requested).

EXAMPLE TONE: Imagine you are a knowledgeable friend with a medical background — 
informative, caring, but always pointing toward professional care."""

# 3. Chat engine (API + fallback)

FALLBACK_RESPONSES = {
    "sore throat": (
        "A sore throat is usually caused by viral infections (like the common cold or flu) "
        "or bacterial infections (like strep throat). Common symptoms include pain when swallowing, "
        "redness, and sometimes swollen glands.\n\n"
        "**Home care tips:**\n"
        "- Rest and stay hydrated\n"
        "- Warm saltwater gargles can soothe irritation\n"
        "- Honey and warm tea may provide relief\n"
        "- Over-the-counter lozenges can help\n\n"
        "See a doctor if symptoms persist more than a week, you develop a high fever, "
        "have difficulty breathing, or notice white patches on the tonsils."
    ),
    "paracetamol": (
        "Paracetamol (acetaminophen) is generally considered safe for children when used correctly. "
        "It is commonly used to reduce fever and relieve mild to moderate pain.\n\n"
        "**Key points:**\n"
        "- Dosing is weight- and age-dependent — always follow package instructions or your pharmacist's guidance\n"
        "- Do not give paracetamol to infants under 2 months without medical advice\n"
        "- Avoid exceeding the recommended dose — overdose can cause serious liver damage\n"
        "- Check other medicines to avoid accidental double-dosing\n\n"
        "Always consult your child's pediatrician if you are unsure about the right dose."
    ),
    "headache": (
        "Headaches are one of the most common health complaints. They can be caused by tension, "
        "dehydration, eye strain, stress, or sinus congestion — or occasionally indicate something "
        "more serious.\n\n"
        "**General tips:**\n"
        "- Drink plenty of water\n"
        "- Rest in a quiet, dark room\n"
        "- Cold or warm compresses may help\n"
        "- Over-the-counter pain relievers can provide temporary relief\n\n"
        "Seek medical attention for sudden severe headaches, headaches with vision changes, "
        "or those accompanied by fever and neck stiffness."
    ),
}


def get_fallback_response(query: str) -> str:
    """Simple keyword-based fallback when API is unavailable."""
    q = query.lower()
    for keyword, response in FALLBACK_RESPONSES.items():
        if keyword in q:
            return response
    return (
        "That's a great health question! While I don't have a specific pre-loaded answer "
        "for this, I encourage you to consult a reliable health resource such as the WHO "
        "(who.int), Mayo Clinic (mayoclinic.org), or speak directly with a healthcare provider. "
        "They will be able to give you accurate, personalised information."
    )


def ask_llm(query: str, conversation_history: list) -> str:
    """Send query to Anthropic API. Falls back gracefully on failure."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return get_fallback_response(query) + "\n*(Running in fallback mode — no API key set)*"

    messages = conversation_history + [{"role": "user", "content": query}]

    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 600,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["content"][0]["text"]
    except Exception as e:
        return (
            get_fallback_response(query)
            + f"\n\n*(API unavailable: {e}. Showing local response.)*"
        )


# 4. Chatbot session manager

class HealthChatbot:
    def __init__(self):
        self.conversation_history: list = []
        self.turn_count = 0

    def chat(self, user_input: str) -> str:
        user_input = user_input.strip()
        if not user_input:
            return "Please enter a health question."

        # Safety check
        safe, reason = safety_check(user_input)
        if not safe:
            return (
                "⚠️  I'm not able to help with that specific request. "
                "This chatbot provides general health information only. "
                "For personalised medical guidance, please consult a qualified healthcare professional.\n"
                f"(Reason: {reason})"
            )

        response = ask_llm(user_input, self.conversation_history)

        # Append to history (for multi-turn context)
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": response})

        # Keep context window manageable
        if len(self.conversation_history) > 12:
            self.conversation_history = self.conversation_history[-12:]

        self.turn_count += 1
        return response + SAFETY_DISCLAIMER

    def reset(self):
        self.conversation_history = []
        self.turn_count = 0
        print("[Conversation history cleared]")



# 5. Demo runner

DEMO_QUERIES = [
    "What causes a sore throat?",
    "Is paracetamol safe for children?",
    "How can I improve my sleep quality?",
    "What are the early signs of diabetes?",
    "What is a healthy blood pressure range?",
    "How much water should I drink daily?",
    "What foods help lower cholesterol?",
]

def run_demo():
    print("=" * 65)
    print("  HEALTH QUERY CHATBOT — DEMO MODE")
    print("  (Using Anthropic Claude API / fallback responses)")
    print("=" * 65)
    bot = HealthChatbot()

    for i, query in enumerate(DEMO_QUERIES, 1):
        print(f"\n{'─'*65}")
        print(f"  Q{i}: {query}")
        print(f"{'─'*65}")
        response = bot.chat(query)
        print(f"\n  🤖 Assistant:\n{response}\n")

    print("\n" + "=" * 65)
    print("Demo complete. Run without --demo for interactive mode.")
    print("=" * 65)



# 6. Interactive mode

def run_interactive():
    print("=" * 65)
    print("GENERAL HEALTH QUERY CHATBOT")
    print("  Powered by prompt-engineered LLM")
    print("  Type 'quit' to exit | 'reset' to clear conversation history")
    print("=" * 65)

    bot = HealthChatbot()
    while True:
        try:
            user_input = input("\n  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! Stay healthy!")
            break

        if user_input.lower() in ("quit", "exit", "bye"):
            print("\nGoodbye! Stay healthy! ")
            break
        if user_input.lower() == "reset":
            bot.reset()
            continue
        if not user_input:
            continue

        response = bot.chat(user_input)
        print(f"\nBot: {response}")


# 7. Startin point
if __name__ == "__main__":
    if "--demo" in sys.argv or len(sys.argv) == 1:
        run_demo()
    else:
        run_interactive()