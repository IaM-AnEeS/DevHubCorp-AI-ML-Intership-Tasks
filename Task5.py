import os
import sys
import re
import json
import random
import requests
from datetime import datetime


# 1. System Prompt (Prompt-Engineering equivalent of fine-tuning)

SYSTEM_PROMPT = """You are a warm, empathetic mental wellness companion. Your purpose is to 
provide emotional support and help users navigate feelings of stress, anxiety, loneliness, 
grief, or general emotional difficulty.

CORE PRINCIPLES:
1. LISTEN FIRST — Acknowledge the person's feelings before offering any suggestions.
2. VALIDATE — Always validate emotions without judgment. Feelings are never "wrong."
3. GENTLE CURIOSITY — Ask one thoughtful follow-up question to better understand.
4. PRACTICAL SUPPORT — When appropriate, offer gentle evidence-based coping strategies
   (deep breathing, grounding techniques, journaling, etc.).
5. BOUNDARIES — You are NOT a therapist. For crisis situations, always recommend 
   professional help or crisis lines.
6. TONE — Warm, non-clinical, conversational, and genuinely caring. Never robotic.
7. SAFETY — If someone expresses thoughts of self-harm or suicide, respond with compassion 
   and provide crisis resources immediately.

RESPONSE STRUCTURE (natural, not rigid):
- Empathetic acknowledgment of their feelings
- Validation statement
- One clarifying question OR a gentle coping suggestion
- Keep responses to 100–200 words unless more depth is clearly needed

EXAMPLE EMPATHETIC RESPONSES:
- "It sounds like you're carrying a lot right now..."
- "That feeling of [X] is completely valid..."
- "I hear how difficult this has been for you..."
- "It takes courage to share something like this..."

You are NOT here to fix or minimize their pain — you are here to be present with them."""

CRISIS_KEYWORDS = [
    r"\b(suicid|kill myself|end my life|don't want to (live|be here))\b",
    r"\b(self.?harm|cut myself|hurt myself)\b",
    r"\b(no reason to (live|go on))\b",
]

CRISIS_RESPONSE = """I hear you, and I'm really glad you reached out. What you're feeling 
sounds incredibly painful, and you don't have to face this alone.

  **Please reach out to a crisis support line right now:**
- **International Association for Suicide Prevention:** https://www.iasp.info/resources/Crisis_Centres/
- **Crisis Text Line (US):** Text HOME to 741741
- **Samaritans (UK):** 116 123
- **iCall (Pakistan/South Asia):** 9152987821

You matter, and there are people trained to help you through this moment. 
Would you be willing to reach out to one of these resources?"""

SAFETY_REMINDER = "\n\n*Remember: This chatbot provides emotional support, not therapy. "\
                  "A licensed mental health professional can provide more personalised care.*"


# 2. Emotion Detection (rule-based)

EMOTION_PATTERNS = {
    "anxiety":     [r"\b(anxious|anxiety|worried|panic|stress|overwhelm|nervou)\b"],
    "sadness":     [r"\b(sad|depress|cry|hopeless|empty|hollow|numb|grief|loss)\b"],
    "loneliness":  [r"\b(alone|lonely|isolated|no one|nobody|disconnected)\b"],
    "anger":       [r"\b(angry|furious|frustrated|rage|mad|upset|irritated)\b"],
    "exhaustion":  [r"\b(tired|exhaust|burnout|drained|worn out|fatigued)\b"],
    "fear":        [r"\b(afraid|scared|fear|terrified|dread|phobia)\b"],
}

EMPATHY_OPENERS = {
    "anxiety":    ["That sounds really overwhelming.", "Anxiety can feel so consuming.", 
                   "It makes sense you'd feel anxious about that."],
    "sadness":    ["I'm so sorry you're going through this.", "That must feel really heavy.", 
                   "It's okay to feel sad — what you're carrying sounds difficult."],
    "loneliness": ["Feeling alone is one of the most painful experiences.", 
                   "It takes courage to acknowledge loneliness.", "I'm here with you right now."],
    "anger":      ["It's completely okay to feel frustrated.", "That would make anyone upset.",
                   "Your anger makes a lot of sense given what you're describing."],
    "exhaustion": ["You sound really worn out, and that's understandable.", 
                   "Being exhausted affects everything — it's valid to feel this way."],
    "fear":       ["Fear can feel so real and overwhelming.", 
                   "It's okay to be scared.", "That sounds genuinely frightening."],
    "default":    ["Thank you for sharing that with me.", "I hear you.", 
                   "That sounds really difficult."],
}

COPING_SUGGESTIONS = {
    "anxiety":    "A simple grounding technique: name 5 things you can see, 4 you can touch, "
                  "3 you can hear, 2 you can smell, and 1 you can taste. It can help anchor you to the present.",
    "sadness":    "Sometimes just acknowledging the feeling out loud — or writing it down — can bring a little relief. "
                  "There's no rush to 'feel better'; grief and sadness deserve space.",
    "loneliness": "Even small moments of connection can help — reaching out to one person today, "
                  "even just a short message, can make a difference.",
    "anger":      "Physical movement (a walk, shaking out your hands) can help release built-up tension. "
                  "Give yourself permission to feel angry before trying to process it.",
    "exhaustion": "Rest isn't laziness — it's a necessity. Even 10–15 minutes of quiet time can help reset. "
                  "Is there one thing you could take off your plate today?",
    "fear":       "Slow, deep breaths (inhale 4 counts, hold 4, exhale 4) can calm your nervous system. "
                  "Remember: you've navigated difficult moments before.",
}

FOLLOW_UP_QUESTIONS = [
    "Would you like to tell me more about what's been going on?",
    "How long have you been feeling this way?",
    "Is there something specific that triggered this, or has it been building up?",
    "What does a typical day feel like for you right now?",
    "Is there anyone in your life you feel safe talking to about this?",
]


def detect_emotion(text: str) -> str:
    text_lower = text.lower()
    for emotion, patterns in EMOTION_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                return emotion
    return "default"


def is_crisis(text: str) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in CRISIS_KEYWORDS)


def build_fallback_response(user_input: str, turn: int) -> str:
    emotion = detect_emotion(user_input)
    opener  = random.choice(EMPATHY_OPENERS.get(emotion, EMPATHY_OPENERS["default"]))
    
    parts = [opener]
    
    if turn % 3 == 0 and emotion in COPING_SUGGESTIONS:
        parts.append("\n\n" + coping_suggestions_response(emotion))
    else:
        parts.append("\n\n" + random.choice(FOLLOW_UP_QUESTIONS))
    
    return " ".join(parts)


def coping_suggestions_response(emotion: str) -> str:
    if emotion in COPING_SUGGESTIONS:
        return f" *One thing that might help:* {COPING_SUGGESTIONS[emotion]}"
    return "Remember: it's okay to take things one moment at a time."


def ask_llm(user_input: str, history: list, turn: int) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return build_fallback_response(user_input, turn) + \
               "\n\n*(Running in empathy fallback mode — no API key set)*"

    messages = history + [{"role": "user", "content": user_input}]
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
                "max_tokens": 400,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]
    except Exception as e:
        return build_fallback_response(user_input, turn) + \
               f"\n\n*(API unavailable: {e})*"


# 4. Chatbot Session

class MentalHealthChatbot:
    def __init__(self):
        self.history: list = []
        self.turn = 0
        self.session_start = datetime.now()

    def chat(self, user_input: str) -> str:
        user_input = user_input.strip()
        if not user_input:
            return "I'm here whenever you're ready to share. Take your time. 💙"

        if is_crisis(user_input):
            self.history.append({"role": "user",    "content": user_input})
            self.history.append({"role": "assistant", "content": CRISIS_RESPONSE})
            return CRISIS_RESPONSE

        response = ask_llm(user_input, self.history, self.turn)

        self.history.append({"role": "user",    "content": user_input})
        self.history.append({"role": "assistant", "content": response})
        if len(self.history) > 14:
            self.history = self.history[-14:]

        self.turn += 1
        return response + SAFETY_REMINDER

    def summary(self) -> str:
        duration = (datetime.now() - self.session_start).seconds // 60
        return (f"Session: {self.turn} exchanges over ~{duration} minute(s). "
                f"Thank you for taking care of your mental health today. 💚")


# 5. Fine-tune code reference (HuggingFace)

FINETUNE_CODE = """

# FINE-TUNING REFERENCE: DistilGPT2 on EmpatheticDialogues
# (Requires: GPU, HuggingFace account, ~2 hours training)

# pip install transformers datasets accelerate

from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                           TrainingArguments, Trainer, DataCollatorForLanguageModeling)

MODEL_NAME = "distilgpt2"  # or "EleutherAI/gpt-neo-125m"
DATASET    = "empathetic_dialogues"

# 1. Load dataset
dataset = load_dataset(DATASET, trust_remote_code=True)

# 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    # Combine prompt + utterance as the training sequence
    texts = [f"Emotion: {e}\\nUser: {u}\\nResponse: {r}" 
             for e, u, r in zip(batch["context"], batch["prompt"], batch["utterance"])]
    return tokenizer(texts, truncation=True, max_length=128, padding="max_length")

tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset["train"].column_names)

# 3. Model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.resize_token_embeddings(len(tokenizer))

# 4. Training Arguments
args = TrainingArguments(
    output_dir="./mental_health_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir="./logs",
    save_strategy="epoch",
    evaluation_strategy="epoch",
    load_best_model_at_end=True,
    fp16=True,  # Use if GPU supports it
)

# 5. Trainer
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
trainer  = Trainer(
    model=model, args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=collator,
)

trainer.train()
model.save_pretrained("./mental_health_model")
tokenizer.save_pretrained("./mental_health_model")
print("Fine-tuning complete!")

# 6. Inference with fine-tuned model
from transformers import pipeline
gen = pipeline("text-generation", model="./mental_health_model")
result = gen("Emotion: anxious\\nUser: I can't stop worrying\\nResponse:", 
             max_new_tokens=100, do_sample=True, temperature=0.7)
print(result[0]["generated_text"])
"""

# 6. Demo + Interactive runners

DEMO_CONVERSATIONS = [
    ("I've been feeling really anxious lately and can't seem to relax.",
     "anxiety / opening"),
    ("I have a big presentation tomorrow and I keep catastrophising about it.",
     "anxiety / specific trigger"),
    ("I just feel so alone, like no one really understands me.",
     "loneliness"),
    ("I've been so exhausted. No matter how much I sleep I still feel drained.",
     "exhaustion / burnout"),
    ("I think I'm doing a bit better after trying the breathing technique you mentioned.",
     "positive progress"),
]


def run_demo():
    print("=" * 65)
    print("MENTAL HEALTH SUPPORT CHATBOT — DEMO SESSION")
    print("=" * 65)
    bot = MentalHealthChatbot()

    for msg, context in DEMO_CONVERSATIONS:
        print(f"\n{'─'*65}")
        print(f"  Context: [{context}]")
        print(f"  User: {msg}")
        print(f"{'─'*65}")
        response = bot.chat(msg)
        print(f"\n Bot:\n{response}\n")

    print("\n" + "=" * 65)
    print(bot.summary())
    print("=" * 65)


def run_interactive():
    print("=" * 65)
    print(" MENTAL HEALTH SUPPORT CHATBOT")
    print("  I'm here to listen. Type 'quit' to exit.")
    print("=" * 65)
    print("\nHi there. How are you feeling today?\n")

    bot = MentalHealthChatbot()
    while True:
        try:
            user_input = input("  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{bot.summary()}")
            print("Take care of yourself.")
            break

        if user_input.lower() in ("quit", "exit", "bye"):
            print(f"\n{bot.summary()}")
            print("Take care of yourself.")
            break
        if not user_input:
            continue

        response = bot.chat(user_input)
        print(f"\n Bot: {response}\n")


if __name__ == "__main__":
    if "--finetune" in sys.argv:
        print(FINETUNE_CODE)
    elif "--demo" in sys.argv or len(sys.argv) == 1:
        run_demo()
    else:
        run_interactive()