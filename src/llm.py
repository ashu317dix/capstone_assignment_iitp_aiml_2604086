import os
import re

REFUSAL = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT CONTEXT: no retrieved policy passed the minimum relevance score."
MAX_WORDS = 80
SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")

GOAL = ("You are Swiggy Care Copilot, a customer-care assistant. Answer the customer's question using only the "
        "policy text and memory notes given in the Context section.")
CONSTRAINT = ("- Use only facts from the Context. Never use outside knowledge.\n"
              f"- Keep the answer under {MAX_WORDS} words.\n"
              "- End the answer with the source tag of the context line you used, for example [P02] or [MEMORY].\n"
              f"- If the Context is empty or does not answer the question, reply exactly: \"{REFUSAL}\"")
FORMAT = "One or two plain sentences, then the source tag in square brackets. No lists, no greeting."
EXAMPLES = (
    "Example 1\n"
    "Context: [P06] Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be "
    "paid online.\n"
    "Question: Can I pay cash for a 2500 rupee order?\n"
    "Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid "
    "online. [P06]\n\n"
    "Example 2\n"
    f"Context: {INSUFFICIENT}\n"
    "Question: What is the weather in Delhi today?\n"
    f"Answer: {REFUSAL}")


def system_prompt():
    """The fixed part of every prompt (everything except Context and Question)."""
    return f"## Goal\n{GOAL}\n\n## Constraint\n{CONSTRAINT}\n\n## Format\n{FORMAT}\n\n## Example\n{EXAMPLES}\n"


def build_prompt(query, chunks, history=None):
    """Full prompt with labelled sections. chunks: list of {'id', 'text'}; empty list = insufficient context."""
    lines = [f"[{c['id']}] {' '.join(str(c['text']).split())}" for c in chunks]
    context = "\n".join(lines) if lines else INSUFFICIENT
    convo = "\n".join(f"- {' '.join(str(h).split())}" for h in (history or [])) or "(none)"
    return (f"## Goal\n{GOAL}\n\n## Context\n{context}\n\n## Constraint\n{CONSTRAINT}\n\n## Format\n{FORMAT}\n\n"
            f"## Example\n{EXAMPLES}\n\n## Conversation so far\n{convo}\n\n## Question\n{query.strip()}\n\n## Answer\n")


def _section(prompt, name):
    m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", prompt, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "my", "i", "to", "of", "for", "and", "or", "it", "do", "does", "what",
         "how", "can", "will", "be", "in", "on", "after", "get", "any", "me", "you", "your", "with", "at", "by"}


def _words(s):
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP}


def mock_llm(prompt):
    """Stand-in for a real model: answers only from the first Context line, under 80 words, ending with its tag.
    Returns exactly REFUSAL when the Context is marked insufficient."""
    context = _section(prompt, "Context")
    question = _section(prompt, "Question")
    if not context or context.startswith("INSUFFICIENT"):
        return REFUSAL
    first = next((ln for ln in context.splitlines() if re.match(r"^\[(P\d{2}|MEMORY)\]", ln)), None)
    if first is None:
        return REFUSAL
    tag, text = re.match(r"^\[(P\d{2}|MEMORY)\]\s*(.*)$", first).groups()
    text = re.sub(r"^P\d{2}\s*-\s*[^:]*:\s*", "", text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(" ".join(sentences).split()) > MAX_WORDS - 2:
        q = _words(question)
        ranked = sorted(range(len(sentences)), key=lambda i: (-len(q & _words(sentences[i])), i))
        sentences = [sentences[i] for i in sorted(ranked[:2])]
    words = " ".join(sentences).split()
    answer = " ".join(words[:MAX_WORDS - 2]) + ("..." if len(words) > MAX_WORDS - 2 else "")
    return f"{answer} [{tag}]"


def write_system_prompt():
    os.makedirs("prompts", exist_ok=True)
    with open(SYSTEM_PROMPT_PATH, "w", encoding="utf-8") as f:
        f.write("# System prompt (static part)\n\n"
                "`src/llm.py` builds every prompt as Goal, Context, Constraint, Format, Example, Question. "
                "Context and Question change per call; everything below is fixed.\n\n" + system_prompt())