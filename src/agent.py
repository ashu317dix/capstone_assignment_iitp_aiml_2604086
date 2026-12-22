import os
import re

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.tools import TOOLS

REPORT = os.path.join("docs", "agent_report.md")

WELL_FORMED_ID = re.compile(r"\bORD\d{6}\b")
ORDER_LIKE = re.compile(r"\bORD\d\w*\b")  # ORD then a digit, so the word ORDER never counts
LATE_WORDS = re.compile(r"\b(late|later|delay|delayed|wait|waiting|compensat\w*|long time|took ages|after an hour)\b")
RECALL_Q = re.compile(r"\b(what did i ask|did i ask|i asked|asked earlier|asked before)\b")
FACTS_Q = re.compile(r"\b(my name|which order|what order|where am i from|my city|remind me)\b")
GREETING = re.compile(r"^\s*(hi|hello|hey|namaste)\b")
RISK_Q = re.compile(r"\brefund risk\b|\brisk\b")

MALFORMED_REPLY = "That order ID does not look right. Order IDs are ORD followed by exactly 6 digits, like ORD000266."
EMPTY_REPLY = "Please type your question so I can help."
NOT_FOUND_REPLY = "I could not find that order. Please check the order ID and try again."

RULES = [
    ("R1", "Empty or blank message", "No tool. Ask for a question."),
    ("R2", "Looks like an order ID (ORD + digit) but not ORD + exactly 6 digits, and no valid ID",
     "No tool. Refuse and show the correct format."),
    ("R5", "A well-formed order ID in the message",
     "get_order_details; if it errors, refuse and stop (one call only); else check_delay_compensation; "
     "predict_refund_risk if risk is asked."),
    ("R3", "Asks what was said earlier ('what did I ask')", "No tool. Vector memory recall(k=2); [MEMORY] goes first in Context."),
    ("R4", "Asks about the customer ('my name', 'which order', 'remind me')", "No tool. Key facts via .get()."),
    ("R6", "No ID, but about lateness or compensation and memory holds a last order", "Same as R5 with the remembered ID."),
    ("R7", "Greeting or introduction with no question mark", "No tool. Greet by name from key facts."),
    ("R8", "Anything else", "search_policy; refuse if the top score is below MIN_SCORE, else answer with a citation."),
]


def perceive(message):
    from src.text import classify_ticket
    text = (message or "").strip()
    valid = [m.upper() for m in WELL_FORMED_ID.findall(text.upper())]
    looks_like = [m for m in ORDER_LIKE.findall(text.upper()) if not WELL_FORMED_ID.fullmatch(m)]
    label, conf = classify_ticket(text) if text else (None, 0.0)
    low = text.lower()
    return {"text": text, "valid_ids": valid, "malformed_ids": looks_like, "class": label,
            "confidence": round(float(conf), 4),
            "about_lateness": bool(LATE_WORDS.search(low)) or label == "late_delivery",
            "recall_question": bool(RECALL_Q.search(low)), "facts_question": bool(FACTS_Q.search(low)),
            "greeting": bool(GREETING.search(low)) and "?" not in text, "asks_risk": bool(RISK_Q.search(low))}


def _step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})
    return observation


def _act(trace, name, arg, why):
    return _step(trace, why, name, arg, TOOLS[name](arg))


def _history(session, recalled):
    lines = [session.facts()] + [f"{h['role']}: {h['text']}" for h in session.history_for_prompt()]
    lines += [f"recalled turn {r['turn']} (score {r['score']:.3f}): {r['text']}" for r in recalled]
    return lines


def _order_flow(trace, p, order_id, source):
    """R5 / R6: look the order up, then apply P01 (and score risk if asked)."""
    details = _act(trace, "get_order_details", order_id,
                   f"Reason: {source} order ID {order_id}, so I look it up first.")
    if "error" in details:
        _step(trace, "Observe: the lookup failed, so I refuse and call no other tool.", "refuse", order_id,
              details["error"])
        return NOT_FOUND_REPLY, None
    comp = _act(trace, "check_delay_compensation", order_id,
                f"Reason: the order exists; I apply policy P01 (ticket class '{p['class']}').")
    statement = (f"Order {order_id} arrived {comp['delay_min']} minutes after the promised time. Under policy P01 "
                 f"this delay earns INR {comp['compensation_inr']} compensation.")
    if p["asks_risk"]:
        risk = _act(trace, "predict_refund_risk", order_id, "Reason: the customer asked about refund risk.")
        statement += (f" Its refund-risk score is {risk['risk_probability']:.2f}, "
                      f"{'at or above' if risk['at_or_above_threshold'] else 'below'} the {risk['threshold']} threshold.")
    return statement, {"id": "P01", "text": statement}


def run_agent(message, session):
    """Answer one message. Returns {answer, trace, rule, tools, memory}."""
    trace = []
    p = perceive(message)
    _step(trace, "Perceive: read the message, find order IDs and classify the ticket.", "perceive", p["text"],
          {k: p[k] for k in ("class", "confidence", "valid_ids", "malformed_ids", "about_lateness",
                             "recall_question", "facts_question")})
    turn = session.add_user(p["text"]) if p["text"] else None
    recalled, used, chunks, rule, final = [], "buffer", [], None, None

    if not p["text"]:
        rule, final = "R1", EMPTY_REPLY
    elif p["malformed_ids"] and not p["valid_ids"]:
        rule, final = "R2", MALFORMED_REPLY
    elif p["valid_ids"]:
        rule = "R5"
        final, chunk = _order_flow(trace, p, p["valid_ids"][-1], "the message has")
        chunks = [chunk] if chunk else []
    elif p["recall_question"]:
        rule, used = "R3", "vector memory"
        recalled = session.recall(p["text"], k=2, before_turn=turn)
        _step(trace, "Reason: this asks what was said before, so I search vector memory (no tool).", "recall",
              p["text"], recalled)
        if recalled:
            best = recalled[0]
            chunks = [{"id": "MEMORY", "text": f"In turn {best['turn']} you asked: \"{best['text']}\" "
                                             f"(similarity {best['score']:.3f})."}]
    elif p["facts_question"]:
        rule, used = "R4", "key facts"
        kf = session.key_facts
        _step(trace, "Reason: this asks about the customer, so I read the key facts (no tool).", "key_facts", None, dict(kf))
        chunks = [{"id": "MEMORY", "text": f"Your name is {kf.get('name', 'not given yet')}. The order you "
                                         f"complained about is {kf.get('last_order_id', 'not given yet')}."}]
    elif p["about_lateness"] and session.key_facts.get("last_order_id"):
        rule, used = "R6", "key facts"
        final, chunk = _order_flow(trace, p, session.key_facts.get("last_order_id"), "memory holds the last")
        chunks = [chunk] if chunk else []
    elif p["greeting"]:
        rule, used = "R7", "key facts"
        final = f"Hi {session.key_facts.get('name', 'there')}, how can I help with your order today?"
    else:
        rule = "R8"
        found = _act(trace, "search_policy", p["text"], "Reason: a policy question, so I search the handbook.")
        from src.rag import MIN_SCORE
        top = found["results"][0]["score"] if found["results"] else 0.0
        if top >= MIN_SCORE:
            chunks = [{"id": r["policy_id"], "text": r["text"]} for r in found["results"]]
        _step(trace, f"Observe: top score {top:.3f} vs MIN_SCORE {MIN_SCORE:.3f}.", "check_score", top,
              "enough context" if chunks else "insufficient context")

    if final is None or (rule in ("R5", "R6") and chunks):
        final = mock_llm(build_prompt(p["text"], chunks, _history(session, recalled)))
    _step(trace, f"Answer using rule {rule}.", "answer", None, final)
    if p["text"]:
        session.add_ai(final)
    tools = [t["action"] for t in trace if t["action"] in TOOLS]
    return {"answer": final, "trace": trace, "rule": rule, "tools": tools,
            "memory": {"component": used, "buffer_tokens": session.view_tokens(), "dropped": session.dropped(),
                       "recalled": [(r["turn"], round(r["score"], 3)) for r in recalled]}}


SCRIPT = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
          "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
          "How do I change my registered mobile number?", "Do Gold members get free delivery?",
          "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
          "Is Cash on Delivery allowed for a 2500 rupee order?",
          "Remind me which order I complained about and what is my name?",
          "What did I ask earlier about changing my number?"]

SCENARIOS = [("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, P01"),
             ("Order ORD000047 arrived late", "delay 58, INR 50"),
             ("ORD000009 reached after a long wait", "delay 30, INR 50"),
             ("ORD000001 was a bit late", "delay 29, INR 0"),
             ("ORD000002 was fine, just checking the status", "delay 8, INR 0"),
             ("ORD999999 never reached me", "only get_order_details"),
             ("Where is ORD00026?", "no tool"),
             ("How long does a card refund take?", "search_policy, cites P02")]

SINGLE_VS_MULTI = "\n".join([
    "- One agent can choose between four tools with a short set of rules.",
    "- It can look up an order, check compensation and score risk in the same chat.",
    "- One chat history makes it easier to follow each decision.",
    "- Extra agents would add waiting time and could lose details during handoffs.",
    "- If payouts needed separate permissions, a router could send the message and order ID to an order agent.",
    "- That agent would check the delay and pass the order ID, amount and policy ID to a payout agent.",
    "- The payout agent would need human approval before sending money.",
])


def scenario_matches(expected, out):
    tools = out["tools"]
    answer = out["answer"]
    if expected.startswith("delay"):
        delay, credit = re.findall(r"[0-9]+", expected)[:2]
        return (tools == ["get_order_details", "check_delay_compensation"]
                and f"arrived {delay} minutes" in answer
                and f"INR {credit} compensation" in answer and "[P01]" in answer)
    if expected == "only get_order_details":
        return tools == ["get_order_details"] and answer == NOT_FOUND_REPLY
    if expected == "no tool":
        return not tools and answer == MALFORMED_REPLY
    return (expected == "search_policy, cites P02" and tools == ["search_policy"]
            and "[P02]" in answer)


def _md(s):
    return str(s).replace("|", "/").replace("\n", " ")


def main():
    lines = ["# Agent report (Part E)", "", "Generated by `python -m src.agent`.", "",
             "## E1 Rule table (Reason step)", "", "Rules are checked in this order; the first match wins.", "",
             "| Rule | When | What the agent does |", "|---|---|---|"]
    lines += [f"| {r} | {_md(w)} | {_md(a)} |" for r, w, a in RULES]

    lines += ["", "## E2 Refusal checks", "", "| Message | Tools called | Answer |", "|---|---|---|"]
    for msg in ["Where is ORD12?", "   ", "ORD999999 never reached me"]:
        out = run_agent(msg, Memory())
        lines.append(f"| `{_md(msg) or '(blank)'}` | {', '.join(out['tools']) or 'none'} | {_md(out['answer'])} |")

    lines += ["", "## E3 Twelve-turn memory transcript", "",
              f"Buffer view limit: MAX_CONTEXT_TOKENS = {Memory().max_tokens} words.", "",
              "| Turn | Customer | Tools | Buffer tokens | Dropped older turns | Recalled (turn, score) | Memory used | Answer |",
              "|---|---|---|---|---|---|---|---|"]
    session = Memory()
    for i, msg in enumerate(SCRIPT, 1):
        out = run_agent(msg, session)
        m = out["memory"]
        lines.append(f"| {i} | {_md(msg)} | {', '.join(out['tools']) or 'none'} | {m['buffer_tokens']} | "
                     f"{'yes' if m['dropped'] else 'no'} | {m['recalled'] or '-'} | {m['component']} | {_md(out['answer'])} |")
    lines += ["", f"Key facts at the end: `{session.key_facts}`"]

    lines += ["", "## E4 Tool scenarios", "", "| # | Message | Expected | Tools called | Answer | Match |", "|---|---|---|---|---|---|"]
    matches = 0
    for i, (msg, exp) in enumerate(SCENARIOS, 1):
        out = run_agent(msg, Memory())
        ok = scenario_matches(exp, out)
        matches += int(ok)
        tools = ", ".join(out["tools"]) or "none"
        lines.append(f"| {i} | {_md(msg)} | {exp} | {tools} | {_md(out['answer'])} | {'Yes' if ok else 'No'} |")
    lines += ["", f"{matches} of {len(SCENARIOS)} scenarios matched."]

    lines += ["", "### Full trace for scenario 1", "", "```"]
    for step in run_agent(SCENARIOS[0][0], Memory())["trace"]:
        lines.append(str(step))
    lines += ["```", "", "## E5 One agent or several?", "", SINGLE_VS_MULTI, ""]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[lines.index("## E4 Tool scenarios"):lines.index("### Full trace for scenario 1")]))


if __name__ == "__main__":
    main()