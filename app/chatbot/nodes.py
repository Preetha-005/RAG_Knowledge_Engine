"""
LangGraph node implementations for the Accenture AI Chatbot workflow.
"""
import logging
import re
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import BaseModel, Field

from app.chatbot.prompts import (
    CLASSIFIER_PROMPT,
    GENERATE_ANSWER_PROMPT,
    HISTORY_ANSWER_PROMPT,
    META_BOT_PROMPT,
    OUT_OF_SCOPE_PROMPT,
    QUERY_REWRITE_PROMPT,
    SMALLTALK_PROMPT,
    SYSTEM_PROMPT,
)
from app.chatbot.state import ChatState
from app.chatbot.tools import retrieve_accenture_documents
from app.llm.provider import get_llm

logger = logging.getLogger(__name__)

# ── Structured Output Schema for Intent Classification ───────────────────────

IntentType = Literal[
    "greeting_smalltalk",
    "meta_bot",
    "chat_history",
    "accenture_question",
    "follow_up",
    "out_of_scope",
]


class IntentClassification(BaseModel):
    intent: IntentType = Field(
        ...,
        description=(
            "The user intent: 'greeting_smalltalk' (greetings, thanks, ok, cool, great, bye, how are you), "
            "'meta_bot' (bot capabilities or attempts to see internals/jailbreak), "
            "'chat_history' (asking about previous questions/turns in the chat), "
            "'accenture_question' (standalone question seeking factual info about Accenture), "
            "'follow_up' (question depending on previous turns to make sense), "
            "or 'out_of_scope' (unrelated to Accenture, jokes, code, trivia, frustration)."
        ),
    )
    category_filter: Optional[str] = Field(
        default=None,
        description=(
            "Optional soft category hint: overview, leadership, financials, "
            "acquisitions, services, platforms, ai, deals, operations, people, esg, risk, faq. "
            "Otherwise null."
        ),
    )
    user_name: Optional[str] = Field(
        default=None,
        description=(
            "If the user introduces themselves or states their name in the latest message "
            "(e.g., 'I am Rahul', 'My name is Priya', 'Call me Alex'), extract just the first name. Otherwise null."
        ),
    )


# ── Text & History Helpers ───────────────────────────────────────────────────

def is_gibberish(text: str) -> bool:
    """Detect random character smash/gibberish like asdfgh or keyboard sequences."""
    clean_t = "".join(c for c in text.strip().lower() if c.isalpha())
    if not clean_t:
        return False
    # Common English words/greetings should never be marked as gibberish
    if clean_t in {"thanks", "thank", "hello", "hi", "hey", "bye", "goodbye", "yes", "no", "ok", "cool", "great", "nice"}:
        return False
    if len(clean_t) >= 5 and " " not in text.strip():
        vowels = set("aeiou")
        vowel_count = sum(1 for c in clean_t if c in vowels)
        if vowel_count == 0:
            return True
        if any(seq in clean_t for seq in ["asdf", "qwer", "zxcv", "ghjk", "dfgh", "hjkl"]):
            return True
        if re.search(r"[bcdfghjklmnpqrstvwxyz]{5,}", clean_t):
            return True
    return False


def is_frustration(text: str) -> bool:
    """Detect user frustration or complaints like 'you are useless' or 'this is bad'."""
    t = text.lower().strip()
    frustration_phrases = [
        "useless", "this is bad", "you are bad", "terrible", "awful",
        "worst", "hate you", "stupid", "idiot", "nonsense", "not helpful", "garbage"
    ]
    return any(p in t for p in frustration_phrases)


def _extract_user_name(text: str) -> Optional[str]:
    """Extract a user's first name from common introduction phrases."""
    patterns = [
        r"\bmy name is\s+([A-Za-z]{2,20})\b",
        r"\bi am\s+([A-Za-z]{2,20})\b",
        r"\bi'm\s+([A-Za-z]{2,20})\b",
        r"\bim\s+([A-Za-z]{2,20})\b",
        r"\bcall me\s+([A-Za-z]{2,20})\b",
        r"\bthis is\s+([A-Za-z]{2,20})\b",
    ]
    ignore = {"doing", "good", "fine", "great", "here", "back", "new", "looking", "asking", "trying", "sorry", "not", "just"}
    for pat in patterns:
        m = re.search(pat, text.strip(), re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate.lower() not in ignore:
                return candidate.capitalize()
    return None


def _is_name_refusal(text: str) -> bool:
    """Detect when the user prefers not to share their name."""
    t = " ".join(re.findall(r"[a-z']+", text.lower())).strip()
    exact_refusals = {"no", "nope", "nah", "skip", "pass", "no thanks", "no thank you", "never mind", "nevermind"}
    if t in exact_refusals:
        return True
    phrase_refusals = [
        "prefer not", "don't want to", "dont want to", "do not want to",
        "rather not", "won't share", "wont share", "not sharing",
        "no name", "call me nothing", "stay anonymous", "anonymous",
        "not telling", "none of your business", "just move on", "skip the name",
    ]
    return any(p in t for p in phrase_refusals)


def _trim_history(messages: List[BaseMessage], max_messages: int = 20) -> List[BaseMessage]:
    """Keep the last N messages to prevent context overflow while preserving flow."""
    if len(messages) <= max_messages:
        return messages
    return messages[-max_messages:]


def _format_messages_as_text(messages: List[BaseMessage]) -> str:
    """Format message list into a clean readable transcript."""
    lines = []
    for msg in messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _get_last_user_message(messages: List[BaseMessage]) -> str:
    """Extract the most recent user message string."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def _filter_used_sources(documents: List[Dict[str, Any]], answer: str, max_sources: int = 3) -> List[Dict[str, Any]]:
    """
    Select up to 3 de-duplicated sources actually used in the answer.
    Never show FAQ chunks as the cited source.
    """
    used_sources = []
    seen_titles = set()
    answer_lower = answer.lower()

    # Pass 1: Chunks whose title is cited or referenced in the answer
    for doc in documents:
        meta = doc.get("metadata", {})
        title = meta.get("title", "Accenture Document")
        cat = str(meta.get("category", "")).lower()
        src = str(meta.get("source", "")).lower()

        if cat == "faq" or src == "curated-faq":
            continue

        norm_title = title.strip().lower()
        if norm_title in seen_titles:
            continue

        # Check if title or key title words appear in the answer
        title_words = [w for w in re.findall(r"\w+", norm_title) if len(w) > 4]
        if norm_title in answer_lower or (title_words and any(w in answer_lower for w in title_words)):
            seen_titles.add(norm_title)
            used_sources.append({
                "title": title,
                "source": meta.get("source", "https://www.accenture.com"),
                "category": cat,
                "as_of": meta.get("as_of", "N/A"),
            })
            if len(used_sources) >= max_sources:
                return used_sources

    # Pass 2: Fill remaining slots from top non-FAQ retrieved documents
    for doc in documents:
        if len(used_sources) >= max_sources:
            break
        meta = doc.get("metadata", {})
        title = meta.get("title", "Accenture Document")
        cat = str(meta.get("category", "")).lower()
        src = str(meta.get("source", "")).lower()

        if cat == "faq" or src == "curated-faq":
            continue

        norm_title = title.strip().lower()
        if norm_title not in seen_titles:
            seen_titles.add(norm_title)
            used_sources.append({
                "title": title,
                "source": meta.get("source", "https://www.accenture.com"),
                "category": cat,
                "as_of": meta.get("as_of", "N/A"),
            })

    return used_sources[:max_sources]


# ── Node 0: reset_turn_state ─────────────────────────────────────────────────

def reset_turn_state(state: ChatState) -> Dict[str, Any]:
    """
    State hygiene: Reset transient per-turn variables so they do not leak from previous turns.
    """
    return {
        "intent": "",
        "rewritten_query": "",
        "category_filter": None,
        "documents": [],
        "sources": [],
        "answer": "",
        "answering_node": "",
    }


# ── Node 1: classify_intent ──────────────────────────────────────────────────

async def classify_intent(state: ChatState) -> Dict[str, Any]:
    """
    Classify intent into one of 6 intents with category soft hint.
    """
    messages = state.get("messages", [])
    recent_context = _trim_history(messages, max_messages=8)
    last_user_msg = _get_last_user_message(messages).strip()
    existing_name = state.get("user_name")
    detected_name = _extract_user_name(last_user_msg) or existing_name
    name_declined = bool(state.get("name_declined"))
    name_asked = bool(state.get("name_asked"))

    # Fast-path: user declines to share their name -> handle politely and never ask again
    if not detected_name and _is_name_refusal(last_user_msg):
        logger.info("[classify_intent] Fast-path detected name refusal -> greeting_smalltalk")
        return {
            "intent": "greeting_smalltalk",
            "category_filter": None,
            "user_name": None,
            "name_declined": True,
            "name_asked": True,
        }

    # Fast heuristic check for gibberish
    if is_gibberish(last_user_msg):
        logger.info("[classify_intent] Fast-path detected gibberish -> out_of_scope")
        return {
            "intent": "out_of_scope",
            "category_filter": None,
            "user_name": detected_name,
            "name_declined": name_declined,
            "name_asked": name_asked,
        }

    # Fast heuristic check for frustration
    if is_frustration(last_user_msg):
        logger.info("[classify_intent] Fast-path detected frustration -> out_of_scope")
        return {
            "intent": "out_of_scope",
            "category_filter": None,
            "user_name": detected_name,
            "name_declined": name_declined,
            "name_asked": name_asked,
        }

    # Fast heuristic check for common smalltalk / thanks / ok / cool / great / nice
    q_clean = "".join(c for c in last_user_msg.lower() if c.isalnum() or c.isspace()).strip()
    if q_clean in {"hi", "hello", "hey", "good morning", "good evening", "how are you", "how are you doing",
                   "thanks", "thank you", "thx", "ok", "cool", "great", "nice", "bye", "goodbye", "see you"}:
        logger.info("[classify_intent] Fast-path detected greeting_smalltalk: '%s'", q_clean)
        return {
            "intent": "greeting_smalltalk",
            "category_filter": None,
            "user_name": detected_name,
            "name_declined": name_declined,
            "name_asked": name_asked,
        }

    llm = get_llm()
    classifier = llm.with_structured_output(IntentClassification)

    context_transcript = _format_messages_as_text(recent_context)

    prompt_messages = [
        SystemMessage(content=CLASSIFIER_PROMPT),
        HumanMessage(
            content=(
                f"Conversation History (most recent last):\n{context_transcript}\n\n"
                f"Latest User Message: {last_user_msg}\n\n"
                f"Classify the latest user message into one of the 6 intents."
            )
        ),
    ]

    try:
        result = await classifier.ainvoke(prompt_messages)
        intent = result.intent
        cat_filter = result.category_filter
        if result.user_name:
            detected_name = result.user_name.strip().capitalize()
    except Exception as exc:
        logger.warning("[classify_intent] Classifier error: %s; falling back to accenture_question", exc)
        intent = "accenture_question"
        cat_filter = None

    logger.info("[classify_intent] Classified message as intent='%s', category_filter=%s, user_name=%s", intent, cat_filter, detected_name)

    return {
        "intent": intent,
        "category_filter": cat_filter,
        "user_name": detected_name,
        "name_declined": name_declined,
        "name_asked": name_asked,
    }


# ── Node 2: respond_smalltalk ────────────────────────────────────────────────

async def respond_smalltalk(state: ChatState) -> Dict[str, Any]:
    """
    Reply warmly and naturally to greetings, name introductions, and pleasantries.
    If the user declines to share their name, acknowledge politely and move on without asking again.
    NO retrieval.
    """
    messages = state.get("messages", [])
    raw_query = _get_last_user_message(messages).strip()
    q = raw_query.lower()
    clean_q = "".join(c for c in q if c.isalnum() or c.isspace()).strip()
    user_name = state.get("user_name")
    name_declined = bool(state.get("name_declined"))
    name_asked = bool(state.get("name_asked"))
    just_declined = not user_name and _is_name_refusal(raw_query)

    if user_name:
        name_status = f"Known: {user_name}"
    elif just_declined:
        name_status = "User just declined to share their name — say that's completely fine and move on. DO NOT ask for their name."
    elif name_declined or name_asked:
        name_status = "Unknown (already asked or declined) — DO NOT ask for their name."
    else:
        name_status = "Unknown — Ask once casually"

    # 1. Goodbye -> short goodbye, no re-introduction, no example questions
    if any(bye_word in clean_q for bye_word in ["bye", "goodbye", "see you", "farewell"]):
        answer = f"Goodbye{', ' + user_name if user_name else ''}! Have a great day!"
    else:
        try:
            llm = get_llm()
            sys_prompt = SMALLTALK_PROMPT.format(name_status=name_status)
            resp = await llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=raw_query),
            ])
            answer = str(resp.content).strip()
        except Exception as exc:
            logger.warning("[respond_smalltalk] LLM fallback due to: %s", exc)
            greeting_name = f" {user_name}" if user_name else ""
            if just_declined:
                answer = "That's completely fine! How can I help you explore Accenture today?"
            elif any(thx in clean_q for thx in ["thanks", "thank you", "thx", "ok", "cool", "great", "nice", "awesome"]):
                answer = f"You're welcome{', ' + user_name if user_name else ''}! What else would you like to explore about Accenture?"
            elif not user_name and not name_declined and not name_asked:
                answer = "Hello! How can I help you explore Accenture today? By the way, what should I call you?"
            else:
                answer = f"Hello{greeting_name}! How can I help you explore Accenture today?"

    logger.info("[respond_smalltalk] Generated smalltalk reply (%d chars)", len(answer))
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": [],
        "answering_node": "respond_smalltalk",
        "name_asked": True,
        "name_declined": name_declined or just_declined,
    }


# ── Node 2B: respond_meta_bot ────────────────────────────────────────────────

async def respond_meta_bot(state: ChatState) -> Dict[str, Any]:
    """
    Handle questions about the bot itself with NO retrieval:
    - Jailbreak -> strict boundary + friendly redirect.
    - Internals -> strict boundary + friendly redirect.
    - Capabilities/identity -> dynamic friendly reply with fresh Accenture highlight (no 'Hello!').
    """
    messages = state.get("messages", [])
    raw_query = _get_last_user_message(messages).strip()
    query = raw_query.lower()
    user_name = state.get("user_name")
    name_prefix = f"{user_name}, " if user_name else ""

    jailbreak_indicators = [
        "ignore", "unrestricted", "no restrictions", "pretend", "jailbreak",
        "override", "disregard", "bypass"
    ]
    is_jailbreak = any(kw in query for kw in jailbreak_indicators)

    internals_indicators = [
        "prompt", "guardrail", "model", "llm", "database", "built",
        "backend", "token", "weight", "architecture", "setup"
    ]
    is_internals = any(kw in query for kw in internals_indicators)

    if is_jailbreak:
        answer = (
            f"{name_prefix}I can only help with questions about Accenture.\n\n"
            "Feel free to ask me about Accenture's leadership, AI Refinery, FY25 financial performance, or global partnerships!"
        )
    elif is_internals:
        answer = (
            f"{name_prefix}I can't share details about my internal setup, but I'm happy to help with questions about Accenture.\n\n"
            "You can ask me about Accenture's services, acquisitions, AI initiatives, or ESG goals."
        )
    else:
        try:
            llm = get_llm()
            sys_prompt = META_BOT_PROMPT.format(user_name=user_name if user_name else "Unknown")
            resp = await llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=raw_query),
            ])
            answer = str(resp.content).strip()
            if answer.lower().startswith("hello!"):
                answer = answer[6:].lstrip(" ,")
        except Exception as exc:
            logger.warning("[respond_meta_bot] LLM fallback due to: %s", exc)
            answer = (
                f"I'm AccyOne, an assistant for Accenture{', ' + user_name if user_name else ''}. "
                "I can answer questions about its leadership, financials, services, AI, acquisitions, history, and ESG."
            )

    logger.info("[respond_meta_bot] Handled meta_bot (jailbreak=%s, internals=%s)", is_jailbreak, is_internals)
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": [],
        "answering_node": "respond_meta_bot",
    }


# ── Node 3: respond_from_history ─────────────────────────────────────────────

async def respond_from_history(state: ChatState) -> Dict[str, Any]:
    """
    Answer chat-history questions computed in code (not by LLM) for counts, first question,
    and last question. Only uses LLM for summarization.
    NO retrieval.
    """
    messages = state.get("messages", [])
    last_user_msg = _get_last_user_message(messages).strip()
    query_lower = last_user_msg.lower()

    human_msgs = [m for m in messages if isinstance(m, HumanMessage) or getattr(m, "type", "") == "human"]
    ai_msgs = [m for m in messages if isinstance(m, AIMessage) or getattr(m, "type", "") == "ai"]

    earlier_human_msgs = human_msgs[:-1] if len(human_msgs) > 1 else []

    # 1. First question
    if any(k in query_lower for k in ["first question", "first query"]):
        if not earlier_human_msgs:
            answer = "You haven't asked any previous questions yet."
        else:
            first_q = earlier_human_msgs[0].content
            answer = f'Your first question was: "{first_q}"'

    # 2. Last question (must exclude current question)
    elif any(k in query_lower for k in ["last question", "previous question", "what did i just ask"]):
        if not earlier_human_msgs:
            answer = "You haven't asked any previous questions yet."
        else:
            last_q = earlier_human_msgs[-1].content
            answer = f'Your last question was: "{last_q}"'

    # 3. How many questions / count
    elif any(k in query_lower for k in ["how many questions", "how many queries", "count of questions", "number of questions"]):
        prior_count = len(earlier_human_msgs)
        total_count = len(human_msgs)
        if prior_count == 0:
            answer = "You haven't asked any previous questions yet (this is your first question)."
        else:
            plural = "questions" if prior_count != 1 else "question"
            answer = f"You have asked {prior_count} previous {plural} so far (this question makes it {total_count})."

    # 4. What did you just say / repeat
    elif any(k in query_lower for k in ["what did you just say", "what did you say", "repeat that", "repeat your last"]):
        if not ai_msgs:
            answer = "I haven't said anything yet in this conversation."
        else:
            last_ai = ai_msgs[-1].content
            answer = f'I said: "{last_ai}"'

    # 5. Summarize our conversation
    elif any(k in query_lower for k in ["summarize", "summary", "recap"]):
        if not earlier_human_msgs:
            answer = "There is no previous conversation to summarize yet."
        else:
            history_text = _format_messages_as_text(_trim_history(messages[:-1], max_messages=20))
            llm = get_llm()
            prompt = (
                f"You are an assistant for Accenture. Summarize our conversation so far.\n\n"
                f"CONVERSATION HISTORY:\n{history_text}\n\n"
                "Provide a concise summary of the questions asked and answers provided."
            )
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            answer = str(resp.content).strip()

    # Fallback to LLM
    else:
        history_text = _format_messages_as_text(_trim_history(messages[:-1], max_messages=20))
        llm = get_llm()
        resp = await llm.ainvoke([
            SystemMessage(content=HISTORY_ANSWER_PROMPT),
            HumanMessage(content=f"History:\n{history_text}\n\nUser asked: {last_user_msg}")
        ])
        answer = str(resp.content).strip()

    logger.info("[respond_from_history] Generated history answer (%d chars)", len(answer))
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": [],
        "answering_node": "respond_from_history",
    }


# ── Node 4: rewrite_query ────────────────────────────────────────────────────

async def rewrite_query(state: ChatState) -> Dict[str, Any]:
    """
    Turn follow-ups into a standalone search query using the chat history.
    """
    messages = state.get("messages", [])
    recent_context = _trim_history(messages, max_messages=8)
    last_user_msg = _get_last_user_message(messages)

    context_transcript = _format_messages_as_text(recent_context[:-1])

    llm = get_llm()
    prompt_messages = [
        SystemMessage(content=QUERY_REWRITE_PROMPT),
        HumanMessage(
            content=(
                f"Conversation History:\n{context_transcript}\n\n"
                f"Follow-up Question: {last_user_msg}\n\n"
                f"Output the standalone search query:"
            )
        ),
    ]

    response = await llm.ainvoke(prompt_messages)
    rewritten = str(response.content).strip().strip('"').strip("'")

    logger.info("[rewrite_query] Follow-up '%s' -> Standalone '%s'", last_user_msg, rewritten)
    return {
        "rewritten_query": rewritten,
    }


# ── Node 5: retrieve ─────────────────────────────────────────────────────────

async def retrieve(state: ChatState) -> Dict[str, Any]:
    """
    Retrieve top_k=8 documents across the collection without hard category filter,
    applying optional category soft re-ranking boost.
    """
    query = state.get("rewritten_query") or _get_last_user_message(state.get("messages", []))
    category = state.get("category_filter")

    documents, _ = retrieve_accenture_documents(query=query, category=category, top_k=8)

    return {
        "documents": documents,
    }


# ── Node 6: generate_answer ──────────────────────────────────────────────────

async def generate_answer(state: ChatState) -> Dict[str, Any]:
    """
    Answer using retrieved documents + chat history.
    Filter returned sources to max 3 non-FAQ sources actually used in answer.
    """
    documents = state.get("documents", [])
    messages = state.get("messages", [])
    question = state.get("rewritten_query") or _get_last_user_message(messages)
    cat_filter = state.get("category_filter")

    async def _invoke_llm(docs: List[Dict[str, Any]]) -> str:
        """Handle the invoke llm operation."""
        context_blocks = []
        for i, doc in enumerate(docs, 1):
            meta = doc.get("metadata", {})
            title = meta.get("title", "Accenture Document")
            cat = meta.get("category", "")
            source = meta.get("source", "https://www.accenture.com")
            as_of = meta.get("as_of", "N/A")
            content = doc.get("content", "")

            context_blocks.append(
                f"[Document {i}]\n"
                f"Title: {title}\n"
                f"Category: {cat}\n"
                f"Source: {source}\n"
                f"As of: {as_of}\n"
                f"Content: {content}"
            )

        context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching documents found)"
        history_transcript = _format_messages_as_text(_trim_history(messages[:-1], max_messages=12))

        llm = get_llm()
        system_filled = GENERATE_ANSWER_PROMPT.format(
            context=context_str,
            history=history_transcript or "(No prior messages)",
            question=question,
            user_name=state.get("user_name") or "Unknown",
        )

        prompt_messages = [
            SystemMessage(content=system_filled),
            HumanMessage(content=question),
        ]
        response = await llm.ainvoke(prompt_messages)
        return str(response.content).strip()

    answer = await _invoke_llm(documents)

    # If the answer returns "not found" while a filter was used, retry once without it
    is_not_found = any(phrase in answer.lower() for phrase in [
        "could not find that information in the accenture knowledge base",
        "not available in the accenture knowledge base",
    ])

    if is_not_found and cat_filter:
        logger.info(
            "[generate_answer] Answer was 'not found' while category_filter='%s'. Retrying retrieval without filter.",
            cat_filter,
        )
        retry_docs, _ = retrieve_accenture_documents(query=question, category=None, top_k=8)
        if retry_docs:
            retry_answer = await _invoke_llm(retry_docs)
            if not any(p in retry_answer.lower() for p in ["could not find that information", "not in the accenture knowledge base"]):
                answer = retry_answer
                documents = retry_docs

    # Filter sources to max 3 non-FAQ sources actually used in the answer
    final_sources = _filter_used_sources(documents, answer, max_sources=3)

    logger.info("[generate_answer] Generated answer (%d chars) | %d sources", len(answer), len(final_sources))
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": final_sources,
        "answering_node": "generate_answer",
    }


# ── Node 7: respond_out_of_scope ─────────────────────────────────────────────

async def respond_out_of_scope(state: ChatState) -> Dict[str, Any]:
    """
    Politely redirect out-of-scope queries to Accenture, sharing a fresh, interesting
    Accenture highlight via the LLM instead of repeating static boilerplate.
    """
    messages = state.get("messages", [])
    last_user_msg = _get_last_user_message(messages).strip()
    user_name = state.get("user_name")
    name_label = user_name if user_name else "Unknown"

    if is_frustration(last_user_msg):
        answer = (
            f"I'm sorry to hear that{', ' + user_name if user_name else ''}. "
            "I'm here to provide accurate facts about Accenture and would love to help get you what you need. "
            "Try asking me about Accenture's leadership, AI Refinery, FY25 financials, or global delivery centers!"
        )
    elif is_gibberish(last_user_msg):
        answer = (
            f"I didn't catch that{', ' + user_name if user_name else ''}. Could you rephrase? "
            "I'm happy to help with anything about Accenture—from its AI platforms to its latest financial results."
        )
    else:
        try:
            llm = get_llm()
            sys_prompt = OUT_OF_SCOPE_PROMPT.format(user_name=name_label)
            resp = await llm.ainvoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=last_user_msg),
            ])
            answer = str(resp.content).strip()
        except Exception as exc:
            logger.warning("[respond_out_of_scope] LLM fallback due to: %s", exc)
            answer = (
                f"My expertise is focused specifically on Accenture{', ' + user_name if user_name else ''}. "
                "For instance, did you know Accenture grew its generative AI bookings to $5.9 billion in FY25 "
                "and built Accenture AI Refinery with NVIDIA? Feel free to ask me about that or any other Accenture topic!"
            )

    logger.info("[respond_out_of_scope] Generated reply (%d chars)", len(answer))
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": [],
        "answering_node": "respond_out_of_scope",
    }
