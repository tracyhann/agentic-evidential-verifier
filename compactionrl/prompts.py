"""Fixed prompt templates (system, q_sum summarization instruction, u_resume)."""

SYSTEM_PROMPT = (
    "You are a research assistant that answers a question by searching a small "
    "document collection.\n"
    "Tools:\n"
    "- <search>query</search> : returns the most relevant documents not yet shown, "
    "inside <information>...</information>.\n"
    "- <answer>short answer</answer> : submit the final short answer and finish.\n"
    "Questions may require combining facts from multiple documents (multi-hop). "
    "Your context window is limited, so be concise.\n"
    "Every reply must contain exactly one tool tag.\n"
    "Example replies:\n"
    "<search>Sneaky Pete actor Marius Josipovic</search>\n"
    "<search>Giovanni Ribisi birth date</search>\n"
    "<answer>December 17, 1974</answer>"
)

FIRST_USER = "Question: {question}"

# System prompt for the EDL belief-state agent: the acting context contains the
# goal + verified beliefs (gated by the EDL cascade), never raw observations.
SYSTEM_PROMPT_BELIEF = (
    "You are a research assistant that answers a question by searching a document "
    "collection. After each search, verified facts are extracted into your belief "
    "list automatically; you will see the updated list, not raw documents.\n"
    "Tools:\n"
    "- <search>query</search> : search for new documents (refine queries using "
    "entities from your beliefs).\n"
    "- <answer>short answer</answer> : submit the final short answer.\n"
    "Answer as soon as your beliefs contain the needed fact. Beliefs marked "
    "CONFLICTS are disputed - verify with another search before relying on them.\n"
    "Every reply must contain exactly one tool tag.\n"
    "Example replies:\n"
    "<search>Sneaky Pete actor Marius Josipovic</search>\n"
    "<search>Giovanni Ribisi birth date</search>\n"
    "<answer>December 17, 1974</answer>"
)

# q_sum -- fixed summarization instruction (paper Sec. 4.1: preserve original goal,
# completed actions, important observations, unresolved errors, current state,
# plausible next steps).
Q_SUM = (
    "Your context window is nearly full and will be compacted. Write a concise "
    "summary of the interaction so far that preserves all information necessary to "
    "continue the task: the original goal (the exact question being answered), "
    "completed actions (searches already issued), important observations (key facts, "
    "names, dates, and entities found so far, stated exactly), unresolved errors or "
    "gaps, the current state, and plausible next steps. Output only the summary."
)

# u_resume -- fixed template containing the generated summary (paper Eq. 9).
# Note: the original question is NOT restated verbatim; it must survive via the summary.
U_RESUME = (
    "You are resuming a task after context compaction. The summary of your progress "
    "so far is:\n<summary>\n{summary}\n</summary>\n"
    "Continue the task from this state using the tools "
    "(<search>query</search> / <answer>short answer</answer>)."
)
