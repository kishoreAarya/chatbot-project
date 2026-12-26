# ITERATIVE LOOP AGENT 2

import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

try:
    from src.llm_router import get_resilient_llm, get_structured_llm
except ModuleNotFoundError:
    from llm_router import get_resilient_llm, get_structured_llm  

generator_llm = get_resilient_llm(temperature=0.7)
optimizer_llm = get_resilient_llm(temperature=0.5)

# 1. STRUCTURED OUTPUT FOR THE CRITIC
class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(description = "Return 'approved' if punchy, original, under 280 chars, and funny/insightful; otherwise 'needs_improvement'.")
    feedback: str = Field(description = "Specific, constructive critique explaining exact weaknesses and how to improve.")

class PostState(TypedDict):
    topic: str
    post: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int

    post_history: Annotated[list[str], operator.add]
    feedback_history: Annotated[list[str], operator.add]

# 3. NODE 1: GENERATE (Runs ONLY once at the start)
def generate(state: PostState) -> dict:
    topic = state.get("topic") or "Indian Railways"
    print(f"\n[Node 1 - generate]: Writing initial post on '{topic}'...")

    prompt = (
        f"Write a short, original, punchy X/Twitter post (under 280 characters) about: '{topic}'. "
        f"Avoid generic hashtags or cliché intros. Output ONLY the post text."
    )
    response = generator_llm.invoke(prompt)

    return {
        "topic": topic,
        "post": response.content,
        "iteration": 1,
        "post_history": [response.content],
    }

# 4. NODE 2: EVALUATE (Grades current post and logs feedback_history)
def evaluate(state: PostState) -> dict:
    current_iter = state.get("iteration", 1)
    print(f"[Node 2 - evaluate]: Reviewing post (Iteration {current_iter}/{state.get('max_iteration', 3)})...")

    evaluator = get_structured_llm(TweetEvaluation, temperature=0.0)
    prompt = (
        f"You are a ruthless social media editor. Evaluate this X/Twitter post on '{state['topic']}':\n"
        f"- Must be under 280 characters.\n"
        f"- Must have a sharp hook, concrete observation, or clever humor (no generic fluff).\n"
        f"- Return JSON with keys 'evaluation' ('approved' or 'needs_improvement') and 'feedback'.\n\n"
        f"POST:\n{state['post']}"
    )
    result = evaluator.invoke(prompt)
    print(f"   -> Verdict: {result.evaluation}")
    print(f"   -> Feedback: {result.feedback}")

    return {
        "evaluation": result.evaluation,
        "feedback": result.feedback,
        "feedback_history": [result.feedback],
    }


#The optimize function takes the feedback from the evaluation and rewrites the post to improve it. It returns the updated post and increments the iteration count.

# 5. NODE 3: OPTIMIZE (Dedicated rewriter that loops back to 'evaluate')
def optimize(state: PostState) -> dict:
    next_iter = state.get("iteration", 1) + 1
    print(f"\n[Node 3 - optimize]: Improving post for Iteration {next_iter}...")

    prompt = (
        f"Rewrite and sharpen this X/Twitter post on '{state['topic']}' (strictly under 280 characters) "
        f"based on the editor's feedback.\n\n"
        f"CURRENT POST:\n{state['post']}\n\n"
        f"EDITOR FEEDBACK:\n{state['feedback']}\n\n"
        f"Output ONLY the improved post text."
    )
    response = optimizer_llm.invoke(prompt)

    return {
        "post": response.content,
        "iteration": next_iter,
        "post_history": [response.content],
    }


# 6. CONDITIONAL ROUTER (Matches the two dotted paths out of 'evaluate')
def route_evaluation(state: PostState) -> Literal["approved", "needs_improvement"]:
    if state["evaluation"] == "approved" or state.get("iteration", 1) >= state.get("max_iteration", 3):
        return "approved"
    return "needs_improvement"

# 7. WIRE & COMPILE GRAPH (Exact topology from your slide)
builder = StateGraph(PostState)

builder.add_node("generate", generate)
builder.add_node("evaluate", evaluate)
builder.add_node("optimize", optimize)

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")

builder.add_conditional_edges(
    "evaluate",
    route_evaluation,
    {
        "approved": END,
        "needs_improvement": "optimize",
    },
)

builder.add_edge("optimize", "evaluate")

post_optimizer_workflow = builder.compile()

# 8. RUN & INSPECT FULL REVISION HISTORY
if __name__ == "__main__":
    print(post_optimizer_workflow.get_graph().draw_ascii())

    initial_state: PostState = {
        "topic": "Why most AI wrappers fail in production without state management",
        "post": "",
        "evaluation": "needs_improvement",
        "feedback": "",
        "iteration": 0,
        "max_iteration": 3,
        "post_history": [],
        "feedback_history": [],
    }

    final_state = post_optimizer_workflow.invoke(initial_state)

    print("\n" + "=" * 60)
    print(f"FINAL VERDICT: {final_state['evaluation'].upper()} (Total Iterations: {final_state['iteration']})")
    print("=" * 60)
    print(f"FINAL POST:\n{final_state['post']}\n")

    print("--- POST EVOLUTION (post_history) ---")
    for idx, p in enumerate(final_state["post_history"], 1):
        print(f"v{idx}: {p}\n")
