import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

try:
    from src.llm_router import get_resilient_llm, get_structured_llm
except ModuleNotFoundError:
    from llm_router import get_resilient_llm, get_structured_llm

writer_llm = get_resilient_llm(temperature=0.7)

# 1. STRUCTURED OUTPUT FOR THE CRITIC
class PostCritique(BaseModel):
    score: int = Field(description="Score from 1 to 10 based on hook, concrete ROI numbers, and clarity.")
    approved: bool = Field(description="True ONLY if score >= 9 and there are zero vague buzzwords.")
    feedback: str = Field(description="Specific, actionable critique explaining what to fix in the next draft.")

# 2. SHARED STATE (Tracks iteration count + revision history via operator.add)
class IterativeState(TypedDict):
    topic: str
    draft: str
    score: int
    approved: bool
    feedback: str
    iteration: int
    max_iterations: int
    history: Annotated[list[str], operator.add]


# 3. NODE 1: GENERATOR / REWRITER
def generate_post(state: IterativeState) -> dict:
    current_iter = state.get("iteration", 0) + 1
    topic = state.get("topic") or "How AI Agents Save E-Commerce Stores $8,000/Month"
    feedback = state.get("feedback", "")

    if current_iter == 1:
        print(f"\n[Iteration {current_iter} - Writer]: Drafting initial post on '{topic}'...")
        prompt = (
            f"Write a short, punchy LinkedIn post (under 120 words) about: '{topic}'. "
            f"Target B2B founders."
        )
    else:
        print(f"\n[Iteration {current_iter} - Writer]: Rewriting draft using Critic feedback...")
        prompt = (
            f"Rewrite and improve this LinkedIn post on '{topic}' (under 120 words).\n\n"
            f"PREVIOUS DRAFT:\n{state['draft']}\n\n"
            f"CRITIC FEEDBACK TO FIX:\n{feedback}\n\n"
            f"Apply every single fix cleanly."
        )

    response = writer_llm.invoke(prompt)
    return {
        "topic": topic,
        "draft": response.content,
        "iteration": current_iter,
        "history": [f"--- Draft v{current_iter} ---\n{response.content}"],
    }        


# 4. NODE 2: STRICT RUBRIC CRITIC
def evaluate_post(state: IterativeState) -> dict:
    print(f"[Iteration {state['iteration']} - Critic]: Grading Draft v{state['iteration']}...")
    critic = get_structured_llm(PostCritique, temperature=0.0)

    prompt = (
        f"You are a ruthless B2B content editor. Grade this LinkedIn post out of 10:\n"
        f"1. Must open with a contrarian or data-backed 1-line hook (no 'In today's fast-paced world' fluff).\n"
        f"2. Must include at least two concrete metrics (e.g., hours saved, % conversion lift, $ saved).\n"
        f"3. Must end with a clear, low-friction call to action.\n\n"
        f"Set 'approved' to true ONLY if score >= 9. Return JSON with 'score', 'approved', and 'feedback'.\n\n"
        f"DRAFT:\n{state['draft']}"
    )
    result = critic.invoke(prompt)
    print(f"   -> Score: {result.score}/10 | Approved: {result.approved}")
    print(f"   -> Critique: {result.feedback}")

    return {
        "score": result.score,
        "approved": result.approved,
        "feedback": result.feedback,
    }    

# 5. CONDITIONAL LOOP ROUTER (Decides whether to loop back or exit!)
def route_iteration(state: IterativeState) -> Literal["generate_post", "__end__"]:
    if state.get("approved"):
        print("\n[Router]: Quality threshold met (>= 9/10)! Exiting loop -> END.")
        return "__end__"
    if state.get("iteration", 1) >= state.get("max_iterations", 3):
        print(f"\n[Router]: Reached max_iterations ({state.get('max_iterations', 3)}). Exiting loop -> END.")
        return "__end__"

    print("\n[Router]: Score below 9 -> Looping BACK to 'generate_post' for self-healing rewrite!")
    return "generate_post"

# 6. WIRE & COMPILE THE CYCLIC GRAPH
builder = StateGraph(IterativeState)

builder.add_node("generate_post", generate_post)
builder.add_node("evaluate_post", evaluate_post)

builder.add_edge(START, "generate_post")
builder.add_edge("generate_post", "evaluate_post")  

# BACKWARD CYCLE: evaluate_post can jump back to generate_post OR exit to END!
builder.add_conditional_edges(
    "evaluate_post",
    route_iteration,
    {
        "generate_post": "generate_post",
        "__end__": END,
    },
)

iterative_workflow = builder.compile()

# 7. RUN & WATCH THE SELF-HEALING LOOP
if __name__ == "__main__":
    print(iterative_workflow.get_graph().draw_ascii())

    final_state = iterative_workflow.invoke({
        "topic": "Why Shopify Brands Are Replacing Static Chatbots with LangGraph Agents in 2026",
        "draft": "",
        "score": 0,
        "approved": False,
        "feedback": "",
        "iteration": 0,
        "max_iterations": 3,
        "history": [],
    })

    print("\n" + "=" * 60)
    print(f"FINAL RESULT AFTER {final_state['iteration']} ITERATION(S) | SCORE: {final_state['score']}/10")
    print("=" * 60)
    print(final_state["draft"])