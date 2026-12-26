import operator
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# 1. FREE OPENROUTER LLM (Non-reasoning mode so JSON never truncates)
llm = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    temperature=0.0,
    max_tokens=1500,
    extra_body={"reasoning": {"effort": "none"}},
)


# 2. STRUCTURED OUTPUT FOR EACH SPECIALIST JUDGE
class CriterionScore(BaseModel):
    score: int = Field(description="Score from 1 to 10 for this specific criterion.")
    comment: str = Field(description="One crisp sentence explaining the score.")


# 3. SHARED STATE WITH REDUCERS (Critical for Parallel Branches!)
class EssayState(TypedDict):
    essay: str
    # operator.add tells LangGraph: APPEND lists from parallel nodes instead of overwriting!
    individual_scores: Annotated[list[int], operator.add]
    feedback_notes: Annotated[list[str], operator.add]
    average_score: float
    final_verdict: str


# 4. THREE PARALLEL WORKER NODES (All 3 run simultaneously in Super-Step 1)
def eval_clarity(state: EssayState) -> dict:
    print("[Parallel Node 1 - Clarity]: Evaluating structure & flow...")
    judge = llm.with_structured_output(CriterionScore, method="json_mode")
    res = judge.invoke(
        f"Grade ONLY 'Clarity of Thought' (1-10) for this essay. Return JSON with 'score' and 'comment'.\n\n{state['essay']}"
    )
    return {
        "individual_scores": [res.score],
        "feedback_notes": [f"Clarity ({res.score}/10): {res.comment}"],
    }


def eval_depth(state: EssayState) -> dict:
    print("[Parallel Node 2 - Depth]: Evaluating concrete examples & insight...")
    judge = llm.with_structured_output(CriterionScore, method="json_mode")
    res = judge.invoke(
        f"Grade ONLY 'Depth of Analysis & Examples' (1-10) for this essay. Return JSON with 'score' and 'comment'.\n\n{state['essay']}"
    )
    return {
        "individual_scores": [res.score],
        "feedback_notes": [f"Depth ({res.score}/10): {res.comment}"],
    }


def eval_language(state: EssayState) -> dict:
    print("[Parallel Node 3 - Language]: Evaluating punchiness & grammar...")
    judge = llm.with_structured_output(CriterionScore, method="json_mode")
    res = judge.invoke(
        f"Grade ONLY 'Language & Engagement' (1-10) for this essay. Return JSON with 'score' and 'comment'.\n\n{state['essay']}"
    )
    return {
        "individual_scores": [res.score],
        "feedback_notes": [f"Language ({res.score}/10): {res.comment}"],
    }


# 5. FAN-IN AGGREGATOR NODE (Waits until ALL 3 parallel nodes finish!)
def final_evaluation(state: EssayState) -> dict:
    print("[Fan-In Node - Final Evaluation]: Combining all 3 parallel scores...")
    scores = state["individual_scores"]
    avg = round(sum(scores) / len(scores), 2)
    verdict = "APPROVED FOR CLIENT DELIVERY" if avg >= 8.0 else "NEEDS REVISION"
    return {
        "average_score": avg,
        "final_verdict": verdict,
    }


# 6. WIRE THE PARALLEL DIAMOND GRAPH
builder = StateGraph(EssayState)

builder.add_node("eval_clarity", eval_clarity)
builder.add_node("eval_depth", eval_depth)
builder.add_node("eval_language", eval_language)
builder.add_node("final_evaluation", final_evaluation)

# FAN-OUT: Connect START to ALL 3 judges at the exact same time!
builder.add_edge(START, "eval_clarity")
builder.add_edge(START, "eval_depth")
builder.add_edge(START, "eval_language")

# FAN-IN: Connect ALL 3 judges into 'final_evaluation'
builder.add_edge("eval_clarity", "final_evaluation")
builder.add_edge("eval_depth", "final_evaluation")
builder.add_edge("eval_language", "final_evaluation")

builder.add_edge("final_evaluation", END)

workflow = builder.compile()


# 7. RUN & INSPECT THE PARALLEL DIAMOND
if __name__ == "__main__":
    print(workflow.get_graph().draw_ascii())

    sample_essay = (
        "In 2026, B2B e-commerce brands lose up to 35% of inbound leads because static chatbots "
        "stall on complex order modifications. By deploying stateful AI agents integrated directly "
        "with Shopify and Stripe APIs, mid-market stores resolve 72% of support tickets autonomously "
        "within 90 seconds—cutting support payroll by $8,500/month while lifting repeat conversions."
    )

    result = workflow.invoke({
        "essay": sample_essay,
        "individual_scores": [],
        "feedback_notes": [],
        "average_score": 0.0,
        "final_verdict": "",
    })

    print("\n=== PARALLEL JUDGE BREAKDOWN ===")
    for note in result["feedback_notes"]:
        print("•", note)

    print(f"\nScores Merged via Reducer: {result['individual_scores']}")
    print(f"Average Score: {result['average_score']}/10 -> {result['final_verdict']}")