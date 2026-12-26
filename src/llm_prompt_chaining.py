import os
from typing import Literal, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# 1. DUAL FREE LLMs VIA OPENROUTER (Writer vs. Independent Judge)
writer_llm = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    temperature=0.7,
    max_tokens=2000,
    extra_body={"reasoning": {"effort": "none"}},
)

judge_llm = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    temperature=0.0,
    max_tokens=2000,
    extra_body={"reasoning": {"effort": "none"}},
)


# 2. STRUCTURED OUTPUT SCHEMA FOR RUBRIC JUDGE
class BlogEvaluation(BaseModel):
    score: int = Field(description="Total rubric score out of 10 (sum of the 3 criteria).")
    feedback: str = Field(description="Point-by-point breakdown and 1 concrete fix.")


# 3. SHARED STATE
class BlogState(TypedDict):
    title: str
    outline: str
    content: str
    score: int
    feedback: str
    publish_status: str


# 4. NODES
def create_outline(state: BlogState) -> dict:
    title = state.get("title") or "Why Small Businesses Are Replacing Chatbots with AI Agents in 2026"
    print(f"[Node 1 - create_outline]: Generating outline for '{title}'...")
    response = writer_llm.invoke(
        f"Create a crisp, 4-bullet B2B blog outline for: '{title}'. Focus on ROI and real workflows."
    )
    return {"title": title, "outline": response.content}


def write_blog(state: BlogState) -> dict:
    print("[Node 2 - write_blog]: Writing full B2B blog with H2 headings...")
    prompt = (
        f"Write an authoritative, full-length B2B blog post titled '{state['title']}'.\n"
        f"Use clear ## H2 subheadings for EVERY bullet in this outline, include concrete examples/numbers, "
        f"and avoid short LinkedIn-style summaries:\n{state['outline']}"
    )
    response = writer_llm.invoke(prompt)
    return {"content": response.content}


def evaluate_blog(state: BlogState) -> dict:
    print("[Node 3 - evaluate_blog]: Independent Judge LLM grading on 10-point rubric...")
    structured_judge = judge_llm.with_structured_output(BlogEvaluation, method ="json_mode")

    prompt = (
        f"Grade this B2B blog post strictly out of 10 using ONLY this rubric:\n"
        f"- Hook & B2B Pain Point Clarity: 0 to 3 points\n"
        f"- Deep Coverage of All 4 Outline Points with Concrete Examples/ROI: 0 to 4 points\n"
        f"- Structural Signposting (Clear H2 Headings & Actionable Takeaway): 0 to 3 points\n\n"
        f"Return ONLY valid JSON with keys 'score' (int 1-10) and 'feedback' (concise string).\n\n"
        f"Title: {state['title']}\nOutline:\n{state['outline']}\n\nDraft:\n{state['content']}"
    )
    result = structured_judge.invoke(prompt)
    return {"score": result.score, "feedback": result.feedback}


def publish_blog(state: BlogState) -> dict:
    print(f"[Node 4A - publish_blog]: Score {state['score']}/10 (>= 9) -> APPROVED FOR PUBLISH!")
    return {"publish_status": "PUBLISHED"}


def reject_blog(state: BlogState) -> dict:
    print(f"[Node 4B - reject_blog]: Score {state['score']}/10 (< 9) -> REJECTED (Needs Revision)")
    return {"publish_status": "REJECTED"}


# 5. CONDITIONAL EDGE ROUTER (Inspects State['score'] to pick next node)
def route_by_score(state: BlogState) -> Literal["publish_blog", "reject_blog"]:
    if state["score"] >= 9:
        return "publish_blog"
    return "reject_blog"


# 6. WIRE & COMPILE GRAPH WITH CONDITIONAL BRANCHING
builder = StateGraph(BlogState)
builder.add_node("create_outline", create_outline)
builder.add_node("write_blog", write_blog)
builder.add_node("evaluate_blog", evaluate_blog)
builder.add_node("publish_blog", publish_blog)
builder.add_node("reject_blog", reject_blog)

builder.add_edge(START, "create_outline")
builder.add_edge("create_outline", "write_blog")
builder.add_edge("write_blog", "evaluate_blog")

# Conditional branch after evaluation!
builder.add_conditional_edges("evaluate_blog", route_by_score)

builder.add_edge("publish_blog", END)
builder.add_edge("reject_blog", END)

workflow = builder.compile()


# 7. RUN & VERIFY
if __name__ == "__main__":
    print(workflow.get_graph().draw_ascii())

    final_state = workflow.invoke({
        "title": "Why Small Businesses Are Replacing Chatbots with AI Agents in 2026",
        "outline": "",
        "content": "",
        "score": 0,
        "feedback": "",
        "publish_status": "",
    })

    print(f"\nFinal Decision: {final_state['publish_status']} (Score: {final_state['score']}/10)")
    print(f"Judge Feedback: {final_state['feedback']}")