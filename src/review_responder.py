from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

try:
    from src.llm_router import get_resilient_llm, get_structured_llm
except ModuleNotFoundError:
    from llm_router import get_resilient_llm, get_structured_llm

llm = get_resilient_llm(temperature=0.0)


# 1. STRUCTURED SCHEMAS (For Sentiment & Negative Diagnosis)
class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Classify the customer review as 'positive' or 'negative'."
    )


class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(
        description="Primary category of the customer's complaint."
    )
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(
        description="Emotional tone of the user."
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="Urgency level based on business/user impact."
    )


# 2. SHARED STATE (Exact schema from your slide)
class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str


# 3. NODES
def find_sentiment(state: ReviewState) -> dict:
    review = state.get("review") or "Great product, super smooth experience!"
    print(f"\n[Node 1 - find_sentiment]: Analyzing review -> '{review}'")
    classifier = get_structured_llm(SentimentSchema, temperature=0.0)
    res = classifier.invoke(
        f"Determine whether this customer review is 'positive' or 'negative'. "
        f"Return JSON with key 'sentiment'.\n\nReview: {review}"
    )
    print(f"   -> Sentiment detected: {res.sentiment}")
    return {"review": review, "sentiment": res.sentiment}


def positive_response(state: ReviewState) -> dict:
    print("[Node 2A - positive_response]: Writing warm thank-you response...")
    res = llm.invoke(
        f"Write a warm, appreciative 2-sentence thank-you reply to this positive customer review "
        f"and invite them to share feedback or refer a friend:\n\n{state['review']}"
    )
    return {"response": res.content}


def run_diagnosis(state: ReviewState) -> dict:
    print("[Node 2B - run_diagnosis]: Diagnosing root cause, tone, and urgency...")
    diagnoser = get_structured_llm(DiagnosisSchema, temperature=0.0)
    res = diagnoser.invoke(
        f"Analyze this negative customer review and return JSON with keys "
        f"'issue_type' ('UX'|'Performance'|'Bug'|'Support'|'Other'), "
        f"'tone' ('angry'|'frustrated'|'disappointed'|'calm'), and "
        f"'urgency' ('low'|'medium'|'high').\n\nReview: {state['review']}"
    )
    diagnosis_dict = res.model_dump()
    print(f"   -> Diagnosis: {diagnosis_dict}")
    return {"diagnosis": diagnosis_dict}


def negative_response(state: ReviewState) -> dict:
    print("[Node 3B - negative_response]: Writing empathetic recovery response using diagnosis...")
    d = state["diagnosis"]
    res = llm.invoke(
        f"You are a senior Customer Experience Lead. Write an empathetic, concrete 3-sentence resolution "
        f"reply to a {d['tone']} customer experiencing a {d['issue_type']} issue (urgency: {d['urgency']}).\n\n"
        f"Customer Review: {state['review']}"
    )
    return {"response": res.content}


# 4. CONDITIONAL ROUTER (Matches the dotted arrows in your diagram)
def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    if state["sentiment"] == "positive":
        return "positive_response"
    return "run_diagnosis"


# 5. WIRE & COMPILE GRAPH
builder = StateGraph(ReviewState)

builder.add_node("find_sentiment", find_sentiment)
builder.add_node("positive_response", positive_response)
builder.add_node("run_diagnosis", run_diagnosis)
builder.add_node("negative_response", negative_response)

builder.add_edge(START, "find_sentiment")

builder.add_conditional_edges(
    "find_sentiment",
    check_sentiment,
    {
        "positive_response": "positive_response",
        "run_diagnosis": "run_diagnosis",
    },
)

builder.add_edge("positive_response", END)
builder.add_edge("run_diagnosis", "negative_response")
builder.add_edge("negative_response", END)

review_workflow = builder.compile()


# 6. TEST BOTH POSITIVE & NEGATIVE PATHS
if __name__ == "__main__":
    print(review_workflow.get_graph().draw_ascii())

    sample_reviews = [
        "Love the new dashboard! Everything loads instantly and saved our team 4 hours this week.",
        "The app crashes every time I try to export a PDF report, and support hasn't replied in 3 days. Totally unusable!",
    ]

    for rev in sample_reviews:
        out = review_workflow.invoke({"review": rev})
        print(f"   Sentiment: {out['sentiment']}")
        if out.get("diagnosis"):
            print(f"   Diagnosis Dict: {out['diagnosis']}")
        print(f"   Final Response: {out['response']}\n" + "-" * 60)