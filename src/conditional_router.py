from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

try:
    from src.llm_router import get_resilient_llm, get_structured_llm
except ModuleNotFoundError:
    from llm_router import get_resilient_llm, get_structured_llm

llm = get_resilient_llm(temperature=0.0)

# 2. STRUCTURED OUTPUT FOR THE TRIAGE CLASSIFIER
class TicketClassification(BaseModel):
    category: Literal["billing", "technical", "general"] = Field(
        description="Route to 'billing' for payments/refunds, 'technical' for bugs/errors/login, or 'general' for everything else."
    )
    urgency: Literal["high", "normal", "low"] = Field(
        description="'high' if urgent/blocked, 'normal' for standard questions, 'low' for casual/general inquiries."
    )


# 3. SHARED STATE
class SupportState(TypedDict):
    customer_message: str
    category: str
    urgency: str
    assigned_team: str
    final_reply: str


# 4. NODE 1: CLASSIFIER (Reads customer message, decides category + urgency)
def classify_ticket(state: SupportState) -> dict:
    msg = state.get("customer_message") or "Hello, what are your pricing plans?"
    print(f"\n[Node 1 - Classifier]: Analyzing message -> '{msg}'")

    classifier = get_structured_llm(TicketClassification, temperature=0.0)
    result = classifier.invoke(
        f"Classify this customer support ticket into 'billing', 'technical', or 'general' and set urgency. "
        f"Return JSON with keys 'category' and 'urgency'.\n\nTicket: {msg}"
    )
    print(f"   -> Classified as: category='{result.category}', urgency='{result.urgency}'")
    return {
        "customer_message": msg,
        "category": result.category,
        "urgency": result.urgency,
    }


# 5. THREE SPECIALIST NODES (Only ONE of these three will execute per run!)
def billing_agent(state: SupportState) -> dict:
    print("[Specialist Node A - Billing Agent]: Handling refund/invoice issue...")
    reply = llm.invoke(
        f"You are a senior Billing Specialist. Write a reassuring 2-sentence reply to this {state['urgency']}-urgency "
        f"billing ticket:\n{state['customer_message']}"
    )
    return {"assigned_team": "Billing & Refunds", "final_reply": reply.content}


def tech_support_agent(state: SupportState) -> dict:
    print("[Specialist Node B - Tech Support Agent]: Troubleshooting technical issue...")
    reply = llm.invoke(
        f"You are a Tier-2 Technical Support Engineer. Write a clear 2-sentence troubleshooting reply to:\n"
        f"{state['customer_message']}"
    )
    return {"assigned_team": "Technical Engineering", "final_reply": reply.content}


def general_agent(state: SupportState) -> dict:
    print("[Specialist Node C - General Concierge]: Answering general inquiry...")
    reply = llm.invoke(
        f"You are a friendly Customer Success Concierge. Write a crisp 2-sentence reply to:\n"
        f"{state['customer_message']}"
    )
    return {"assigned_team": "General Concierge", "final_reply": reply.content}


# 6. CONDITIONAL ROUTING FUNCTION (The Traffic Switch — NOT a node!)
# Returns the exact string name of the next node to activate.
def route_ticket(state: SupportState) -> Literal["billing_agent", "tech_support_agent", "general_agent"]:
    cat = state["category"]
    if cat == "billing":
        return "billing_agent"
    elif cat == "technical":
        return "tech_support_agent"
    return "general_agent"


# 7. WIRE & COMPILE CONDITIONAL GRAPH
builder = StateGraph(SupportState)

builder.add_node("classify_ticket", classify_ticket)
builder.add_node("billing_agent", billing_agent)
builder.add_node("tech_support_agent", tech_support_agent)
builder.add_node("general_agent", general_agent)

builder.add_edge(START, "classify_ticket")

# CONDITIONAL EDGE: After 'classify_ticket', call 'route_ticket' to pick ONE branch!
builder.add_conditional_edges(
    "classify_ticket",
    route_ticket,
    {
        "billing_agent": "billing_agent",
        "tech_support_agent": "tech_support_agent",
        "general_agent": "general_agent",
    },
)

builder.add_edge("billing_agent", END)
builder.add_edge("tech_support_agent", END)
builder.add_edge("general_agent", END)

conditional_workflow = builder.compile()


# 8. TEST ALL 3 CONDITIONAL ROUTES
if __name__ == "__main__":
    print(conditional_workflow.get_graph().draw_ascii())

    test_tickets = [
        "I was double-charged $99 on my credit card this morning! Please refund one.",
        "My API webhook keeps returning a 502 Bad Gateway error when I trigger POST /sync.",
        "can you guide me register",
    ]

    for ticket in test_tickets:
        out = conditional_workflow.invoke({"customer_message": ticket})
        print(f"   Routed To: {out['assigned_team']} (Urgency: {out['urgency']})")
        print(f"   Reply: {out['final_reply']}\n" + "-" * 60)