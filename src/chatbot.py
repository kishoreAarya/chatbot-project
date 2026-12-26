from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

try:
    from src.llm_router import get_resilient_llm
except ModuleNotFoundError:
    from llm_router import get_resilient_llm

llm = get_resilient_llm(temperature=0.7)


# 1. STATE (add_messages reducer appends new messages instead of overwriting!)
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# 2. CHAT NODE
def chat_node(state: ChatState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# 3. WIRE & COMPILE GRAPH
builder = StateGraph(ChatState)
builder.add_node("chat_node", chat_node)
builder.add_edge(START, "chat_node")
builder.add_edge("chat_node", END)

chatbot = builder.compile()


# 4. INTERACTIVE TERMINAL LOOP (Notice what happens to memory across turns!)
if __name__ == "__main__":
    print("Simple LangGraph Chatbot started. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ("exit", "quit"):
            break

        # Notice: without a checkpointer, each invoke() starts fresh with ONLY the current message!
        result = chatbot.invoke({"messages": [HumanMessage(content=user_input)]})
        print(f"Bot: {result['messages'][-1].content}\n")
