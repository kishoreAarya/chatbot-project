from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from IPython.display import Image, display

# STEP 1: THE STICKY NOTE (State)
# Every robot (node) reads from and writes to this shared dictionary.

class TempState(TypedDict):
    temp_celsius: float
    temp_fahrenheit: float
    weather_condition:str

# STEP 2: ROBOT 1 (Node 1) - Converts Celsius to Fahrenheit
def convert_temp(state: TempState) -> dict:
    celsius = state["temp_celsius"]
    fahrenheit = round((celsius * 9 / 5) + 32, 2)
    print(f"[Robot 1 - convert_temp]: {celsius}°C -> {fahrenheit}°F")
    # Return ONLY the key this robot updated
    return {"temp_fahrenheit": fahrenheit}

# STEP 3: ROBOT 2 (Node 2) - Labels the weather using Fahrenheit
def label_weather(state: TempState) -> dict:
    f = state["temp_fahrenheit"]

    if f < 50:
        status = "Cold"
    elif f < 77:
        status = "Mild"
    elif f < 95:
        status = "Hot"
    else:
        status = "Extreme Heat"

    print(f"[Robot 2 - label_weather]: {f}°F -> '{status}'")
    return {"weather_status": status}

# STEP 4: WIRE THE ASSEMBLY LINE (Graph + Nodes + Edges)
builder = StateGraph(TempState)

# Register both robots as nodes
builder.add_node("convert_temp", convert_temp)
builder.add_node("label_weather", label_weather)

# Connect them in a straight line: START -> convert_temp -> label_weather -> END
builder.add_edge(START, "convert_temp")
builder.add_edge("convert_temp", "label_weather")
builder.add_edge("label_weather", END)

# Compile checks that all arrows are valid and locks in the graph
workflow = builder.compile()

# STEP 5: RUN THE WORKFLOW
if __name__ == "__main__":
    # Bonus: Print an ASCII diagram of your graph right in the Mac terminal!
    print("--- Graph Blueprint ---")
    print(workflow.get_graph().draw_ascii())
    #Image(workflow.get_graph().draw_mermaid_png())

    # Give the initial sticky note and run!
    initial_state = {
        "temp_celsius": -55.5,
        "temp_fahrenheit": 0.0,
        "weather_status": "",
    }
    final_state = workflow.invoke(initial_state)

    print("\n--- Final Sticky Note (State) ---")
    print(final_state)


""" COMPILE():
Your guess was very close! While builder is just an editable blueprint on paper where you add nodes and arrows, .compile() does two things:

Validates the wiring: Checks for mistakes like a node with no incoming arrow (dead/unreachable node) or a missing START/END path.

Turns it into an executable app (workflow): Until you call .compile(), you cannot call .invoke(). Calling builder.compile() gives you the live workflow object ready to run. """