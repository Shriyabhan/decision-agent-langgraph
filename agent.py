from typing import Dict, TypedDict, List, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import os

# --------------------------------------------------
# ENV + LLM SETUP
# --------------------------------------------------
load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

# --------------------------------------------------
# STATE
# --------------------------------------------------
class DecisionState(TypedDict):
    messages: List[BaseMessage]
    workflow_params: Dict[str, Any]

    needs_user_input: bool
    input_request: str
    pending_workflow_step: Optional[str]

    is_complete: bool

# --------------------------------------------------
# TOOL: CONTEXTUAL MESSAGE GENERATOR
# --------------------------------------------------
def generate_contextual_message(context: str) -> str:
    prompt = f"""
You are a polite and helpful assistant.

CONTEXT:
{context}

TASK:
- Generate ONE short, friendly message for the user
- Do NOT include technical language
- Return only the message text
"""
    return llm.invoke([HumanMessage(content=prompt)]).content.strip()

# --------------------------------------------------
# TOOL: KNOWLEDGE LOOKUP (DETERMINISTIC)
# --------------------------------------------------
def knowledge_lookup_tool(category: str) -> Dict[str, Any]:
    data = {
        "BILLING": "Refunds usually take 5–7 business days.",
        "TECHNICAL": "Issues are often caused by software bugs or outdated OS.",
        "GENERAL": "General questions use official documentation.",
    }
    return {"success": True, "reference": data.get(category, "")}

# --------------------------------------------------
# CHAT NODE (PURE GATEWAY)
# --------------------------------------------------
def chat_node(state: DecisionState) -> DecisionState:
    return state

# --------------------------------------------------
# VALIDATION NODE
# --------------------------------------------------
def validation_node(state: DecisionState) -> DecisionState:
    user_input = state["workflow_params"].get("user_request")

    if not user_input or len(user_input.strip()) < 3:
        retry = generate_contextual_message(
            "The user's message is unclear or too short. Ask them to explain the issue."
        )
        state["messages"].append(AIMessage(content=retry))
        return {
            **state,
            "needs_user_input": True,
            "input_request": retry,
            "pending_workflow_step": "validation_node",
        }

    state["messages"].append(AIMessage(content="✓ Issue understood."))
    return {
        **state,
        "pending_workflow_step": None,
    }

# --------------------------------------------------
# DECISION NODE
# --------------------------------------------------
def decision_node(state: DecisionState) -> DecisionState:
    text = state["workflow_params"]["user_request"].lower()

    if any(k in text for k in ["refund", "payment", "charged"]):
        category = "BILLING"
    elif any(k in text for k in ["error", "bug", "not working", "crash"]):
        category = "TECHNICAL"
    else:
        category = "GENERAL"

    state["workflow_params"]["category"] = category
    state["messages"].append(
        AIMessage(content=f"✓ Issue categorized as {category}.")
    )
    return state

# --------------------------------------------------
# HANDLER NODE (AGENT)
# --------------------------------------------------
def handler_node(state: DecisionState) -> DecisionState:
    category = state["workflow_params"]["category"]
    user_request = state["workflow_params"]["user_request"]

    ref = knowledge_lookup_tool(category)["reference"]

    response = llm.invoke(
        [HumanMessage(content=f"""
You are a support agent.

CATEGORY: {category}
REFERENCE:
{ref}

USER ISSUE:
"{user_request}"

TASK:
- Acknowledge the issue
- Explain the likely cause
- Suggest next steps
""")]
    )

    state["workflow_params"]["final_answer"] = response.content
    return state

# --------------------------------------------------
# RESULT NODE (FINAL OUTPUT ONLY)
# --------------------------------------------------
def result_node(state: DecisionState) -> DecisionState:
    state["messages"].append(
        AIMessage(content=state["workflow_params"]["final_answer"])
    )
    return {
        **state,
        "is_complete": True,
    }

# --------------------------------------------------
# ROUTERS (NO RECURSION)
# --------------------------------------------------
def route_from_chat(state: DecisionState):
    return "validation_node"

def route_from_validation(state: DecisionState):
    if state["needs_user_input"]:
        return END
    return "decision_node"

def route_from_decision(state: DecisionState):
    return "handler_node"

def route_from_handler(state: DecisionState):
    return "result_node"

# --------------------------------------------------
# BUILD GRAPH
# --------------------------------------------------
graph = StateGraph(DecisionState)

graph.add_node("chat_node", chat_node)
graph.add_node("validation_node", validation_node)
graph.add_node("decision_node", decision_node)
graph.add_node("handler_node", handler_node)
graph.add_node("result_node", result_node)

graph.set_entry_point("chat_node")

graph.add_conditional_edges("chat_node", route_from_chat)
graph.add_conditional_edges("validation_node", route_from_validation)
graph.add_edge("decision_node", "handler_node")
graph.add_edge("handler_node", "result_node")
graph.add_edge("result_node", END)

agent = graph.compile()

# --------------------------------------------------
# RUNNER (ALL I/O HERE)
# --------------------------------------------------
if __name__ == "__main__":
    state: DecisionState = {
        "messages": [],
        "workflow_params": {},
        "needs_user_input": True,
        "input_request": generate_contextual_message(
            "Start the conversation politely and ask how you can help."
        ),
        "pending_workflow_step": None,
        "is_complete": False,
    }

    while True:
        if state["needs_user_input"]:
            print(f"\n[Assistant]: {state['input_request']}")
            user_text = input("[User]: ")
            state["messages"].append(HumanMessage(content=user_text))
            state["workflow_params"]["user_request"] = user_text
            state["needs_user_input"] = False

        state = agent.invoke(state)

        if state["is_complete"]:
            break

    print("\n" + "=" * 50)
    print("FINAL CONVERSATION")
    print("=" * 50)

    for msg in state["messages"]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        print(f"\n[{role}]: {msg.content}")
