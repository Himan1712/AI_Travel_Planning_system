import os
import operator
from typing import TypedDict, Annotated

import psycopg
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not found in .env file"
    )

# --------------------------------------------------
# LLM
# --------------------------------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)

# --------------------------------------------------
# State
# --------------------------------------------------

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int

# --------------------------------------------------
# Flight Agent
# --------------------------------------------------

def flight_agent(state: TravelState):

    query = state["user_query"]

    try:
        flight_data = search_flights(query)
    except Exception as e:
        flight_data = f"Flight search error: {str(e)}"

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight results fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

# --------------------------------------------------
# Hotel Agent
# --------------------------------------------------

def hotel_agent(state: TravelState):

    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = tavily_search(query)
    except Exception as e:
        hotel_results = f"Hotel search error: {str(e)}"

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

# --------------------------------------------------
# Itinerary Agent
# --------------------------------------------------

def itinerary_agent(state: TravelState):

    prompt = f"""
Create a travel itinerary.

User Query:
{state['user_query']}

Flight Results:
{state['flight_results']}

Hotel Results:
{state['hotel_results']}
"""

    response = llm.invoke([
        SystemMessage(
            content="You are an expert travel planner."
        ),
        HumanMessage(content=prompt)
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

# --------------------------------------------------
# Final Agent
# --------------------------------------------------

def final_agent(state: TravelState):

    final_prompt = f"""
Generate final travel response.

Flights:
{state['flight_results']}

Hotels:
{state['hotel_results']}

Itinerary:
{state['itinerary']}
"""

    response = llm.invoke([
        HumanMessage(content=final_prompt)
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

# --------------------------------------------------
# Build Graph
# --------------------------------------------------

graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)

# --------------------------------------------------
# PostgreSQL Checkpointer
# --------------------------------------------------

def create_checkpointer():

    conn = psycopg.connect(
        DATABASE_URL,
        autocommit=True
    )

    return PostgresSaver(conn)

# --------------------------------------------------
# Compile Graph
# --------------------------------------------------

checkpointer = create_checkpointer()

app = graph.compile(
    checkpointer=checkpointer
)

# --------------------------------------------------
# CLI Test
# --------------------------------------------------

if __name__ == "__main__":

    config = {
        "configurable": {
            "thread_id": "user_aarohi"
        }
    }

    user_input = input(
        "Enter travel request: "
    )

    result = app.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0,
        },
        config=config,
    )

    print("\nFINAL RESPONSE:\n")

    for msg in result["messages"]:
        print(msg.content)