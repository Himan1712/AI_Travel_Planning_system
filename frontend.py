import streamlit as st
from datetime import datetime
from langchain_core.messages import HumanMessage

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="AI Travel Booking System",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# Session State
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# Import LangGraph App
# --------------------------------------------------

try:
    from main import app

    APP_READY = True

except Exception as e:
    APP_READY = False
    IMPORT_ERROR = str(e)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("🌍 AI Travel Planner")

    if APP_READY:
        st.success("✅ Backend Connected")
    else:
        st.error("❌ Backend Failed")

    thread_id = st.text_input(
        "User ID",
        value="aarohi_user"
    )

    debug_mode = st.checkbox(
        "Debug Mode",
        value=False
    )

    st.markdown("---")

    st.subheader("Technology Stack")

    st.markdown("""
- LangGraph
- PostgreSQL
- Groq LLM
- Tavily Search
- Flight Search API
""")

    st.markdown("---")

    st.subheader("Recent Searches")

    if st.session_state.history:

        for item in reversed(
            st.session_state.history[-5:]
        ):
            st.caption(item["query"])

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("✈️ AI Travel Booking System")

st.markdown("""
Plan complete trips using a multi-agent workflow.

Agents:
1. Flight Agent
2. Hotel Agent
3. Itinerary Agent
4. Final Response Agent
""")

# --------------------------------------------------
# Backend Error
# --------------------------------------------------

if not APP_READY:

    st.error(
        "Failed to load backend application."
    )

    st.code(IMPORT_ERROR)

    st.stop()

# --------------------------------------------------
# User Input
# --------------------------------------------------

user_query = st.text_area(
    "Describe your travel request",
    placeholder="Plan a 7-day trip to Japan under ₹2 Lakhs including flights and hotels",
    height=120
)

generate = st.button(
    "🚀 Generate Travel Plan",
    use_container_width=True,
    type="primary"
)

# --------------------------------------------------
# Run Workflow
# --------------------------------------------------

if generate:

    if not user_query.strip():

        st.warning(
            "Please enter a travel request."
        )

    else:

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        collected = {
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "final_response": "",
            "llm_calls": 0
        }

        try:

            progress = st.progress(0)

            status_box = st.empty()

            step_count = 0

            for chunk in app.stream(
                {
                    "messages": [
                        HumanMessage(
                            content=user_query
                        )
                    ],
                    "user_query": user_query,
                    "flight_results": "",
                    "hotel_results": "",
                    "itinerary": "",
                    "llm_calls": 0,
                },
                config=config,
                stream_mode="updates"
            ):

                for node_name, state_update in chunk.items():

                    step_count += 1

                    progress.progress(
                        min(step_count * 25, 100)
                    )

                    status_box.info(
                        f"Running: {node_name}"
                    )

                    if node_name == "flight_agent":

                        collected["flight_results"] = (
                            state_update.get(
                                "flight_results",
                                ""
                            )
                        )

                    elif node_name == "hotel_agent":

                        collected["hotel_results"] = (
                            state_update.get(
                                "hotel_results",
                                ""
                            )
                        )

                    elif node_name == "itinerary_agent":

                        collected["itinerary"] = (
                            state_update.get(
                                "itinerary",
                                ""
                            )
                        )

                    elif node_name == "final_agent":

                        msgs = state_update.get(
                            "messages",
                            []
                        )

                        if msgs:

                            collected[
                                "final_response"
                            ] = msgs[-1].content

                    collected["llm_calls"] = (
                        state_update.get(
                            "llm_calls",
                            collected["llm_calls"]
                        )
                    )

            progress.progress(100)

            status_box.success(
                "Travel plan generated successfully"
            )

            st.session_state.history.append(
                {
                    "query": user_query,
                    "response": collected[
                        "final_response"
                    ]
                }
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Agents Executed",
                    "4"
                )

            with col2:
                st.metric(
                    "LLM Calls",
                    collected["llm_calls"]
                )

            st.markdown("---")

            st.subheader("✈️ Flight Results")

            st.write(
                collected["flight_results"]
                or "No flight data"
            )

            st.subheader("🏨 Hotel Results")

            st.write(
                collected["hotel_results"]
                or "No hotel data"
            )

            st.subheader("🗓️ Itinerary")

            st.write(
                collected["itinerary"]
                or "No itinerary generated"
            )

            st.subheader("🧠 Final Travel Plan")

            st.write(
                collected["final_response"]
                or "No response generated"
            )

            file_content = f"""
Travel Request:
{user_query}

Flight Results:
{collected['flight_results']}

Hotel Results:
{collected['hotel_results']}

Itinerary:
{collected['itinerary']}

Final Plan:
{collected['final_response']}
"""

            st.download_button(
                "⬇️ Download Plan",
                data=file_content,
                file_name=f"travel_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

            if debug_mode:

                st.markdown("---")
                st.subheader("Debug Information")

                st.json(
                    {
                        "thread_id": thread_id,
                        "llm_calls": collected["llm_calls"]
                    }
                )

        except Exception as e:

            st.error(
                f"Workflow failed: {str(e)}"
            )

            if debug_mode:
                st.exception(e)