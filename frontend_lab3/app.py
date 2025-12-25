import streamlit as st
import httpx
import time

# ----------------------------------
# Page config
# ----------------------------------
st.set_page_config(page_title="🎮 GameWise Assistant", layout="wide")
st.title("🎮 GameWise: Your Personal Game Recommender")

# ----------------------------------
# Session state
# ----------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = "lab3_session"

# ----------------------------------
# Debug mode
# ----------------------------------
debug_mode = st.sidebar.checkbox(
    "🐞 Debug Mode",
    help="Show internal agent reasoning and actions (for lab report)"
)
st.sidebar.divider()
st.sidebar.caption("✅ Agent-based LLM • Two-channel query • Lab 3")

# ----------------------------------
# Chat history
# ----------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if debug_mode and message["role"] == "assistant" and "steps" in message:
            with st.expander("🔍 Agent Reasoning Steps"):
                st.json(message["steps"])
        st.markdown(message["content"])

# ----------------------------------
# Chat input
# ----------------------------------
if prompt := st.chat_input("Describe your ideal gaming experience..."):
    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        thinking = st.empty()
        response_box = st.empty()

        try:
            if debug_mode:
                thinking.markdown("🧠 **Agent is reasoning...**")
                time.sleep(0.6)
                thinking.markdown("🛠️ **Deciding next action...**")
                time.sleep(0.6)

            response = httpx.post(
                "http://backend_lab3:8000/chat",
                json={
                    "user_message": prompt,
                    "session_id": st.session_state.session_id
                },
                timeout=180.0
            )

            thinking.empty()

            if response.status_code != 200:
                error = response.json().get("detail", "Backend error")
                response_box.error(error)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ {error}"
                })
                st.stop()

            data = response.json()

            # ----------------------------------
            # CASE 1: Agent asks a question
            # ----------------------------------
            if "response" in data and "recommendations" not in data:
                response_box.markdown(data["response"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["response"]
                })

            # ----------------------------------
            # CASE 2: RAG recommendations
            # ----------------------------------
            elif "recommendations" in data:
                response_box.markdown(data["explanation"])

                st.subheader("🎮 Recommended Games")

                for game in data["recommendations"]:
                    with st.expander(
                        f"🔹 {game['name']} (Match: {game['similarity']:.0%})"
                    ):
                        st.markdown(f"**Why it fits:** {game['reason']}")
                        if "genre" in game:
                            st.markdown(f"**Genre:** {game['genre']}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["explanation"],
                    "steps": data.get("agent_steps")
                })

            else:
                response_box.error("⚠️ Unexpected response format")

        except Exception as e:
            response_box.error(str(e))
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ {str(e)}"
            })

# ----------------------------------
# Initial assistant message
# ----------------------------------
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "👋 Hi! I'm **GameWise**, your personal game recommender.\n\n"
            "To get started: **what kind of games do you usually enjoy?** "
            "(genres, mood, examples — anything helps!)"
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": (
            "👋 Hi! I'm **GameWise**, your personal game recommender.\n\n"
            "To get started: **what kind of games do you usually enjoy?** "
            "(genres, mood, examples — anything helps!)"
        )
    })
