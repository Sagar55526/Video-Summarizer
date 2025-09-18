import streamlit as st
from phi.agent import Agent
from phi.model.google import Gemini
from phi.tools.duckduckgo import DuckDuckGo
from google.generativeai import upload_file, get_file, GenerativeModel
import google.generativeai as genai
import time
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if API_KEY is None:
    raise ValueError("GOOGLE_API_KEY is not set in the environment variables.")
else:
    genai.configure(api_key=API_KEY)

st.set_page_config(
    page_title="Multimodal AI Agent - Video Summarizer",
    page_icon="🤖",
    layout="wide",
)

st.title("Multimodal AI Agent - Video Summarizer")
st.header("Powered by Gemini 2.0 Flash Exp")


@st.cache_resource
def initialize_agent():
    return Agent(
        name="Video Summarizer Agent",
        model=Gemini(id="gemini-2.0-flash-exp"),
        tools=[DuckDuckGo()],
        markdown=True,
    )


multimodal_agent = initialize_agent()

video_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi"],
    help="Upload a video file for summarization.",
)


def generate_transcript(video_path: str):
    model = GenerativeModel("gemini-2.0-flash-exp")
    uploaded_video = upload_file(video_path)

    try:
        while uploaded_video.state.name == "PROCESSING":
            time.sleep(1)
            uploaded_video = get_file(uploaded_video.name)

        prompt = """
        You are a transcript extraction engine.
        Transcribe this video fully into plain text.
        Do not include timestamps, just return the raw transcript.
        """

        response = model.generate_content([prompt, uploaded_video])
        return response.text
    finally:
        try:
            genai.delete_file(uploaded_video.name)
        except Exception:
            pass


if video_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
        temp_video.write(video_file.read())
        video_path = temp_video.name

    # --- Two-column layout (left = transcript & queries, right = video) ---
    col1, col2 = st.columns([2, 1])

    with col2:
        st.video(video_path, format="video/mp4", start_time=0)

    with col1:
        if st.button("📝 Generate Transcript"):
            with st.spinner("Extracting transcript..."):
                try:
                    transcript_text = generate_transcript(video_path)
                    st.session_state["transcript_text"] = transcript_text

                    st.subheader("📑 Transcript")
                    st.text_area("Full Transcript", transcript_text, height=300)

                except Exception as e:
                    st.error(f"Transcript extraction failed: {e}")

        if "transcript_text" in st.session_state:
            st.subheader("🔎 Search Transcript")
            query = st.text_input("Enter keyword to search:")
            if query:
                matches = [
                    line
                    for line in st.session_state["transcript_text"].split(". ")
                    if query.lower() in line.lower()
                ]
                if matches:
                    for m in matches:
                        st.write(f"- {m.strip()}")
                else:
                    st.info("No matches found in transcript.")

        user_query = st.text_area(
            "What insights are you seeking from the video?",
            placeholder="Ask anything about the video content. The AI agent will analyze and gather additional context if needed.",
        )

        if st.button("🔍 Analyze Video", key="analyze_video_button"):
            if not user_query:
                st.warning("Please enter a question or insight to analyze the video.")
            else:
                try:
                    with st.spinner("Processing video and gathering insights..."):
                        processed_video = upload_file(video_path)
                        while processed_video.state.name == "PROCESSING":
                            time.sleep(1)
                            processed_video = get_file(processed_video.name)

                        analysis_prompt = f"""
                            Analyze the uploaded video for content and context.
                            Use transcript + visual insights + web context if needed.
                            Respond to this query:
                            {user_query}
                            """

                        response = multimodal_agent.run(
                            analysis_prompt, videos=[processed_video]
                        )

                    st.subheader("Analysis Result")
                    st.markdown(response.content)

                except Exception as error:
                    st.error(f"An error occurred during analysis: {error}")
                finally:
                    Path(video_path).unlink(missing_ok=True)
