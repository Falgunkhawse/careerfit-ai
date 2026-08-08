import streamlit as st
from embed_store import extract_resume_text, chunk_text, build_faiss_index, search_relevant_chunks
from agent import run_agent
import tempfile

st.set_page_config(page_title="CareerFit AI", page_icon="🎯")

st.title("🎯 CareerFit AI")
st.write("Apna resume upload karein aur job description paste karein — AI aapka match analyze karega")

uploaded_file = st.file_uploader("Resume upload karein (PDF)", type="pdf")
jd_text = st.text_area("Job Description yahan paste karein:", height=200)

if st.button("Analyze"):
    if uploaded_file is None:
        st.warning("Pehle resume upload karein.")
    elif jd_text.strip() == "":
        st.warning("Job description paste karein.")
    else:
        with st.spinner("Resume parse ho raha hai..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            resume_text = extract_resume_text(tmp_path)
            chunks = chunk_text(resume_text)
            index = build_faiss_index(chunks)

        with st.spinner("Relevant sections dhoonde ja rahe hain..."):
            relevant_chunks = search_relevant_chunks(index, chunks, jd_text, top_k=3)

        with st.spinner("Agent analyze kar raha hai (skill gap + score + bullets)..."):
            result = run_agent(relevant_chunks, jd_text)

        st.success("Analysis complete!")
        st.markdown(result)