import streamlit as st
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

# --- 1. Summarization Logic ---
def generate_response(txt, openai_api_key):
    llm = OpenAI(temperature=0, openai_api_key=openai_api_key)
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_text(txt)
    
    # Custom prompt for bullet points
    prompt = PromptTemplate.from_template(
        "Provide a concise summary of the following text using a bulleted list. "
        "Each point should capture a key idea:\n\n{text}"
    )
    
    summaries = []
    for chunk in texts:
        chain = prompt | llm 
        summary = chain.invoke({"text": chunk})
        summaries.append(summary)
    
    return "\n".join(summaries)

# --- 2. Streamlit UI Setup ---
st.set_page_config(page_title='Text Summarization App')
st.title('Text Summarization App')

txt_input = st.text_area('Enter your text to summarize', '', height=200)

# --- 3. Secret/API Key Handling ---
if "OPENAI_API_KEY" in st.secrets:
    openai_api_key = st.secrets["OPENAI_API_KEY"]
else:
    openai_api_key = st.sidebar.text_input('OpenAI API Key', type='password')

# --- 4. The Form and Processing ---
result = []
with st.form('summarize_form', clear_on_submit=False):
    submitted = st.form_submit_button('Submit')
    if submitted:
        if not openai_api_key or not openai_api_key.startswith('sk-'):
            st.warning('Please enter a valid OpenAI API key!')
        elif not txt_input:
            st.warning('Please enter some text to summarize.')
        else:
            with st.spinner('Summarizing...'):
                response = generate_response(txt_input, openai_api_key)
                result.append(response)

# --- 5. The Display (The Last Lines) ---
if len(result):
    st.markdown("### Summary")
    st.info(result[0]) # st.info gives it that nice blue box