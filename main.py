import hashlib
import os
import streamlit as st
import tempfile
import cohere
from operator import itemgetter
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from langchain_cohere import CohereRerank


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "baidu/ernie-5.5-flash-preview:free"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b:free"

# Pinecone configuration. The embedding dimension depends on the embedding model,
# so the index name carries it (e.g. "rag-reranker-4096").
PINECONE_INDEX_PREFIX = "rag-reranker"


def get_secret(name):
    """Read a value from Streamlit secrets, falling back to environment variables."""
    try:
        value = st.secrets.get(name)
    except Exception:  # st.secrets raises when no secrets.toml exists
        value = None
    return value or os.getenv(name)


def describe_api_error(exc: Exception) -> str | None:
    """Plain-language message for common OpenRouter/API failures, or None if it's something else.

    Also checks the exception's direct cause/context, in case the API error was wrapped (e.g. by LangGraph).
    """
    for err in (exc, exc.__cause__, exc.__context__):
        if err is None:
            continue
        status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
        name = type(err).__name__
        if status == 429 or "RateLimit" in name:
            return ("The AI service is busy right now: the shared free quota has been used up. "
                    "Please try again in a few minutes, or paste your own OpenRouter API key in the sidebar.")
        if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
            return "The OpenRouter API key was rejected. Check the key in the sidebar or the app's secrets."
        if status == 402 or "InsufficientCredits" in name:
            return "The OpenRouter account is out of credits for this model. Try again later or use your own key."
        if status in (502, 503) or "APIConnection" in name or "APITimeout" in name or "InternalServer" in name:
            return "The AI service didn't respond. Please try again in a moment."
    return None


@st.cache_resource
def get_llm(api_key, model):
    return ChatOpenAI(model=model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0.7)


@st.cache_resource
def get_embeddings(api_key, model):
    # check_embedding_ctx_length=False sends raw strings; otherwise tiktoken token IDs
    # are sent, which non-OpenAI embedding models reject.
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},  # plain float vectors; widest OpenRouter provider support
    )


def ensure_pinecone_index(pinecone_client, dim):
    """Return the name of a cosine index with dimension `dim`, creating it if needed."""
    index_name = f"{PINECONE_INDEX_PREFIX}-{dim}"
    if index_name not in pinecone_client.list_indexes().names():
        st.info(f"Creating new Pinecone index: {index_name}")
        pinecone_client.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        existing_dim = pinecone_client.describe_index(index_name).dimension
        if existing_dim != dim:
            raise ValueError(
                f"Pinecone index '{index_name}' has dimension {existing_dim}, but the "
                f"embedding model returns {dim}-dimensional vectors. Delete or rename that index."
            )
    return index_name


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(base_retriever, reranker, llm, prompt):
    """{"input": question} -> {"input", "context": [Document], "answer": str}"""

    def retrieve_and_rerank(question):
        docs = base_retriever.invoke(question)
        return list(reranker.compress_documents(docs, question)) if docs else []

    answer_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt
        | llm
        | StrOutputParser()
    )
    return RunnableParallel(
        input=itemgetter("input"),
        context=itemgetter("input") | RunnableLambda(retrieve_and_rerank),
    ).assign(answer=answer_chain)


#Streamlit configuration
st.set_page_config(
    page_title="RAG with Reranker",
    layout="wide"
)

st.title("RAG with Cohere Reranker")
st.markdown("Upload a PDF, create vector embeddings, and ask questions about the document!")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "retrieval_chain" not in st.session_state:
    st.session_state.retrieval_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_name" not in st.session_state:
    st.session_state.index_name = None

LLM_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL
EMBED_MODEL = get_secret("OPENROUTER_EMBED_MODEL") or DEFAULT_EMBED_MODEL

# Get API keys: the app's own keys (Streamlit secrets / environment) are used by default;
# visitors may optionally enter their own keys in the sidebar, which then take priority.
HELP_OPT = "Optional: use your own key. Leave empty to use the app's built-in key."

st.sidebar.header("API Configuration")


def key_input(name, label):
    """The app's own key (secrets / env) is the default; a key typed in the sidebar overrides it."""
    default = get_secret(name)
    typed = st.sidebar.text_input(
        f"{label} (optional)" if default else label,
        type="password",
        help=HELP_OPT if default else None,
    ).strip()
    return typed or default


openrouter_api_key = key_input("OPENROUTER_API_KEY", "OpenRouter API Key")
cohere_api_key = key_input("COHERE_API_KEY", "Cohere API Key")
pinecone_api_key = key_input("PINECONE_API_KEY", "Pinecone API Key")

api_keys_valid = all([openrouter_api_key, cohere_api_key, pinecone_api_key])

if not api_keys_valid:
    st.warning("Please enter all API keys in the sidebar (or add them to Streamlit secrets) to continue.")
    st.stop()

# Show which keys are loaded (without showing the actual keys)
st.sidebar.markdown("### API Keys Status")
st.sidebar.write(f"OpenRouter: {'✓' if openrouter_api_key else '✗'}")
st.sidebar.write(f"Cohere: {'✓' if cohere_api_key else '✗'}")
st.sidebar.write(f"Pinecone: {'✓' if pinecone_api_key else '✗'}")

try:
    llm = get_llm(openrouter_api_key, LLM_MODEL)
    embeddings = get_embeddings(openrouter_api_key, EMBED_MODEL)
    cohere_client = cohere.ClientV2(api_key=cohere_api_key)  # CohereRerank requires ClientV2
    pinecone_client = Pinecone(api_key=pinecone_api_key, pool_threads=4)
except Exception as e:
    st.error(f"Failed to initialize clients: {str(e)}")
    st.stop()


# document Upload
st.header("Document Upload")
uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type="pdf",
    help="Upload a PDF document to create vector embeddings"
)

# vector Embedding Creation
if uploaded_file is not None:
    st.info(f"File: {uploaded_file.name} ({uploaded_file.size} bytes)")

    if st.button("Create Vector Embeddings", type="primary"):
        with st.spinner("Creating vector embeddings... This may take a few minutes."):
            try:
                file_bytes = uploaded_file.getvalue()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(file_bytes)
                    tmp_file_path = tmp_file.name

                loader = PyPDFLoader(tmp_file_path)
                documents = loader.load()
                os.unlink(tmp_file_path)

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=100
                )
                docs = text_splitter.split_documents(documents)

                # The index dimension must match the embedding model's output size
                dim = len(embeddings.embed_query("dimension probe"))
                index_name = ensure_pinecone_index(pinecone_client, dim)

                # Each upload gets its own namespace (hash of the file bytes), so answers
                # only come from this document. Deterministic ids make re-uploads idempotent.
                namespace = hashlib.sha256(file_bytes).hexdigest()[:16]
                vector_store = PineconeVectorStore(
                    index=pinecone_client.Index(index_name),
                    embedding=embeddings,
                    namespace=namespace,
                )
                vector_store.add_documents(docs, ids=[f"{namespace}-{i}" for i in range(len(docs))])

                base_retriever = vector_store.as_retriever(
                    search_kwargs={"k": 10, "namespace": namespace}
                )
                reranker = CohereRerank(
                    client=cohere_client,
                    model="rerank-english-v3.0",
                    top_n=3
                )
                # RAG Chain -
                qa_prompt = ChatPromptTemplate.from_template("""
                Answer the user's question based only on the following context.
                <context>
                {context}
                </context>
                Answer the below question.
                Question: {input}
                """)

                retrieval_chain = build_rag_chain(base_retriever, reranker, llm, qa_prompt)

                #Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.retrieval_chain = retrieval_chain
                st.session_state.index_name = index_name
                st.session_state.messages = [] # Clear previous chat history

                st.success(f"Successfully processed {len(docs)} document chunks!")

            except Exception as e:
                api_msg = describe_api_error(e)
                if api_msg:
                    st.warning(api_msg)
                else:
                    st.error(f"Error processing document: {str(e)}")

#Chat Interface
st.header("Chat about the Document")

if st.session_state.retrieval_chain is not None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your document"):

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching for answer..."):
                try:
                    response = st.session_state.retrieval_chain.invoke({"input": prompt})
                    answer = response["answer"]
                    st.markdown(answer)

                    with st.expander("Show Sources"):
                        for i, doc in enumerate(response["context"]):
                            st.text_area(
                                f"Source {i+1}:",
                                doc.page_content,
                                height=100,
                                key=f"source_{len(st.session_state.messages)}_{i}"
                            )

                    st.session_state.messages.append({"role": "assistant", "content": answer})

                except Exception as e:
                    api_msg = describe_api_error(e)
                    if api_msg:
                        st.warning(api_msg)
                    else:
                        st.error(f"Error generating answer: {str(e)}")

else:
    st.info("Please upload a PDF and create the vector embeddings to start chatting.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Configuration")
st.sidebar.markdown(
    f"**Index Name:** {st.session_state.index_name or PINECONE_INDEX_PREFIX + '-<dimension>'}"
)
st.sidebar.markdown(f"**Embedding Model:** {EMBED_MODEL} (OpenRouter)")
st.sidebar.markdown("**Reranker:** Cohere rerank-english-v3.0")
st.sidebar.markdown(f"**LLM:** {LLM_MODEL} (OpenRouter)")

with st.expander("How to use this app"):
    st.markdown("""
    1. **Enter API Keys**: Add your API keys in the sidebar (skipped for keys set in Streamlit secrets)
    2. **Upload PDF**: Choose a PDF file to analyze
    3. **Create Embeddings**: Click the button to process your document
    4. **Ask Questions**: Type questions about your document
    5. **View Results**: See answers with source citations
    """)

