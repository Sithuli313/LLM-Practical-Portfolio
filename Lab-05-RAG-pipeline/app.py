from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Setup Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 2. Setup LLM (Using Groq free API for Colab. Get a free key at console.groq.com)
os.environ["GROQ_API_KEY"] = "gsk_XXXX" 
llm = ChatGroq(model="openai/gpt-oss-20b")

# 3. Setup Prompt
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 4. Create RAG Chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 5. Test the Pipeline
response = rag_chain.invoke({"input": "What is the minimum attendance requirement?"})
print("Answer:", response["answer"])
