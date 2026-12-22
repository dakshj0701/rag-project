from dotenv import load_dotenv
from langchain_groq import ChatGroq 
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

data=PyPDFLoader("document loaders/paper.pdf")
docs=data.load()

template=ChatPromptTemplate.from_messages(
    [("system","you are an ai that summarize the text"),
     ("human","{data}")
    ]
)

prompt=template.format_messages(data = docs[0].page_content)

response= model.invoke(prompt)

print(response.content)