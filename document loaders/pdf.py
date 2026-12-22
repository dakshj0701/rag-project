from langchain_community.document_loaders import PyPDFLoader

data= PyPDFLoader("document loaders/paper.pdf")

docs=data.load()

print(docs[0])