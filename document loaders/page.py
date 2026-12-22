from langchain_community.document_loaders import WebBaseLoader


url="https://kiit.ac.in/"

data=WebBaseLoader(url)

doc=data.load()

print(doc[0].page_content )