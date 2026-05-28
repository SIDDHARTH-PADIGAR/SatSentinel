import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import yaml

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def build_knowledge_base():
    config = load_config()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runbooks_dir = os.path.join(base_dir, "runbooks")
    db_dir = os.path.join(base_dir, "chroma_db")
    
    # Load all runbook markdown files
    md_files = glob.glob(os.path.join(runbooks_dir, "*.md"))
    
    documents = []
    for file_path in md_files:
        with open(file_path, "r") as f:
            content = f.read()
            # Basic pseudo-Document object for LangChain
            title = os.path.basename(file_path)
            documents.append({"content": content, "metadata": {"source": title}})
            
    if not documents:
        print("No runbook files found.")
        return
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config['agent']['chunk_size'],
        chunk_overlap=config['agent']['chunk_overlap']
    )
    
    texts = []
    metadatas = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["content"])
        texts.extend(chunks)
        metadatas.extend([doc["metadata"]] * len(chunks))
        
    # Use sentence-transformers (all-MiniLM-L6-v2)
    embedding_function = HuggingFaceEmbeddings(model_name=config['agent']['embedding_model'])
    
    print(f"Creating ChromaDB at {db_dir} with {len(texts)} chunks...")
    db = Chroma.from_texts(
        texts, 
        embedding_function, 
        metadatas=metadatas, 
        persist_directory=db_dir
    )
    print("Knowledge base built and persisted.")

def get_retriever():
    config = load_config()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_dir = os.path.join(base_dir, "chroma_db")
    
    embedding_function = HuggingFaceEmbeddings(model_name=config['agent']['embedding_model'])
    
    db = Chroma(persist_directory=db_dir, embedding_function=embedding_function)
    retriever = db.as_retriever(search_kwargs={"k": config['agent']['retrieval_k']})
    return retriever

if __name__ == "__main__":
    build_knowledge_base()
