
from chunking import load_text, chunk_text
from embedding import VectorStore


# =====================================================
# 1. PDF FILE
# =====================================================

pdf_path = r"C:\Users\kanth\Desktop\Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf"


# =====================================================
# 2. LOAD PDF
# =====================================================

print("\n==============================")
print("STEP 1: Loading PDF")
print("==============================")

document_text = load_text(
    pdf_path
)

print("PDF loaded successfully.")

print(
    f"Total characters: {len(document_text)}"
)


# =====================================================
# 3. CREATE CHUNKS
# =====================================================

print("\n==============================")
print("STEP 2: Creating chunks")
print("==============================")

document_chunks = chunk_text(
    document_text,
    chunk_size=500,
    overlap=100
)

print(
    f"Total chunks created: "
    f"{len(document_chunks)}"
)


# =====================================================
# 4. CREATE VECTOR STORE
# =====================================================

print("\n==============================")
print("STEP 3: Creating vector store")
print("==============================")

vs = VectorStore()


# =====================================================
# 5. CREATE EMBEDDINGS AND ADD TO FAISS
# =====================================================

print("\n==============================")
print("STEP 4: Creating embeddings")
print("==============================")

vs.add_chunks(
    document_chunks
)


# =====================================================
# 6. SAVE VECTOR DATABASE
# =====================================================

print("\n==============================")
print("STEP 5: Saving vector store")
print("==============================")

vs.save(
    "store"
)


# =====================================================
# 7. FINISHED
# =====================================================

print("\n======================================")
print("VECTOR DATABASE CREATED SUCCESSFULLY")
print("======================================")

print("Created files:")

print("1. store.faiss")
print("2. store.pkl")

print("\nThese files are now ready for RAG.")

