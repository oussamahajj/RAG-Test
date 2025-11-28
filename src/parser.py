import os
import PyPDF2

class DocumentLoader:
    def __init__(self, pdf_folder: str):
        self.pdf_folder = pdf_folder

    def load_documents(self):
        documents = []
        for file in os.listdir(self.pdf_folder):
            if file.endswith(".pdf"):
                path = os.path.join(self.pdf_folder, file)
                documents.append(self._read_pdf(path))
        return documents

    def _read_pdf(self, path: str) -> str:
        text = ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text
