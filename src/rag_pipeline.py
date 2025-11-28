class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def ask(self, query):
        documents = self.retriever.retrieve(query)
        context = "\n".join(documents)

        prompt = f"""
        Answer the following question based only on these documents:

        CONTEXT:
        {context}

        QUESTION :
        {query}

        ANSWER :
        """

        return self.llm.generate(prompt)
