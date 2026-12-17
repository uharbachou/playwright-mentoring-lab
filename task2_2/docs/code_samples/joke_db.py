import chromadb

from joke_app import JokeApp, JokeList


class JokeDb:

    def __init__(self, collection_name: str = "jokes"):
        self.client = chromadb.PersistentClient(
            path="chroma_db")
        self.collection = self.client.get_or_create_collection(
            name=collection_name)

    def insert_jokes(self, jokes: JokeList):
        documents = []
        ids = []
        current_id = self.collection.count()
        for joke in jokes.jokes:
            current_id = current_id + 1
            documents.append(joke.joke_text)
            ids.append(str(current_id))

        self.collection.add(documents=documents, ids=ids)

    def find_similar_jokes(self, query: str):
        return self.collection.query(
            query_texts=query)

    def clear_test_data(self):
        self.client.delete_collection(self.collection.name)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    joke_db = JokeDb()

    count = joke_db.collection.count()
    print(count)

    joke_generator = JokeApp()
    joke_query = "Deepseek, Grok and ChatGPT walking to a bar"
    if count == 0:
        jokes = joke_generator.generate_jokes(
            query=joke_query,
            number=10
        )
        joke_db.insert_jokes(jokes=jokes)

    new_joke = joke_generator.generate_jokes(joke_query, number=1).jokes[0].joke_text
    results = joke_db.find_similar_jokes(new_joke)
    print(results)
