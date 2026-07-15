import os
import pandas as pd
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    max_retries=5
)

embedding_model = "text-embedding-3-large"
embedding_encoding = "cl100k_base"
max_tokens = 8000

encoding = tiktoken.get_encoding(embedding_encoding)


def split_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=8050,
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )

    try:
        return text_splitter.split_text(text)
    except Exception as e:
        print(e)
        return [text]


def reduce_df(df):
    encoding = tiktoken.get_encoding(embedding_encoding)

    df["n_tokens"] = [len(encoding.encode(x)) for x in df["Text"]]

    new_rows = []

    for _, row in df.iterrows():
        if row["n_tokens"] > max_tokens:
            texts = split_text(row["Text"])
            for text in texts:
                new_row = row.copy()
                new_row["Text"] = text
                new_rows.append(new_row)
        else:
            new_rows.append(row)

    new_df = pd.DataFrame(new_rows)
    new_df.drop(columns=["n_tokens"], inplace=True)

    return new_df


def get_embedding(text, model=embedding_model):
    text = text.replace("\n", " ")
    return client.embeddings.create(
        input=[text],
        model=model
    ).data[0].embedding