import os
from dotenv import load_dotenv

load_dotenv('python.env')
print("✅ python.env успешно загружен")
print(f"OLLAMA_URL: {os.getenv('OLLAMA_URL')}")
print(f"DATABASE_URL: {os.getenv('DATABASE_URL')}")
print(f"DATASET_PATH: {os.getenv('DATASET_PATH')}")