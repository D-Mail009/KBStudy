import os

from dotenv import load_dotenv

load_dotenv()
MINERU_BASE_URL = os.getenv("MINERU_BASE_URL")
print(MINERU_BASE_URL)
