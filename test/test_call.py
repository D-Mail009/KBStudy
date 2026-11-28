from dataclasses import dataclass


@dataclass
class User:
    username: str
    def __call__(self):
        print("calling...")

user = User()
user()