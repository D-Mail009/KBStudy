from dataclasses import dataclass, field

# 普通实例
# class User:
#     def __init__(self, username):
#         self.username = username
#     username:str
#     age:int = 18
#
# user = User("张三")
# print(user.age)
# print(user.username)

# 免写实例化构造器
# @dataclass
# class User:
#     username:str
#     age:int = 18
#
# user = User("张三",19)
# print(user.age)
# print(user.username)

# 不同实例的可变属性共享
# class User:
#     def __init__(self, username):
#         self.username = username
#     username: str
#     age: int = 18
#     tags: list = []
#
# user1 = User("张三")
# user2 = User("李四")
#
# print(user1.username)
# print(user2.username)
#
# user1.tags.append("打篮球")
# user2.tags.append("踢足球")
#
# print(user1.username,user1.tags)
# print(user2.username,user2.tags)


# 用dataclass区分不同实例的共享属性
@dataclass
class User:
    username: str
    age: int = 18
    tags: list = field(default_factory=list)

user1 = User("张三")
user2 = User("李四")

print(user1.username)
print(user2.username)

user1.tags.append("打篮球")
user2.tags.append("踢足球")

print(user1.username,user1.tags)
print(user2.username,user2.tags)