import datetime
from datetime import date

class Client:
    def __init__(self, name, email, query_list:list, deadline_time=None):
        self.name = name
        self.email = email
        self.query_list = query_list if isinstance(query_list, list) and query_list else []

        self.adding_time = datetime.datetime.now()
        self.deadline_time = deadline_time

    def setClientName(self, name):
        self.name = name
    def setEmail(self, email):
        self.email = email

    def addQueries(self, queries):
        if isinstance(queries, list):
            if all(isinstance(q, str) for q in queries):
                self.query_list += queries
        elif isinstance(queries, str):
            self.query_list.append(queries)
        else:
            queries = str(queries)
            self.query_list.append(queries)

    def setDeadlineTime(self, deadline_time): #In format YYYY-MM-DD
        deadline = date.fromisoformat(deadline_time)
        self.deadline_time = deadline

    def setAddingTime(self, adding_time):
        self.adding_time = date.fromisoformat(adding_time)

    def getQueryList(self):
        return self.query_list

    def getDeadlineTime(self):
        return self.deadline_time

    def getAddingTime(self):
        return self.adding_time

    def getName(self):
        return self.name

    def getEmail(self):
        return self.email

    def exportClient(self):
        return [self.getName(), self.getEmail(), self.getQueryList(), self.getDeadlineTime(), self.getAddingTime()]


