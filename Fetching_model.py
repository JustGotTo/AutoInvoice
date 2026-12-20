import ollama

class Model:
    def __init__(self, model:str, use_agent:bool, allowed_tools=None):
        self.model = model if model else "gemma4"
        self.use_agent = use_agent
        self.allowed_tools = allowed_tools if allowed_tools else []
        self.conversation_user = None
        self.conversation_assistant = None
        self.messages = []

    def getModelName(self):
        return str(self.model)

    def usesAgent(self):
        return self.use_agent

    def listAllowedTools(self):
        for tool in self.allowed_tools:
            print(tool)

    def setModel(self, model:str):
        self.model = model

    def setAgentUse(self, use_agent:bool):
        self.use_agent = use_agent

    def addTool(self, tool:str):
        self.allowed_tools.append(tool)

    def removeTool(self, tool:str):
        if tool in self.allowed_tools:
            self.allowed_tools.remove(tool)
        else:
            print("Tool not found")

    def generateText(self, prompt:str):
        if prompt != "" and not self.messages:
            response = ollama.chat (
                model=self.model,
                messages=[{"role":"user", "content":prompt}]
                                )
            if response:
                self.conversation_user = prompt
                self.messages.append({"role": "user", "content":prompt})
                self.conversation_assistant = response["message"]["content"]
                self.messages.append({"role":"assistant", "content": self.conversation_assistant})
        else:
            response = ollama.chat (
                model=self.model,
                messages=self.messages
            )
            if response:
                self.conversation_user = prompt
                self.messages.append({"role": "user", "content":prompt})
                self.conversation_assistant = response["message"]["content"]
                self.messages.append({"role":"assistant", "content": self.conversation_assistant})
        print("Output generated, would you like to view? y/n")
        inp = input()
        if inp.lower() == "y":
            print(response)
        else:
            print("Response is recorded instead")
        return response["message"]["content"]

    