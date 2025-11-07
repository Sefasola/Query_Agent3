class MessageBus:
    def __init__(self):
        self.messages = []

    def dispatch(self, message):
        self.messages.append(message)
        print(f"[A2A] {message.timestamp} | {message.sender} ➡️ {message.receiver}: {message.content}")

    def history(self):
        return [msg.to_dict() for msg in self.messages]
