from .base_classes import InMessage


class FinishMessage(InMessage):
    identifier = "Finish"

    def __init__(self, data: bytes):
        self.from_bytes(data)

    def from_bytes(self, data: bytes):
        message_string = self._decode_bytes(data)

        self._verify_identifier(self._get_identifier(message_string))

    def __repr__(self):
        return "Finish"
