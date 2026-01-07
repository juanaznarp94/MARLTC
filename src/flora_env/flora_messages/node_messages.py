from .base_classes import NodeControlMessage, NodeDataMessage


class ReceivedPacketMessage(NodeDataMessage):
    identifier = "RcvdPkt"

    def from_bytes(self, data: bytes):
        message_string = self._decode_bytes(data)
        self._verify_identifier(self._get_identifier(message_string))
        data_string = self._get_data(message_string)

        self.node, self.gw, self.snir, self.sf, self.tp = data_string.split("#")[:5]

        self.snir = float(self.snir)
        self.sf = int(float(self.sf))
        self.tp = int(float(self.tp))

    def __repr__(self):
        return f"RcvdPkt(gw={self.gw},snir={self.snir},sf={self.sf},tp={self.tp})"


class ADRRequestMessage(NodeControlMessage):
    identifier = "ADRReq"

    def from_bytes(self, data: bytes):
        message_string = self._decode_bytes(data)

        self._verify_identifier(self._get_identifier(message_string))
        data_string = self._get_data(message_string)

        (self.node,) = data_string.split("#")[:1]

    def __repr__(self):
        return "ADRReq"


class HelloMessage(NodeControlMessage):
    identifier = "Hello"

    def from_bytes(self, data: bytes):
        message_string = self._decode_bytes(data)

        self._verify_identifier(self._get_identifier(message_string))
        data_string = self._get_data(message_string)

        (self.node,) = data_string.split("#")[:1]

    def __repr__(self):
        return "Hello"
