from abc import ABCMeta, abstractmethod
from typing import Union


class BaseMessage(metaclass=ABCMeta):
    """The abstract base class for all information exchange with the simulation"""

    @classmethod
    def _get_identifier(cls, message_str: str) -> str:
        """Returns the identifier of the message"""
        return message_str.split(">")[0]

    @classmethod
    def _get_data(cls, message_str: str) -> str:
        """Returns the data of the message"""
        return message_str.split(">")[1]

    @property
    @abstractmethod
    def identifier(cls) -> str:
        """The identifier used as the prefix of the message"""
        ...

    @abstractmethod
    def __repr__(self) -> str: ...


class OutMessage(BaseMessage, metaclass=ABCMeta):
    """Abstract class for all outgoing information to the simulation"""

    @property
    @abstractmethod
    def _data_string(self) -> str:
        """The data section of the message string"""
        ...

    def to_bytes(self) -> bytes:
        """Converts the message to bytes ready for transmission via a TCP socket"""
        return f"{self.identifier}>{self._data_string}\0".encode()

    def __repr__(self) -> str:
        return f"{self.identifier}>{self._data_string}"


class InMessage(BaseMessage, metaclass=ABCMeta):
    """Abstract class for all incoming information from the simulation"""

    @classmethod
    def _decode_bytes(cls, data: bytes) -> str:
        """Decodes the data received from the simulation"""
        return data.strip().decode().strip("\x00")

    @classmethod
    def _verify_identifier(cls, rcvd_identifier: str):
        """Verifies that the received identifier is equal to identifier specified for the class implementation"""
        if rcvd_identifier != cls.identifier:
            raise ValueError(
                f"Received identifier {rcvd_identifier} does not match expected identifier {cls.identifier}"
            )

    @abstractmethod
    def from_bytes(self, data: bytes):
        """Reads the data received from the simulation and sets the attributes of the message"""
        ...


class NodeMessage(InMessage, metaclass=ABCMeta):
    """Abstract class for all node specific incoming messages from the simulation"""

    def __init__(self, data: bytes):
        self.from_bytes(data)
        if not hasattr(self, "node"):
            self.node = None
            """The node that sent the message"""
            raise TypeError("The sending node has not been specified")


class NodeDataMessage(NodeMessage, metaclass=ABCMeta):
    """Abstract class for all node specific data messages from the simulation"""


class NodeControlMessage(NodeMessage, metaclass=ABCMeta):
    """Abstract class for all node specific control request messages from the simulation"""

    ...
