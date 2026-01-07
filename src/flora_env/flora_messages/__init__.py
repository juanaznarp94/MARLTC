from typing import List, Tuple

from .base_classes import InMessage, NodeControlMessage, NodeDataMessage, OutMessage
from .node_messages import ADRRequestMessage, HelloMessage, ReceivedPacketMessage
from .out_messages import ADRResponseMessage
from .sim_messages import FinishMessage


def _all_message_classes() -> List[Tuple[str, InMessage]]:
    import inspect
    import sys

    return inspect.getmembers(
        sys.modules[__name__], lambda c: inspect.isclass(c) and not inspect.isabstract(c)
    )


def decode_message(data: bytes) -> InMessage:
    for _, cls in _all_message_classes():
        if InMessage._get_identifier(InMessage._decode_bytes(data)) == cls.identifier:
            return cls(data)
    raise ValueError(
        f"Unknown message type: {InMessage._get_identifier(InMessage._decode_bytes(data))}"
    )
