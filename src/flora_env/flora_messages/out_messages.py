from typing import Optional

from .base_classes import OutMessage


class ADRResponseMessage(OutMessage):
    identifier = "ADR"

    def __init__(
        self, spreading_factor: Optional[int] = None, transmission_power: Optional[int] = None
    ):
        self.sf = spreading_factor
        self.tp = transmission_power
        self.send_adr = self.sf is not None and self.tp is not None

    @property
    def _data_string(self):
        if self.send_adr:
            return f"1#{self.sf}#{self.tp}"
        else:
            return "0#0#0"
