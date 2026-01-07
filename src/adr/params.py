from abc import ABCMeta, abstractmethod


class RegionalParams(metaclass=ABCMeta):
    @property
    @abstractmethod
    def name(cls) -> str:
        """The name of the regional parameter set"""
        pass

    @property
    @abstractmethod
    def spreading_factors(cls) -> list[int]:
        """The available spreading factors"""
        pass

    @property
    @abstractmethod
    def transmission_powers(cls) -> list[int]:
        """The available transmission power settings in dBm"""
        pass


class EU863870RegionalParams(RegionalParams):
    """Regional LoRaWAN parameters for the EU863-870 band"""

    name = "EU863_870"
    spreading_factors: list[int] = sorted([12, 11, 10, 9, 8, 7], reverse=True)
    transmission_powers: list[int] = sorted([16, 14, 12, 10, 8, 6, 4, 2], reverse=True)
