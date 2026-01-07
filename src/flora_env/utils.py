from __future__ import annotations

from typing import Union

from _collections_abc import dict_values


class AgentIDToMACBiDict(dict):
    def __init__(self) -> None:
        self._agent_id_to_mac: dict[int, str] = {}
        """Dictionary holding agent IDs as keys and associated MAC adresses as values"""
        self._mac_to_agent_id: dict[str, int] = {}
        """Dictionary holding MAC adresses as keys and associated agent IDs as values"""

    def _get_dict_by_key_type(self, key) -> Union[dict[int, str], dict[str, int]]:
        if isinstance(key, int):
            return self._agent_id_to_mac
        elif isinstance(key, str):
            return self._mac_to_agent_id

    def __setitem__(self, key: Union[int, str], value: Union[int, str]) -> None:
        self._get_dict_by_key_type(key)[key] = value
        self._get_dict_by_key_type(value)[value] = key

    def __getitem__(self, key: Union[int, str]) -> Union[int, str]:
        return self._get_dict_by_key_type(key)[key]

    def __repr__(self) -> str:
        return f"{self._agent_id_to_mac}"

    def __len__(self) -> int:
        return len(self._agent_id_to_mac)

    def __delitem__(self, key: Union[int, str]) -> None:
        value = self._get_dict_by_key_type(key)[key]
        del self._get_dict_by_key_type(key)[key]
        del self._get_dict_by_key_type(value)[value]

    def clear(self) -> None:
        self._agent_id_to_mac.clear()
        self._mac_to_agent_id.clear()

    def copy(self) -> AgentIDToMACBiDict:
        copy = AgentIDToMACBiDict()
        copy._agent_id_to_mac = self._agent_id_to_mac.copy()
        copy._mac_to_agent_id = self._mac_to_agent_id.copy()
        return copy

    def __contains__(self, key: Union[int, str]) -> bool:
        return self.has_key(key)

    def has_key(self, key: Union[int, str]) -> bool:
        return key in self._get_dict_by_key_type(key)

    def update(self, other: AgentIDToMACBiDict) -> None:
        self._agent_id_to_mac.update(other._agent_id_to_mac)
        self._mac_to_agent_id.update(other._mac_to_agent_id)

    def keys(self) -> list[int]:
        return self._agent_id_to_mac.keys()

    def values(self) -> dict_values:
        return self._agent_id_to_mac.values()
