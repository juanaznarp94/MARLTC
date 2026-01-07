from collections import deque
from datetime import datetime
from random import random
from typing import Optional

import numpy as np

from .params import RegionalParams


class ADR:
    """Base ADR algorithm following the implementation in FLoRa.

    Source: FLoRa simulation framework 'src/LoRa/NetworkServerApp.cc', line 300-435

    Notable differences:
        - Spreading factor and transmission power follows allowed values according to given regional parameters
        - Initial increase of transmission power by 30 dBm as given in FLoRa algorithm removed

    :param regional_params: The regional parameters to use (see :class:`params.RegionalParams`)
    :param snr_device_margin: The margin to add to the SNR value to account for the device in dBm
    :param snr_window_size: The number of SNR measurements to use for the calculation of the ADR algorithm parameters
    """

    def __init__(
        self,
        regional_params: RegionalParams,
        snr_device_margin: float = 15.0,
        snr_window_size: int = 20,
    ):
        self.regional_params = regional_params
        self.snr_device_margin = snr_device_margin
        self.snr_window_size = snr_window_size
        self._snr_measurements = deque(maxlen=self.snr_window_size)

        self._spreading_factor: int = regional_params.spreading_factors[0]
        self._transmission_power: int = regional_params.transmission_powers[0]

    @property
    def spreading_factor(self) -> int:
        """The spreading factor value to use for updating the end devices settings."""
        self._update_params()
        return self._spreading_factor

    @property
    def transmission_power(self) -> int:
        """The transmission power value to use for updating the end devices settings."""
        self._update_params()
        return self._transmission_power

    def add_snr_measurement(self, snr_value: float, current_sf: Optional[int] = None):
        """Register a new SNR measurement from a received packet.

        :param snr_value: The SNR value of the received packet in dBm
        :param current_sf: The spreading factor the end device currently uses, if known
        """
        self._snr_measurements.appendleft(snr_value)
        if current_sf is not None:
            self._spreading_factor = current_sf

    @property
    def snr_measurements(self) -> list[float]:
        """A list of all SNR measurements that are stored for applying the ADR algorithm."""
        return list(self._snr_measurements)

    @property
    def _snr_mean(self) -> Optional[float]:
        """The mean SNR value used to update the transmission parameters. `None` if calculation is not possible yet."""
        if len(self.snr_measurements) >= self.snr_window_size:
            return sum(self.snr_measurements) / len(self.snr_measurements)
        else:
            return None

    def _update_params(self):
        """Updates the transmission parameters using all available information."""
        if self._snr_mean is not None:
            # calculate SNR margin and Nstep
            snr_margin = (
                self._snr_mean - self._required_snr(self._spreading_factor) - self.snr_device_margin
            )
            nstep = int(round(snr_margin / 3))

            # decrease spreading factor (increase data rate) as much as possible
            while nstep > 0 and self._spreading_factor > min(
                self.regional_params.spreading_factors
            ):
                self._spreading_factor = max(
                    [
                        sf
                        for sf in self.regional_params.spreading_factors
                        if sf < self._spreading_factor
                    ]
                )
                nstep -= 1
            self._spreading_factor = max(
                self._spreading_factor, min(self.regional_params.spreading_factors)
            )

            # adjust transmission power

            # decrease if possible
            while nstep > 0 and self._transmission_power > min(
                self.regional_params.transmission_powers
            ):
                # find next lower allowed value
                self._transmission_power = max(
                    [
                        tp
                        for tp in self.regional_params.transmission_powers
                        if tp < self._transmission_power
                    ]
                )
                nstep -= 1

            # increase if possible
            while nstep < 0 and self._transmission_power < max(
                self.regional_params.transmission_powers
            ):
                # find next higher allowed value
                self._transmission_power = min(
                    [
                        tp
                        for tp in self.regional_params.transmission_powers
                        if tp > self._transmission_power
                    ]
                )
                nstep += 1

            # empty the queue
            self._snr_measurements.clear()

    @classmethod
    def _required_snr(cls, spreading_factor: int) -> float:
        """Returns the required SNR for a given spreading factor.

        :param spreading_factor: The spreading factor for which the required SNR shall be returned
        :raises ValueError: If the given spreading factor is not supported.
        """
        requirements = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}
        if spreading_factor not in requirements.keys():
            raise ValueError(f"Spreading factor {spreading_factor} not supported.")

        return requirements[spreading_factor]


class BADR(ADR):
    """Blind-ADR algorithm following the Semtech example.

    Source: https://lora-developers.semtech.com/documentation/tech-papers-and-guides/blind-adr/

    Notable differences:
        - Spreading factor cycle can be manually specified, closest matching spreading factor will be selected from regional parameters
        - Transmission power fixed at highest allowed value according to regional parameters

    :param regional_params: The regional parameters to use (see :class:`params.RegionalParams`)
    :param sf_cycle: The spreading factor cycle to use. If not specified, the default cycle [SF12, SF7, SF10, SF7, SF10, SF7] is used.
    """

    def __init__(self, regional_params: RegionalParams, sf_cycle: Optional[list[int]] = None):
        super().__init__(regional_params)
        self.sf_cycle = sf_cycle if sf_cycle is not None else [12, 7, 10, 7, 10, 7]
        self.sf_cycle_index = 0
        self._spreading_factor = self.sf_cycle[0]

    @property
    def spreading_factor(self) -> int:
        self._update_params()
        return self._spreading_factor

    @property
    def transmission_power(self) -> int:
        """The transmission power value to use for updating the end devices settings. Fixed to the highest possible transmission power
        from the regional parameters.
        """
        return self._transmission_power

    def _update_params(self):
        # find closest match from cycle to allowed spreading factors according to regional parameters
        self._spreading_factor = min(
            self.regional_params.spreading_factors,
            key=lambda sf: abs(sf - self.sf_cycle[self.sf_cycle_index]),
        )
        self.sf_cycle_index = (self.sf_cycle_index + 1) % len(self.sf_cycle)


class GADR(ADR):
    """G-ADR algorithm applying a gaussian filter to the SNR measurements before calculating spreading factor and transmission power.

    Source: https://www.mdpi.com/1424-8220/20/22/6466

    Notable differences:
        - Spreading factor and transmission power follow allowed values according to given regional parameters

    :param regional_params: The regional parameters to use (see :class:`params.RegionalParams`)
    :param snr_device_margin: The margin to add to the SNR value to account for the device in dBm
    :param snr_window_size: The number of SNR measurements to use for calculating the gaussian filter and thereafter updating transmission parameters
    """

    def __init__(
        self,
        regional_params: RegionalParams,
        snr_device_margin: float = 1.0,
        snr_window_size: int = 20,
    ):
        super().__init__(regional_params, snr_device_margin, snr_window_size)

    @property
    def _snr_mean(self) -> Optional[float]:
        """The mean SNR value used to update transmission parameters. Calculated only from the previous measurements
        that pass the gaussian filter. `None` if calculation is not yet possible."""
        # minimum number of measurements required
        if len(self.snr_measurements) < self.snr_window_size:
            return None

        mean = np.mean(self.snr_measurements)
        std_dev = np.sqrt(np.var(self.snr_measurements, ddof=1))

        min_snr = mean - std_dev
        max_snr = mean + std_dev

        filtered_snr_measurements = [
            val for val in self._snr_measurements if min_snr <= val <= max_snr
        ]

        return sum(filtered_snr_measurements) / len(filtered_snr_measurements)


class EADR(ADR):
    """EMA-ADR algorithm using exponential moving average for mean SNR calculation and further spreading factor and transmission power adjustment

    Source: https://www.mdpi.com/1424-8220/20/22/6466

    Notable differences:
        - Spreading factor and transmission power follow allowed values according to given regional parameters

    :param regional_params: The regional parameters to use (see :class:`params.RegionalParams`)
    :param snr_device_margin: The margin to add to the SNR value to account for the device in dBm
    :param beta: The beta parameter for the EMA calculation (between 0 and 1, default is 0.7)
    """

    def __init__(
        self, regional_params: RegionalParams, snr_device_margin: float = 1.0, beta: float = 0.7
    ):
        super().__init__(regional_params, snr_device_margin)
        self.beta = beta
        self._snr_ema = None

    def add_snr_measurement(self, snr_value: float, current_sf: int | None = None):
        if self._snr_ema is None:
            self._snr_ema = snr_value

        self._snr_ema = self.beta * snr_value + (1 - self.beta) * self._snr_ema

        if current_sf is not None:
            self._spreading_factor = current_sf

    @property
    def _snr_mean(self) -> Optional[float]:
        return self._snr_ema


class LRADR(ADR):
    """LR-ADR algorithm using linear regression for mean SNR calculation and further spreading factor and transmission power adjustment

    Source: https://www.sciencedirect.com/science/article/pii/S1569190X21000952#b15

    Notable differences:
        - Spreading factor and transmission power follow allowed values according to given regional parameters

    :param regional_params: The regional parameters to use (see :class:`params.RegionalParams`)
    :param snr_device_margin: The margin to add to the SNR value to account for the device in dBm
    :param snr_window_size: The number of SNR measurements to use for calculating the linear regression and thereby updating transmission parameters
    """

    def __init__(
        self,
        regional_params: RegionalParams,
        snr_device_margin: float = 1.0,
        snr_window_size: int = 10,
    ):
        super().__init__(regional_params, snr_device_margin, snr_window_size)

        self._snr_times = deque(maxlen=self.snr_window_size)

    @property
    def snr_times(self) -> list[datetime]:
        """A list of timestamps at which SNR measurements have been recorded."""
        return list(self._snr_times)

    def add_snr_measurement(
        self, snr_value: float, current_sf: int | None = None, timestamp: datetime | None = None
    ):
        """Register a new SNR measurement from a received packet.

        :param snr_value: The SNR value of the received packet in dBm
        :param current_sf: The spreading factor the end device currently uses, if known
        :param timestamp: The precise time at which the packet has been received, if known (assumed as `datetime.now()` otherwise)
        """
        super().add_snr_measurement(snr_value, current_sf)

        self._snr_times.appendleft(timestamp if timestamp is not None else datetime.now())

    @property
    def _snr_mean(self):
        if len(self.snr_measurements) == 0:
            return None

        posix_times = [tmstmp.timestamp() for tmstmp in self.snr_times]

        snr_mean = np.mean(self.snr_measurements)
        times_mean = np.mean(posix_times)

        # prevent division by 0
        if np.sum(posix_times - times_mean) == 0:
            return None

        beta = np.sum((posix_times - times_mean) * (self.snr_measurements - snr_mean)) / np.sum(
            (posix_times - times_mean) ** 2
        )
        alpha = snr_mean - (beta * times_mean)

        # order might seem reversed, but index 0 contains latest entry
        last_tmstmp = posix_times[0]
        transmission_period = min(
            [t1 - t2 for (t1, t2) in list(zip(posix_times[:-1], posix_times[1:]))]
        )

        return beta * (last_tmstmp + transmission_period) + alpha
