"""Contains various ADR algorithms and regional parameter settings.

ADR algorithms:
    - ADR
    - BADR
    - EADR
    - GADR
    - LRADR

Regional parameters:
    - EU863870RegionalParams

Usage:
```
    # select appropriate regional parameters and import required ADR algorithm(s)

    from adr import EU863870RegionalParams, ADR, EADR


    # initialize adr algorithm
    # minimum passed arguments are regional params only
    # additional arguments differ from algorithm to algorithm

    adr_1 = ADR(EU863870RegionalParams)
    adr_2 = EADR(EU863870RegionalParams, beta=0.6) # example only to demonstrate usage of other algorithm


    # add info on SNR measurements (from received packets) to algorithm
    #
    # if information on the current spreading factor of the end device is known, it should be passed too
    # as ADR algorithms will usually only ever lower SF (end devices increase SF if connection is lost)
    #
    # if current spreading factor is not known, do not pass argument at all or pass None

    adr.add_snr_measurement(snr_value, current_sf)


    # when required, retrieve spreading factor and transmission power settings from algorithm

    spreading_factor = adr.spreading_factor
    transmission_power = adr.transmission_power
```
"""

from .algo import ADR, BADR, EADR, GADR, LRADR
from .params import EU863870RegionalParams
