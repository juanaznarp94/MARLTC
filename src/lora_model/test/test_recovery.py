def print_info(adr_ack_cnt, sf, tp):
    print(f"{adr_ack_cnt}:\tSF={sf}\tTP={tp}")


adr_ack_limit = 64
adr_ack_delay = 32

sf = 10
tp = 0

max_sf = 12
max_tp = 16

for cnt in range(0, adr_ack_limit + (1 + max_sf - sf) * adr_ack_delay + 1):

    recovery_mask_tp = cnt == adr_ack_limit + adr_ack_delay
    if recovery_mask_tp:
        tp = max_tp

    recovery_mask_sf = ((cnt - adr_ack_limit) % adr_ack_delay == 0) and (
        cnt - adr_ack_limit - adr_ack_delay > 0
    )
    if recovery_mask_sf:
        sf = min(sf + 1, max_sf)

    print_info(cnt, sf, tp)
