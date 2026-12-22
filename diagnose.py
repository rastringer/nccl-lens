"""Tier-1 attribution: who arrived late, and did that explain the excess?

For each collective iteration, on a shared clock:

    median_arrival = median(t_arrive over ranks)
    arrival_skew   = max(t_arrive) - median_arrival
    T_end          = max(t_end)
    service        = T_end - max(t_arrive)          # duration once the last rank was ready
    service_excess = service - baseline
    total_excess   = arrival_skew + service_excess

If the excess is explained by arrival skew, the rank that arrived last is
blamed (it waits least *because* it arrived last). If everyone arrived
together but service is slow, tier-1 evidence cannot name a rank, so no rank
is blamed. Mixed iterations blame the late arrival but keep both components
visible.
"""