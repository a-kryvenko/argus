"""Numeric prediction columns used for inference output and evaluation."""
FAST_L1_ARTIFACT = 'kp_ap_fast_l1'
FAST_BT_ARTIFACT = 'bt_fast_l1'
FAST_SPEED_ARTIFACT = 'speed_fast_l1'

FAST_L1_COLUMNS = ('p_kp_ge_4', 'p_kp_ge_5', 'p_kp_ge_6', 'ap_q10', 'ap_q50', 'ap_q90')
FAST_BT_COLUMNS = ('p_bt_ge_5', 'p_bt_ge_10', 'p_bt_ge_15')
FAST_BS_COLUMNS = ('p_bs_ge_5', 'p_bs_ge_10', 'p_bs_ge_15')
PREDICTION_COLUMNS = {
    'solar_wind_events': ('event_count', 'detection_count'),
    **{name: tuple(f'{prefix}_q{q}' for q in (10, 50, 90)) for name, prefix in (
        ('plasma_speed_quantile', 'v'), ('plasma_density_quantile', 'n'), ('plasma_temperature_quantile', 't'),
        ('ap_quantile', 'ap'), ('dst_quantile', 'dst'), ('f10_7_quantile', 'f107'),
        ('s10_quantile', 's10'), ('m10_quantile', 'm10'), ('y10_quantile', 'y10'))},
    **{name: tuple(f'p_{prefix}_ge_{threshold}' for threshold in thresholds) for name, prefix, thresholds in (
        ('plasma_speed_threshold', 'v', (450, 500, 600)), ('kp_threshold', 'kp', (4, 5, 6)),
        ('hmf_total_threshold', 'bt', (5, 10, 15)), ('hmf_southward_threshold', 'bs', (5, 10, 15)))},
    'atmospheric_density': ('altitude_km', 'latitude_deg', 'rho_kg_m3', 'rho_lon_p10_kg_m3', 'rho_lon_p90_kg_m3'),
    FAST_L1_ARTIFACT: FAST_L1_COLUMNS,
    FAST_BT_ARTIFACT: FAST_BT_COLUMNS,
    FAST_SPEED_ARTIFACT: ('v_point',),
}
