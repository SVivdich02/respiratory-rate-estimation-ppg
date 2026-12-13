# import neurokit2 as nk
# import numpy as np
# import pandas as pd
#
# from constants import MPU_CHANNELS
# from preprocessing.preprocessing import resample_to_uniform, bandpass_filter, trim_edges, normalize
# from preprocessing.extract_windows import extract_windows, plot_all_windows
# from utils.session_io import load_session
#
#
# def estimate_quality(df, channels: list[str], fs=100.0):
#     for channel in channels:
#         channel_clean = df[channel].to_numpy()
#
#         df[f"{channel}_quality"] = nk.rsp_quality(
#             channel_clean,
#             sampling_rate=fs,
#             method="templatematch",
#         )
#
#     return df
#
#
# def compare_channels_mpu(session_number):
#     window_length = 60
#     _, df_mpu = load_session(session_number)
#
#     # todo Sofia
#     # df_mpu["a"] = np.sqrt(df_mpu["a_x"]**2+df_mpu["a_y"]**2+df_mpu["a_z"]**2)
#
#     df_mpu = resample_to_uniform(df_mpu, MPU_CHANNELS)
#     df_mpu = bandpass_filter(df_mpu, MPU_CHANNELS, lowcut=0.1, highcut=0.5)
#     df_mpu = trim_edges(df_mpu)
#     df_mpu = normalize(df_mpu, MPU_CHANNELS)
#     df_mpu = estimate_quality(df_mpu, MPU_CHANNELS)
#
#     rows = []
#
#     for channel in MPU_CHANNELS:
#         windows = extract_windows(
#             df=df_mpu,
#             channel=channel,
#             time_column="t_s",
#             window_length=window_length,
#             window_overlap=0.1,
#             sampling_rate=100,
#             use_nk_clean=False,
#         )
#
#         means = [w.mean_quality for w in windows]
#         stds = [w.std_quality for w in windows]
#         n_peaks = [len(w.peaks) for w in windows]
#         n_troughs = [len(w.troughs) for w in windows]
#         rr = [len(w.peaks) * (60.0 / window_length) for w in windows]
#
#         rows.append(
#             {
#                 "channel": channel,
#                 "n_windows": len(windows),
#                 "quality_mean": float(np.mean(means)),
#                 "quality_std": float(np.std(stds)),
#                 "n_peaks": int(np.sum(n_peaks)),
#                 "n_peaks_per_w_mean": float(np.mean(n_peaks)),
#                 "n_troughs": int(np.sum(n_troughs)),
#                 "n_troughs_per_w_mean": float(np.mean(n_troughs)),
#                 "rr_mean": float(np.mean(rr)),
#             }
#         )
#
#         plot_all_windows(
#             df=df_mpu,
#             session_number=session_number,
#             channel=channel,
#             time_column="t_s",
#             windows=windows,
#             output_html=f"experiment/session_{session_number}_{channel}_windows.html",
#             bad_quality_threshold=0.95
#         )
#
#     summary = pd.DataFrame(rows)
#     if not summary.empty:
#         summary = summary.sort_values(by=["quality_mean", "n_peaks"], ascending=[False, False]).reset_index(drop=True)
#     print(summary.to_string(index=False))
