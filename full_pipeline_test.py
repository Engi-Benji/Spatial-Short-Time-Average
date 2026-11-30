import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import patches
from matplotlib import colormaps as cm
from copy import deepcopy
from sklearn.cluster import HDBSCAN
import fast_hdbscan
from time import perf_counter
import torch
from torch.utils.data import DataLoader, TensorDataset
from PyTorch_Darknet53_master.model import darknet53


from TDMS_Utilities import get_data
from TDMS_Read import TdmsReader
from filters import filter_waterfall
from SSTA import ssta
from clustering import cluster_association

def processing_pipeline(
    data,
    fs,
    highcut,
    lowcut,
    threshold,
    num,
    window_start_sample,
    active_events
):

    # load the CNN Model
    classification_net = darknet53(2)
    classification_net.load_state_dict(torch.load("D:/models/80x120_augmentedtesting_1mspacing_2classes.pth", map_location=torch.device('cpu')))
    classification_net.eval()

    pipeline_start = perf_counter()

    # -------------------------
    # Filtering
    # -------------------------
    t0 = perf_counter()

    data = data.astype(np.float32, copy=False)
    filtered_data = filter_waterfall(
        data,
        fs,
        lowcut=lowcut,
        highcut=highcut
    )

    print(f"Filtering: {perf_counter() - t0:.3f} s")

    # -------------------------
    # SSTA
    # -------------------------
    t0 = perf_counter()

    mask = ssta(
        filtered_data,
        thresh=threshold,
        num=num
    )

    SSTA_Points = np.nonzero(mask)

    print(f"SSTA: {perf_counter() - t0:.3f} s")

    # -------------------------
    # HDBSCAN Setup
    # -------------------------
    t0 = perf_counter()

    point_data = np.column_stack(
        (
            SSTA_Points[1],
            SSTA_Points[0]
        )
    )

    print(f"Point Preparation: {perf_counter() - t0:.3f} s")
    print(f"Detection Points: {len(point_data)}")

    # -------------------------
    # HDBSCAN
    # -------------------------
    t0 = perf_counter()

    hdb = fast_hdbscan.HDBSCAN(
        min_cluster_size=4,
        min_samples=None
        # copy=False,
        # n_jobs=-1
    )

    clusters = hdb.fit_predict(point_data)

    print(f"HDBSCAN: {perf_counter() - t0:.3f} s")

    # -------------------------
    # Cluster Extraction
    # -------------------------
    t0 = perf_counter()

    cluster_vals = []

    for i in range(0, max(clusters) + 1):
        cluster_vals.append([])

    tx = np.transpose(SSTA_Points)

    for point, l in zip(tx, hdb.labels_):
        cluster_vals[l].append(point)

    cluster_info = []

    for c in cluster_vals:

        c = np.transpose(c)

        info = []

        info.append(np.min(c[0]))
        info.append(np.max(c[0]))

        info.append(np.min(c[1]))
        info.append(np.max(c[1]))

        info.append(np.shape(c)[1])

        cluster_info.append(info)

    print(f"Cluster Extraction: {perf_counter() - t0:.3f} s")

    # -------------------------
    # Association
    # -------------------------
    t0 = perf_counter()

    events = cluster_association(
        deepcopy(cluster_info),
        0.25,
        10,
        1000,
        -1,
        100,
        -1,
        1000
    )

    for event in events:
        event[0] += window_start_sample
        event[1] += window_start_sample

    for event in events:

        merged = False

        for i, active in enumerate(active_events):

            time_overlap = (
                event[0] <= active[1] + 250
                and
                event[1] >= active[0] - 250
            )

            channel_overlap = (
                event[2] <= active[3] + 10
                and
                event[3] >= active[2] - 10
            )

            if time_overlap and channel_overlap:

                active_events[i] = [

                    min(active[0], event[0]),
                    max(active[1], event[1]),

                    min(active[2], event[2]),
                    max(active[3], event[3]),

                    active[4] + event[4]

                ]

                merged = True
                break

        if not merged:

            active_events.append(event)

    completed_events = []
    remaining_events = []

    for event in active_events:
        if event[1] < (window_start_sample - 250):

            completed_events.append(event)

        else:

            remaining_events.append(event)

    active_events = remaining_events


    print(f"Association: {perf_counter() - t0:.3f} s")

    # -------------------------
        # Classification
    # -------------------------
    t0 = perf_counter()

    window_height = 120
    window_width = 20

    cnn_windows = []
    for event in completed_events:
        sample_midp = int(event[0] + int((event[1] - event[0])/2))
        channel_midp = int(event[2] + int((event[3] - event[2])/2))

        w = data[(sample_midp - int(window_height/2)):(sample_midp + int(window_height/2) + 1), (channel_midp - int(window_width/2)):(channel_midp + int(window_width/2) + 1)]
        cnn_windows.append(w)

    window_height += 1
    window_width += 1

    predicted = None
    if not len(cnn_windows) == 0:

        # ensure shape format
        temp_cnn_windows = []
        for w in cnn_windows:
            if np.shape(w)[0] == window_height and np.shape(w)[1] == window_width:
                temp_cnn_windows.append(w)

        cnn_windows = np.array(temp_cnn_windows)

        # normalise the window values
        cnn_windows_normalised = []
        for w in cnn_windows:

            minVal = w.min()
            maxVal = w.max()

            w_normalised = (((w - minVal) / (maxVal - minVal)) - 0.5) * 2
            cnn_windows_normalised.append(w_normalised)

        cnn_windows_normalised = np.array(cnn_windows_normalised)

        # reformat for use with pytorch
        cnn_windows_normalised_reshaped = np.array(cnn_windows_normalised).astype(np.float32)
        cnn_windows_normalised_reshaped = cnn_windows_normalised_reshaped.reshape(-1, 1, window_height, window_width)

        test_dataset = TensorDataset(torch.from_numpy(cnn_windows_normalised_reshaped))
        test_loader = DataLoader(test_dataset, shuffle=False)

        with torch.no_grad():
            for batch in test_loader:

                x = batch[0]
                outputs = classification_net(x)
                _, predicted = torch.max(outputs.data, 1)

                # for 2 classes: 0 = Cracking, 1 = Other
                # for w, p in zip(x, predicted):
                #     w_img = w.squeeze(0).cpu().numpy()
                    
                #     fig, ax = plt.subplots()
                #     img1 = ax.imshow(w_img, aspect='auto', interpolation='none')
                #     img1.set_cmap(cm.get_cmap('bwr'))
                #     plt.title(f"Predicted Class: {p.item()}")
                #     plt.show(block=True)
                #     plt.close()

    print(f"Classification: {perf_counter() - t0:.3f} s")
                    
    # -------------------------
    # Total
    # -------------------------
    # Active shows the events from the current window that could still overlap in the next
    # Complete events are not in the next overlap and are ready for processing
    print(f"Events Found:")
    print(f"    - Active: {len(active_events)}")
    print(f"    - Complete: {len(completed_events)}")
    print("-" * 50)
    print(f"TOTAL PIPELINE: {perf_counter() - pipeline_start:.3f} s")
    print("-" * 50)

    return active_events


def pipeline_loader(folder_location,
    duration,
    native_channel_spacing,
    fs,
    start_channel,
    end_channel,
    channel_spacing,
    processing_duration,
    highcut,
    lowcut,
    num,
    threshold):

    # Data Loader - Best Time: 

    file_array = sorted(os.listdir(folder_location))[0:3]

    # 50% overlap between the sampled durations
    interval = int(processing_duration * 0.5)
    interval_samples = interval * fs
    window_start_sample = 0

    active_events = []
    file_length = None
    data = None
    for i, file in enumerate(file_array):
        tdms = TdmsReader(f'{folder_location}{file}')
        if i == 0 and processing_duration == duration:
                # get_data(tdms, first_chan=-1, last_chan=-1, first_sample=-1, last_sample=-1, spacing=-1)

                t0 = perf_counter()
                data = get_data(tdms, start_channel, end_channel, native_spacing = native_channel_spacing, spacing = channel_spacing)
                print(f"TDMS Read: {perf_counter() - t0:.3f} s")
                
                active_events = (
                    processing_pipeline(
                        data,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_start_sample,
                        active_events
                    )
                )

        elif i == 0 and processing_duration != duration:

            t0 = perf_counter()
            data = get_data(tdms, start_channel, end_channel, 0, (processing_duration * fs) - 1, native_spacing = native_channel_spacing, spacing = channel_spacing)
            print(f"TDMS Read: {perf_counter() - t0:.3f} s")
            file_read_length = int(np.shape(np.array(data))[0]/fs)

            active_events = (
                processing_pipeline(
                    data,
                    fs,
                    highcut,
                    lowcut,
                    threshold,
                    num,
                    window_start_sample,
                    active_events
                )
            )

            while file_read_length != duration:
                
                new_data = get_data(tdms, 
                                start_channel, 
                                end_channel, 
                                file_read_length * fs, 
                                (file_read_length + interval) * fs, 
                                native_spacing= native_channel_spacing, 
                                spacing = channel_spacing
                                )

                t0 = perf_counter()
                data = np.append(data[((interval * fs) + 1)::], new_data, axis=0)
                print(f"Window Update: {perf_counter() - t0:.3f} s")

                file_read_length += interval
                window_start_sample += (
                    interval * fs
                )

                active_events = (
                    processing_pipeline(
                        data,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_start_sample,
                        active_events
                    )
                )

        else:
            file_read_length = 0
            while file_read_length != duration:
                
                new_data = get_data(tdms, 
                                start_channel, 
                                end_channel, 
                                file_read_length * fs, 
                                (file_read_length + interval) * fs, 
                                native_spacing= native_channel_spacing, 
                                spacing = channel_spacing
                                )

                t0 = perf_counter()
                data = np.append(data[((interval * fs) + 1)::], new_data, axis=0)
                print(f"Window Update: {perf_counter() - t0:.3f} s")

                file_read_length += interval
                window_start_sample += (
                    interval * fs
                )

                active_events = (
                    processing_pipeline(
                        data,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_start_sample,
                        active_events
                    )
                )


if __name__ == "__main__":
    # important parameters
    # folder_location = 'D:/1000Hz Data/FDay/'
    folder_location = 'D:/Full Pipeline Test Data/'

    # recording propeties
    duration = 10
    native_channel_spacing = 0.25
    fs = 1000

    # muting and spacing
    start_channel = int(1650)
    end_channel = int(8650)
    channel_spacing = 1

    # processing duration 
    processing_duration = 10

    # filtering
    highcut = -1
    lowcut = 100

    # SSTA
    num = 5
    threshold = 8

    pipeline_loader(folder_location, duration, native_channel_spacing, fs, start_channel, end_channel, channel_spacing, processing_duration, highcut, lowcut, num, threshold)