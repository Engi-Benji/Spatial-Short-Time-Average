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
from tqdm import tqdm
import pickle


from TDMS_Utilities import get_data
from TDMS_Read import TdmsReader
from filters import filter_waterfall
from SSTA import ssta, plot_mask
from clustering import cluster_association

def processing_pipeline(
    data,
    classification_net,
    fs,
    highcut,
    lowcut,
    threshold,
    num,
    window_height,
    window_width,
    active_events,
    interval_samples,
    verbose: bool = False
):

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

    if verbose:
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

    valid = SSTA_Points[0] >= (num)

    if np.shape(data)[0] == interval_samples * 2:
        SSTA_Points = (
            SSTA_Points[0][valid],
            SSTA_Points[1][valid]
        )
    else:
        SSTA_Points = (
            SSTA_Points[0][valid] - (num + 1),
            SSTA_Points[1][valid]
        )

    if verbose:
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

    if verbose:
        print(f"Point Preparation: {perf_counter() - t0:.3f} s")
        print(f"Detection Points: {len(point_data)}")

    if len(point_data) != 0:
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

        if verbose:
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

            if l == -1:
                continue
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

        if verbose:
            print(f"Cluster Extraction: {perf_counter() - t0:.3f} s")

        # -------------------------
        # Association
        # -------------------------
        t0 = perf_counter()

        # merge the new local events
        events = cluster_association(
            deepcopy(cluster_info),
            0.25,
            20,
            1000,
            -1,
            100,
            -1,
            1000
        )

        # ymin, ymax, xmin, xmax, points
        for event in active_events:
            event[0] -= interval_samples
            event[1] -= interval_samples

        # bounds = 1000
        # fig, ax = plt.subplots()
        # img1 = ax.imshow(data, aspect='auto', interpolation='none', vmin=-bounds, vmax=bounds)
        # #ax.set_xlim(1200, 1500)
        # plt.ylabel('Time (seconds)')
        # plt.xlabel('Distance (Channels)')
        # img1.set_cmap(cm.get_cmap('bwr'))
        # fig.colorbar(img1, label= "Nano Strain per Second [nm/m/s]")

        # rects = []
        # for c in events:
        #     rect = patches.Rectangle((c[2], c[0]), c[3] - c[2], (c[1] - c[0]), linewidth=3, edgecolor="black", facecolor='none')
        #     rects.append(rect)

        # for c in active_events:
        #     rect = patches.Rectangle((c[2], c[0]), c[3] - c[2], (c[1] - c[0]), linewidth=1, edgecolor="red", facecolor='none')
        #     rects.append(rect)


        # for rect in rects:
        #     ax.add_patch(rect)

        # plt.show(block=True)
        # plt.close()

        MAX_TIME_SIZE = 2000      # samples
        MAX_CHANNEL_SIZE = 100    # channels

        for event in events:

            merged = False

            for i, active in enumerate(active_events):

                time_overlap = (
                    event[0] <= active[1] + 125
                    and
                    event[1] >= active[0] - 125
                )

                channel_overlap = (
                    event[2] <= active[3] + 10
                    and
                    event[3] >= active[2] - 10
                )

                if time_overlap and channel_overlap:

                    new_ymin = min(active[0], event[0])
                    new_ymax = max(active[1], event[1])

                    new_xmin = min(active[2], event[2])
                    new_xmax = max(active[3], event[3])

                    new_height = new_ymax - new_ymin
                    new_width = new_xmax - new_xmin

                    if (
                        new_height > MAX_TIME_SIZE
                        or
                        new_width > MAX_CHANNEL_SIZE
                    ):
                        active_events.pop(i)
                        merged = True
                        break

                    active_events[i] = [
                        new_ymin,
                        new_ymax,
                        new_xmin,
                        new_xmax,
                        active[4] + event[4]
                    ]

                    merged = True
                    break

            if not merged:

                active_events.append(event)

    completed_events = []
    remaining_events = []

    for event in active_events:
        if event[1] < interval_samples:

            completed_events.append(event)

        else:

            remaining_events.append(event)

    active_events = remaining_events

    if verbose:
        print(f"Association: {perf_counter() - t0:.3f} s")


    # bounds = 1000
    # fig, ax = plt.subplots(figsize=(14, 8))
    # img1 = ax.imshow(data, aspect='auto', interpolation='none', vmin=-bounds, vmax=bounds)
    # plt.ylabel('Time (seconds)')
    # plt.xlabel('Distance (Channels)')
    # img1.set_cmap(cm.get_cmap('bwr'))
    # fig.colorbar(img1, label= "Nano Strain per Second [nm/m/s]")

    # rects = []
    # rects = []
    # for c in events:
    #     rect = patches.Rectangle((c[2], c[0]), c[3] - c[2], (c[1] - c[0]), linewidth=4, edgecolor="black", facecolor='none')
    #     rects.append(rect)

    # for c in active_events:
    #     rect = patches.Rectangle((c[2], c[0]), c[3] - c[2], (c[1] - c[0]), linewidth=2, edgecolor="red", facecolor='none')
    #     rects.append(rect)

    # for c in completed_events:
    #     rect = patches.Rectangle((c[2], c[0]), c[3] - c[2], (c[1] - c[0]), linewidth=2, edgecolor="green", facecolor='none')
    #     rects.append(rect)


    # for rect in rects:
    #     ax.add_patch(rect)

    # plt.show(block=True)
    # plt.close()

    # -------------------------
        # Classification
    # -------------------------
    t0 = perf_counter()

    if np.shape(data)[0] == interval_samples * 2:
        processing_data = data
    else:
        processing_data = data[num + 1:]

    cnn_windows = []
    locations = []
    for event in completed_events:
        sample_midp = int(event[0] + int((event[1] - event[0])/2))
        channel_midp = int(event[2] + int((event[3] - event[2])/2))

        w = processing_data[(sample_midp - int(window_height/2)):(sample_midp + int(window_height/2) + 1), (channel_midp - int(window_width/2)):(channel_midp + int(window_width/2) + 1)]
        cnn_windows.append(w)
        locations.append([channel_midp, sample_midp])

    window_height += 1
    window_width += 1

    predictions = []
    if not len(cnn_windows) == 0:

        # ensure shape format
        temp_cnn_windows = []
        temp_locations = []
        for w, l in zip(cnn_windows, locations):
            # fig, ax = plt.subplots()
            # img1 = ax.imshow(w, aspect='auto', interpolation='none')
            # img1.set_cmap(cm.get_cmap('bwr'))

            if np.shape(w)[0] == window_height and np.shape(w)[1] == window_width:
                temp_cnn_windows.append(w)
                temp_locations.append(l)
            #     plt.title(f"Good")
            # else:
            #     plt.title(f"bad")

            # plt.show(block=True)
            # plt.close()

        cnn_windows = np.array(temp_cnn_windows)
        locations = temp_locations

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

        predictions = []
        index = 0
        with torch.no_grad():
            for batch in test_loader:

                x = batch[0]
                outputs = classification_net(x)
                _, predicted = torch.max(outputs.data, 1)
                predictions.append(predicted.item())
                locations[index].append(predicted.item())
                index += 1

                # for 2 classes: 0 = Cracking, 1 = Other
                # for w, p in zip(x, predicted):

                #     if p.item() == 0:
                #         w_img = w.squeeze(0).cpu().numpy()
                        
                #         fig, ax = plt.subplots()
                #         img1 = ax.imshow(w_img, aspect='auto', interpolation='none')
                #         img1.set_cmap(cm.get_cmap('bwr'))
                #         plt.title(f"Predicted Class: {p.item()}")
                #         plt.show(block=True)
                #         plt.close()

    if verbose:
        print(f"Classification: {perf_counter() - t0:.3f} s")
                        
        # -------------------------
        # Total
        # -------------------------
        # Active shows the events from the current window that could still overlap in the next
        # Complete events are not in the next overlap and are ready for processing
        print(f"Events Found:")
        print(f"    - Active: {len(active_events)}")
        print(f"    - Complete: {len(completed_events)}")
        print(f"{predictions}")
        print("-" * 50)
        print(f"TOTAL PIPELINE: {perf_counter() - pipeline_start:.3f} s")
        print("-" * 50)

    return active_events, locations


def pipeline_loader(folder_location,
    classification_net,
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
    window_height,
    window_width,
    threshold,
    save_folder,
    verbose: bool = False):

    # Data Loader - Best Time: 

    file_array = sorted(os.listdir(folder_location))

    # 50% overlap between the sampled durations
    interval = int(processing_duration * 0.5)
    interval_samples = interval * fs
    window_start_sample = 0

    active_events = []
    data = None

    full_classified_events = []
    for i, file in enumerate(
        tqdm(
            file_array,
            desc="Files",
            unit="file",
            disable = verbose
        )
    ):
        tdms = TdmsReader(f'{folder_location}{file}')
        if i == 0 and processing_duration == duration:
                # get_data(tdms, first_chan=-1, last_chan=-1, first_sample=-1, last_sample=-1, spacing=-1)

                t0 = perf_counter()
                data = get_data(tdms, start_channel, end_channel, native_spacing = native_channel_spacing, spacing = channel_spacing)
                if verbose:
                    print(f"TDMS Read: {perf_counter() - t0:.3f} s")
                
                active_events, full_classified_events = (
                    processing_pipeline(
                        data,
                        classification_net,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_height,
                        window_width,
                        active_events,
                        interval_samples,
                        verbose
                    )
                )

        elif i == 0 and processing_duration != duration:

            t0 = perf_counter()
            data = get_data(tdms, start_channel, end_channel, 0, (processing_duration * fs), native_spacing = native_channel_spacing, spacing = channel_spacing)
            if verbose:
                print(f"TDMS Read: {perf_counter() - t0:.3f} s")
            file_read_length = int(np.shape(np.array(data))[0]/fs)

            active_events, full_classified_events = (
                processing_pipeline(
                    data,
                    classification_net,
                    fs,
                    highcut,
                    lowcut,
                    threshold,
                    num,
                    window_height,
                    window_width,
                    active_events,
                    interval_samples,
                    verbose
                )
            )


            while file_read_length < duration:
                
                new_data = get_data(tdms, 
                                start_channel, 
                                end_channel, 
                                file_read_length * fs, 
                                (file_read_length + interval) * fs, 
                                native_spacing= native_channel_spacing, 
                                spacing = channel_spacing
                                )

                t0 = perf_counter()
                data = np.append(data[-(interval_samples + num)::], new_data, axis=0)
                
                if verbose:
                    print(f"Window Update: {perf_counter() - t0:.3f} s")

                file_read_length += interval
                window_start_sample += (
                    interval * fs
                )
                
                # save when we have a full file and clear the array
                if (window_start_sample % (duration * fs)) == 0:
                    t0 = perf_counter()

                    with open(f"{save_folder}/{file_array[i-1]}", "wb") as fp:  # Pickling
                                    pickle.dump(full_classified_events, fp)

                    full_classified_events = []

                    if verbose:
                        print(f"Window Saved: {perf_counter() - t0:.3f} s")

                active_events, classified_events = (
                    processing_pipeline(
                        data,
                        classification_net,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_height,
                        window_width,
                        active_events,
                        interval_samples,
                        verbose
                    )
                )

                offset = window_start_sample % (duration * fs)
                for event in classified_events:
                    event[1] += offset

                full_classified_events.extend(classified_events)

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
                data = np.append(data[-(interval_samples + num)::], new_data, axis=0)
                
                if verbose:
                    print(f"Window Update: {perf_counter() - t0:.3f} s")

                file_read_length += interval
                window_start_sample += (
                    interval * fs
                )


                # save when we have a full file and clear the array
                if (window_start_sample % (duration * fs)) == 0:
                    t0 = perf_counter()

                    with open(f"{save_folder}/{file_array[i-1]}", "wb") as fp:  # Pickling
                                    pickle.dump(full_classified_events, fp)

                    full_classified_events = []

                    if verbose:
                        print(f"Window Saved: {perf_counter() - t0:.3f} s")

                active_events, classified_events = (
                    processing_pipeline(
                        data,
                        classification_net,
                        fs,
                        highcut,
                        lowcut,
                        threshold,
                        num,
                        window_height,
                        window_width,
                        active_events,
                        interval_samples,
                        verbose
                    )
                )

                offset = window_start_sample % (duration * fs)
                for event in classified_events:
                    event[1] += offset

                full_classified_events.extend(classified_events)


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

    # CNN window size
    window_height = 240
    window_width = 40

    # load the CNN Model
    classification_net = darknet53(2)
    classification_net.load_state_dict(torch.load("D:/models/160x240_raw_1m_upsampled.pth", map_location=torch.device('cpu')))
    classification_net.eval()

    # save location for extracted data
    save_folder = 'D:/Model Classification Test/160x240_raw_1m'

    pipeline_loader(
         folder_location, 
         classification_net, 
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
         window_height,
         window_width, 
         threshold, 
         save_folder
         )
         