import os
import pickle
import random
from tqdm import tqdm
from matplotlib import pyplot as plt
from matplotlib import colormaps as cm
from matplotlib.patches import Rectangle

from TDMS_Read import TdmsReader
from TDMS_Utilities import get_data


def simple_location_graph(save_folder):
    files = sorted(os.listdir(save_folder))
    
    count_c = 0
    count_o = 0

    file_start_time = 0

    x_c = []
    y_c = []

    x_o = []
    y_o = []

    for file in tqdm(files, desc="Files", unit="file"):
        with open(f"{save_folder}/{file}", "rb") as fp:  # Pickling
            window_import = pickle.load(fp)


        for window in window_import:
            # plotting code here for points
            if window[2] == 0:
                count_c += 1
                x_c.append(window[0])
                y_c.append(window[1] + file_start_time)
            else:
                count_o += 1
                x_o.append(window[0])
                y_o.append(window[1] + file_start_time)

        file_start_time += 10000

    plt.figure(figsize=(12, 8))

    plt.scatter(
        x_o,
        y_o,
        s=2,
        c='red',
        label='Other'
    )

    plt.scatter(
        x_c,
        y_c,
        s=2,
        c='blue',
        label='Class 0'
    )

    plt.xlabel("window[0]")
    plt.ylabel("window[1] + file_start_time")
    plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    plt.grid(True, alpha=0.3)
    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.show()

    print(count_c)
    print(count_o)

def sample_classifications(save_folder, n_samples=100):

    event_files = sorted(os.listdir(save_folder))

    class_0 = []
    class_other = []

    for event_file in event_files:

        with open(os.path.join(save_folder, event_file), "rb") as fp:
            windows = pickle.load(fp)

        for w in windows:
            if w[2] == 0:
                class_0.append((event_file, w))
            else:
                class_other.append((event_file, w))

    samples_0 = random.sample(
        class_0,
        min(n_samples // 2, len(class_0))
    )

    samples_other = random.sample(
        class_other,
        min(n_samples // 2, len(class_other))
    )

    return samples_0 + samples_other 

def observbed_accuracy_calculator(event_folder, tdms_folder):

    samples = sample_classifications(event_folder, n_samples=200)

    correct = 0
    total = 0

    for tdms_file, window in samples:

        # where is the event [x, y, l]
        start_channel = int(1650)
        end_channel = int(8650)

        # Load corresponding TDMS section
        tdms = TdmsReader(f'{tdms_folder}{tdms_file}')
        new_data = get_data(tdms, 
                start_channel, 
                end_channel,
                native_spacing = 0.25, 
                spacing = 1
            )

        bounds = 1000

        x_centre = int(window[0])
        y_centre = int(window[1])

        width = 40
        height = 120

        # Crop bounds
        x_min = max(0, x_centre - width // 2)
        x_max = min(new_data.shape[1], x_centre + width // 2)

        y_min = max(0, y_centre - height // 2)
        y_max = min(new_data.shape[0], y_centre + height // 2)

        zoom_data = new_data[y_min:y_max, x_min:x_max]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # ---- Full image ----
        img1 = ax1.imshow(new_data,
                        aspect='auto',
                        interpolation='none',
                        cmap='bwr', vmin = -bounds, vmax = bounds)

        rect = Rectangle(
            (x_centre - width/2, y_centre - height/2),
            width,
            height,
            linewidth=2,
            edgecolor='black',
            facecolor='none'
        )
        ax1.add_patch(rect)

        ax1.set_title("Full DAS Image")

        # ---- Zoomed image ----
        img2 = ax2.imshow(zoom_data,
                        aspect='auto',
                        interpolation='none',
                        cmap='bwr', vmin = -bounds, vmax = bounds)

        ax2.set_title(
            f"Zoom: ({x_centre}, {y_centre})\nClass: {window[2]}"
        )

        plt.tight_layout()
        plt.show(block=True)
        plt.close()

        # Show predicted class

        print(f"Predicted class: {window[2]}")

        result = input("Correct? (y/n): ")

        total += 1

        if result.lower() == "y":
            correct += 1

    observed_accuracy = correct / total

    print(f"Observed accuracy = {observed_accuracy:.3f}")

if __name__ == "__main__":

    num = 0

    # # save location for extracted data
    save_folder = 'D:/Model Classification Test/160x240_raw_1m_upsampled'
    tdms_folder = 'D:/Full Pipeline Test Data/'

    event_files = sorted(os.listdir(save_folder))

    with open(os.path.join(save_folder, event_files[num]), "rb") as fp:
        windows = pickle.load(fp)

    start_channel = int(1650)
    end_channel = int(8650)

    # Load corresponding TDMS section
    tdms = TdmsReader(f'{tdms_folder}{event_files[num]}')
    new_data = get_data(tdms, 
            start_channel, 
            end_channel,
            native_spacing = 0.25, 
            spacing = 1
        )

    # Plot DAS image
    fig, ax = plt.subplots(figsize=(14, 8))

    img = ax.imshow(
        new_data,
        aspect="auto",
        interpolation="none",
        cmap="bwr",
        vmin=-1000,
        vmax = 1000
    )

    # plt.xlim(350, 400)
    # plt.ylim(7000, 5000)

    # Extract event positions
    xs = [event[0] for event in windows]
    ys = [event[1] for event in windows]
    labels = [event[2] for event in windows]

    # Plot events
    scatter = ax.scatter(
        xs,
        ys,
        c=labels,
        cmap="Pastel1",
        s=40,
        edgecolors="black",
        linewidths=0.5
    )

    ax.set_xlabel("Time Sample")
    ax.set_ylabel("Channel")
    ax.set_title("Detected Events")

    plt.tight_layout()
    plt.show(block = True)

    # observbed_accuracy_calculator(save_folder, tdms_folder)
    # simple_location_graph(save_folder)


    