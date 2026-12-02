import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # save location for extracted data
    save_folder = 'D:/pipeline_test_export'
    files = os.listdir(save_folder)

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