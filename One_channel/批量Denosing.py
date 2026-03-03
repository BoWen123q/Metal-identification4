import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, medfilt, filtfilt
from scipy.ndimage import median_filter
from scipy.stats import norm
import statsmodels.api as sm
from tqdm import tqdm
import pywt
from sklearn.decomposition import PCA, FastICA

def apply_loess_smoothing(data, frac=0.01):
    """
    Apply LOESS smoothing to the data using statsmodels API.
    """
    x = np.arange(len(data))
    smoothed = sm.nonparametric.lowess(data, x, frac=frac, return_sorted=False)
    return smoothed

def apply_median_filter(data, kernel_size=5):
    """
    Apply median filter to the data.
    """
    return medfilt(data, kernel_size=kernel_size)

def add_gaussian_noise(data, mean=0, std=0.1):
    """
    Add Gaussian noise to the data.
    """
    noise = np.random.normal(mean, std, data.shape)
    return data + noise

def apply_kalman_filter(data, process_variance=1e-5, measurement_variance=0.1):
    """
    Apply Kalman filter to the data.

    :param data: Input data array.
    :param process_variance: Process variance.
    :param measurement_variance: Measurement variance.
    :return: Filtered data array.
    """
    n_iter = len(data)
    sz = (n_iter,)  # size of array

    # allocate space for arrays
    xhat = np.zeros(sz)  # a posteri estimate of x
    P = np.zeros(sz)  # a posteri error estimate
    xhatminus = np.zeros(sz)  # a priori estimate of x
    Pminus = np.zeros(sz)  # a priori error estimate
    K = np.zeros(sz)  # gain or blending factor

    # initial guesses
    xhat[0] = data[0]
    P[0] = 1.0

    for k in range(1, n_iter):
        # time update
        xhatminus[k] = xhat[k - 1]
        Pminus[k] = P[k - 1] + process_variance

        # measurement update
        K[k] = Pminus[k] / (Pminus[k] + measurement_variance)
        xhat[k] = xhatminus[k] + K[k] * (data[k] - xhatminus[k])
        P[k] = (1 - K[k]) * Pminus[k]

    return xhat

def apply_wavelet_transform(data, wavelet='db4', level=1, mode='symmetric'):
    """
    Apply wavelet transform and reconstruct the signal.

    :param data: Input data array.
    :param wavelet: Wavelet type (default 'db4').
    :param level: Decomposition level.
    :param mode: Signal extension mode.
    :return: Denoised data array.
    """
    coeffs = pywt.wavedec(data, wavelet, level=level, mode=mode)

    # Thresholding (soft thresholding)
    threshold = np.std(coeffs[-level]) * np.sqrt(2 * np.log(len(data)))
    coeffs_thresholded = [coeffs[0]]  # Approximation coefficients
    for i in range(1, len(coeffs)):
        coeffs_thresholded.append(pywt.threshold(coeffs[i], threshold, mode='soft'))

    # Reconstruct the signal
    denoised_data = pywt.waverec(coeffs_thresholded, wavelet, mode=mode)
    return denoised_data

##行获取
def load_all_data_from_dir(label_dir):
    """
    加载指定目录下所有的CSV文件，组成 list of arrays（每个样本是一个 numpy array）
    支持不等长数据
    """
    data_list = []
    file_names = []

    for file_name in os.listdir(label_dir):
        if file_name.endswith('.csv'):
            file_path = os.path.join(label_dir, file_name)
            try:
                # 读取 CSV 数据
                data = pd.read_csv(file_path, header=None).iloc[0].values
                # 强制转换为 float32
                data = data.astype(np.float32)
                data_list.append(data)
                file_names.append(file_name)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue

    return data_list, file_names  # 返回 list of arrays

def apply_pca_to_batch(data_array, n_components=64):
    """
    对整个 batch 的数据应用 PCA，并返回还原后的数据
    如果 n_components 过大，则自动限制为 min(n_samples, n_features)
    """
    n_samples, n_features = data_array.shape
    max_components = min(n_samples, n_features)

    if n_components > max_components:
        print(f"Warning: n_components={n_components} too large. Setting to {max_components}")
        n_components = max_components

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(data_array)
    reconstructed = pca.inverse_transform(transformed)
    return reconstructed

def apply_ica_to_batch(data_array, n_components=64):
    """
    对整个 batch 的数据应用 ICA，并返回还原后的数据
    如果 n_components 过大，则自动限制为 min(n_samples, n_features)
    """
    n_samples, n_features = data_array.shape
    max_components = min(n_samples, n_features)

    if n_components > max_components:
        print(f"Warning: n_components={n_components} too large. Setting to {max_components}")
        n_components = max_components

    ica = FastICA(n_components=n_components, max_iter=400, tol=0.001, random_state=42)
    transformed = ica.fit_transform(data_array)
    reconstructed = ica.inverse_transform(transformed)
    return reconstructed

def preprocess_data(input_dir, output_dir, methods):
    """
    预处理数据：按 phase -> method -> label 结构组织输出
    支持可变长度数据
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for phase in ['train', 'test']:
        input_phase_dir = os.path.join(input_dir, phase)
        if not os.path.exists(input_phase_dir):
            print(f"Phase directory {input_phase_dir} does not exist. Skipping.")
            continue

        phase_output_dir = os.path.join(output_dir, phase)
        if not os.path.exists(phase_output_dir):
            os.makedirs(phase_output_dir)

        for method_name, method_params_list in methods.items():
            method_phase_dir = os.path.join(phase_output_dir, method_name)
            if not os.path.exists(method_phase_dir):
                os.makedirs(method_phase_dir)

            for label in os.listdir(input_phase_dir):
                input_label_dir = os.path.join(input_phase_dir, label)
                if not os.path.isdir(input_label_dir):
                    continue

                method_label_dir = os.path.join(method_phase_dir, label)
                if not os.path.exists(method_label_dir):
                    os.makedirs(method_label_dir)

                if not os.listdir(input_label_dir):
                    continue

                print(f"[{phase}/{label}] Processing with {method_name}")

                data_array, file_names = load_all_data_from_dir(input_label_dir)
                if len(data_array) == 0:
                    print(f"No valid data in {input_label_dir}")
                    continue

                # 检查数据长度是否一致
                lengths = set(len(d) for d in data_array)
                is_uniform_length = len(lengths) == 1

                processed_arrays = []

                if method_name == 'pca':
                    if not is_uniform_length:
                        print(f"Skipping PCA: Data in {input_label_dir} has inconsistent lengths")
                        continue

                    # 直接转成二维数组 (n_samples, n_features)
                    try:
                        uniform_data = np.array(data_array)  # 注意：这里 data_array 是 list of arrays
                    except ValueError as e:
                        print(f"Failed to convert data to uniform array for PCA: {e}")
                        continue

                    for params in method_params_list:
                        processed_array = apply_pca_to_batch(uniform_data, n_components=params.get('n_components', 1))
                        # 保存每个样本
                        for i, file_name in enumerate(file_names):
                            params_str = '_'.join([f"{k}_{v}" for k, v in params.items()])
                            output_file_name = f"{os.path.splitext(file_name)[0]}_{params_str}.csv"
                            output_file_path = os.path.join(method_label_dir, output_file_name)
                            np.savetxt(output_file_path, processed_array[i], delimiter=',')

                elif method_name == 'ica':
                    if not is_uniform_length:
                        print(f"Skipping ICA: Data in {input_label_dir} has inconsistent lengths")
                        continue

                    try:
                        uniform_data = np.array(data_array)
                    except ValueError as e:
                        print(f"Failed to convert data to uniform array for ICA: {e}")
                        continue

                    for params in method_params_list:
                        processed_array = apply_ica_to_batch(uniform_data, n_components=params.get('n_components', 1))
                        for i, file_name in enumerate(file_names):
                            params_str = '_'.join([f"{k}_{v}" for k, v in params.items()])
                            output_file_name = f"{os.path.splitext(file_name)[0]}_{params_str}.csv"
                            output_file_path = os.path.join(method_label_dir, output_file_name)
                            np.savetxt(output_file_path, processed_array[i], delimiter=',')
                else:
                    for params in method_params_list:
                        temp_processed = []
                        for i, sample in enumerate(data_array):
                            if method_name == 'loess':
                                smoothed = apply_loess_smoothing(sample, frac=params.get('frac', 0.01))
                                temp_processed.append(smoothed)
                            elif method_name == 'median':
                                filtered = apply_median_filter(sample, kernel_size=params.get('kernel_size', 5))
                                temp_processed.append(filtered)
                            elif method_name == 'gaussian':
                                noised = add_gaussian_noise(sample, mean=params.get('mean', 0),
                                                            std=params.get('std', 0.1))
                                temp_processed.append(noised)
                            elif method_name == 'kalman':
                                filtered = apply_kalman_filter(sample,
                                                               process_variance=params.get('process_variance', 1e-5),
                                                               measurement_variance=params.get('measurement_variance',
                                                                                               0.1))
                                temp_processed.append(filtered)
                            elif method_name == 'wavelet':
                                denoised = apply_wavelet_transform(sample,
                                                                   wavelet=params.get('wavelet', 'db4'),
                                                                   level=params.get('level', 1),
                                                                   mode=params.get('mode', 'symmetric'))
                                temp_processed.append(denoised)
                            elif method_name == 'original':
                                temp_processed.append(sample)
                            else:
                                print(f"Method {method_name} not supported.")
                                break
                        processed_arrays = temp_processed

                # 保存每个样本
                for i, file_name in enumerate(file_names):
                    params_str = '_'.join([f"{k}_{v}" for k, v in params.items()])
                    output_file_name = f"{os.path.splitext(file_name)[0]}_{params_str}.csv"
                    output_file_path = os.path.join(method_label_dir, output_file_name)
                    np.savetxt(output_file_path, processed_arrays[i], delimiter=',')

                print(f"Saved {len(file_names)} files to {method_label_dir}")

def batch_preprocess_datasets(base_input_dir, base_output_dir, methods):
    """
    遍历 base_input_dir 下的所有子文件夹，每个作为独立数据集处理。
    每个数据集处理后输出到 base_output_dir 下的同名文件夹中。
    """
    if not os.path.exists(base_output_dir):
        os.makedirs(base_output_dir)

    for dataset_name in os.listdir(base_input_dir):
        input_dataset_path = os.path.join(base_input_dir, dataset_name)
        output_dataset_path = os.path.join(base_output_dir, dataset_name)

        if os.path.isdir(input_dataset_path):
            print(f"\nProcessing dataset: {dataset_name}")
            preprocess_data(
                input_dir=input_dataset_path,
                output_dir=output_dataset_path,
                methods=methods,

            )
        else:
            print(f"Skipping non-directory file: {dataset_name}")

if __name__ == "__main__":
    base_input_directory = r'D:\数据\新UCR传感器数据'
    base_output_directory = r'D:\数据\新UCR传感器数据_run'

    methods = {
        'original': [{}],
        'loess': [{'frac': 0.01}],
        'median': [{'kernel_size': 5}],
        'gaussian': [{'mean': 0, 'std': 0.1}],
        'kalman': [{'process_variance': 1e-5, 'measurement_variance': 0.1}],
        'wavelet': [{'wavelet': 'db4', 'level': 3, 'mode': 'symmetric'}],
        # 'pca': [{'n_components': 10}],
        # 'ica': [{'n_components': 10}],
    }

    batch_preprocess_datasets(
        base_input_dir=base_input_directory,
        base_output_dir=base_output_directory,
        methods=methods
    )

    print("✅ 所有数据集已处理完成！")