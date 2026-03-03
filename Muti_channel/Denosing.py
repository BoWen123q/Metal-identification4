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

# ====== 多通道通用装饰器 ======
def apply_per_channel(func):
    def wrapper(signal, *args, **kwargs):
        result = np.zeros_like(signal)
        for i in range(signal.shape[1]):  # 遍历 12 个导联
            result[:, i] = func(signal[:, i], *args, **kwargs)
        return result
    return wrapper

# ====== 信号处理方法 ======

@apply_per_channel
def apply_loess_smoothing(data, frac=0.01):
    x = np.arange(len(data))
    smoothed = sm.nonparametric.lowess(data, x, frac=frac, return_sorted=False)
    return smoothed


@apply_per_channel
def apply_median_filter(data, kernel_size=5):
    return medfilt(data, kernel_size=kernel_size)


@apply_per_channel
def add_gaussian_noise(data, mean=0, std=0.1):
    noise = np.random.normal(mean, std, data.shape)
    return data + noise


@apply_per_channel
def apply_kalman_filter(data, process_variance=1e-5, measurement_variance=0.1):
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


@apply_per_channel
def apply_wavelet_transform(data, wavelet='db4', level=1, mode='symmetric'):
    coeffs = pywt.wavedec(data, wavelet, level=level, mode=mode)

    # Thresholding (soft thresholding)
    threshold = np.std(coeffs[-level]) * np.sqrt(2 * np.log(len(data)))
    coeffs_thresholded = [coeffs[0]]  # Approximation coefficients
    for i in range(1, len(coeffs)):
        coeffs_thresholded.append(pywt.threshold(coeffs[i], threshold, mode='soft'))

    # Reconstruct the signal
    denoised_data = pywt.waverec(coeffs_thresholded, wavelet, mode=mode)
    return denoised_data


# ====== 加载函数 ======
def load_all_data_from_dir(label_dir, expected_shape=(12, 1024)):
    """
    加载指定目录下所有的CSV文件，组成三维数组 (n_samples, 12, 1024)
    """
    data_list = []
    file_names = []

    for file_name in os.listdir(label_dir):
        if file_name.endswith('.csv'):
            file_path = os.path.join(label_dir, file_name)
            try:
                data = pd.read_csv(file_path, header=None).values  # shape: (12, 1024)
                if data.shape == expected_shape:
                    data_list.append(data)
                    file_names.append(file_name)
                else:
                    print(f"File {file_path} has incorrect shape: {data.shape}, expected {expected_shape}")
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue

    return np.array(data_list), file_names  # shape: (n_samples, 12, 1024)


# ====== PCA/ICA 批量降维方法 ======
def apply_pca_to_batch(data_array, n_components=64):
    """
    对整个 batch 的数据应用 PCA，并返回还原后的数据
    如果 n_components 过大，则自动限制为 min(n_samples, n_features)
    """
    n_samples, n_channels, n_points = data_array.shape
    flat_data = data_array.reshape(n_samples, -1)  # (n_samples, 12*1024)

    n_features = flat_data.shape[1]
    max_components = min(n_samples, n_features)

    if n_components > max_components:
        print(f"Warning: n_components={n_components} too large. Setting to {max_components}")
        n_components = max_components

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(flat_data)
    reconstructed_flat = pca.inverse_transform(transformed)
    reconstructed = reconstructed_flat.reshape(n_samples, n_channels, n_points)
    return reconstructed


def apply_ica_to_batch(data_array, n_components=64):
    """
    对整个 batch 的数据应用 ICA，并返回还原后的数据
    如果 n_components 过大，则自动限制为 min(n_samples, n_features)
    """
    n_samples, n_channels, n_points = data_array.shape
    flat_data = data_array.reshape(n_samples, -1)

    n_features = flat_data.shape[1]
    max_components = min(n_samples, n_features)

    if n_components > max_components:
        print(f"Warning: n_components={n_components} too large. Setting to {max_components}")
        n_components = max_components

    ica = FastICA(n_components=n_components, max_iter=400, tol=0.001, random_state=42)
    transformed = ica.fit_transform(flat_data)
    reconstructed_flat = ica.inverse_transform(transformed)
    reconstructed = reconstructed_flat.reshape(n_samples, n_channels, n_points)
    return reconstructed


# ====== 主预处理流程 ======
def preprocess_data(input_dir, output_dir, methods, expected_shape=(12, 1024)):
    """
    预处理多通道ECG数据：支持 per-channel 和 batch-level 操作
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

                print(f"[{phase}/{label}] Processing with {method_name}")

                data_array, file_names = load_all_data_from_dir(input_label_dir, expected_shape=expected_shape)
                if len(data_array) == 0:
                    print(f"No valid data in {input_label_dir}")
                    continue

                for params in method_params_list:
                    params_str = '_'.join([f"{k}_{v}" for k, v in params.items()])

                    processed_samples = []

                    if method_name == 'pca':
                        processed = apply_pca_to_batch(data_array, n_components=params.get('n_components', 64))
                    elif method_name == 'ica':
                        processed = apply_ica_to_batch(data_array, n_components=params.get('n_components', 64))
                    else:
                        for sample in data_array:
                            if method_name == 'loess':
                                processed = apply_loess_smoothing(sample, frac=params.get('frac', 0.01))
                            elif method_name == 'median':
                                processed = apply_median_filter(sample, kernel_size=params.get('kernel_size', 5))
                            elif method_name == 'gaussian':
                                processed = add_gaussian_noise(sample, mean=params.get('mean', 0), std=params.get('std', 0.1))
                            elif method_name == 'kalman':
                                processed = apply_kalman_filter(sample,
                                                               process_variance=params.get('process_variance', 1e-5),
                                                               measurement_variance=params.get('measurement_variance', 0.1))
                            elif method_name == 'wavelet':
                                processed = apply_wavelet_transform(sample,
                                                                   wavelet=params.get('wavelet', 'db4'),
                                                                   level=params.get('level', 1),
                                                                   mode=params.get('mode', 'symmetric'))
                            elif method_name == 'original':
                                processed = sample.copy()
                            else:
                                print(f"Method {method_name} not supported.")
                                break

                            processed_samples.append(processed)

                        processed = np.array(processed_samples)

                    # 保存每个样本
                    for i, file_name in enumerate(file_names):
                        output_file_name = f"{os.path.splitext(file_name)[0]}_{params_str}.csv"
                        output_file_path = os.path.join(method_label_dir, output_file_name)
                        np.savetxt(output_file_path, processed[i], delimiter=',', fmt='%.6f')

                    print(f"Saved {len(file_names)} files to {method_label_dir}")

if __name__ == "__main__":
    input_directory = r'D:\迅雷下载\ptb-xl\processed_ptbxl'
    output_directory = r'D:\迅雷下载\ptb-xl\ptbxl_T'

    methods = {
        'original': [{}],  # 不做任何处理，复制原始数据
        'loess': [{'frac': 0.01}],
        'median': [{'kernel_size': 5}],
        'gaussian': [{'mean': 0, 'std': 0.1}],  # 原 noise 方法，改名 gaussian
        'kalman': [{'process_variance': 1e-5, 'measurement_variance': 0.1}],
        'wavelet': [{'wavelet': 'db4', 'level': 3, 'mode': 'symmetric'}],
        'pca': [{'n_components': 20}],   # 推荐设置合理值，比如64或更小
        'ica': [{'n_components': 20}],
    }

    preprocess_data(input_directory, output_directory, methods)