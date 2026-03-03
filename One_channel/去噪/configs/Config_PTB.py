# config_files/FD_Configs.py
class Config(object):
    def __init__(self):
        # 模型配置
        self.input_channels = 12
        self.final_out_channels = 128
        self.num_classes = 5  # 根据您的标签数量调整
        self.dropout = 0.35

        # 卷积参数
        self.kernel_size = 3
        self.stride = 1
        self.features_len = 1024  # 您的数据长度

        # 训练参数
        self.optimizer = 'adam'
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.drop_last = True
        self.batch_size = 16

        # 对比学习参数
        self.Context_Cont = Context_Cont_configs()
        self.TC = TC()
        self.augmentation = augmentations()

        # 数据集名称
        # self.selected_dataset = 'FD'


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 0.001
        self.jitter_ratio = 0.001
        self.max_seg = 5


class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True


class TC(object):
    def __init__(self):
        self.hidden_dim = 100
        self.timesteps = 10
        self.temp = 0.07