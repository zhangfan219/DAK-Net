# device settings
device = 'cuda'  # or 'cpu'

# data settings
dataset_dir = './datasets'  # parent directory of class folders
feature_dir = './features/'  # 特征存储目录路径
use_3D_dataset = True  # is MVTec 3D used?
pre_extracted = True  # 是否使用预提取的特征 (recommended)
modelname = "my_experiment"  # 实验名称，用于保存结果和日志
print(modelname)

# inputs
img_len = 768  # 输入图像的宽度/高度
img_size = (img_len, img_len)
img_dims = [3] + list(img_size)  # 图像维度[通道数, 高度, 宽度]
depth_len = img_len // 4  # 深度图的宽度/高度(原图的1/4)
depth_downscale = 8  # 深度图下采样因子  4
depth_channels = depth_downscale ** 2  # unshuffling操作后的通道数 unshuffling是一种空间到深度变换，用于降采样并增加通道数。
map_len = img_len // 32  # 特征图的宽度/高度 (dependent on feature extractor!) 16
extract_layer = [35]  # 从哪一层提取特征 11
img_feat_dims = 304  # 图像特征维度数 (dependent on feature extractor!) 1024

if not use_3D_dataset:
    mode = 'RGB'  # force RGB if no 3D data is available
else:
    mode = ['RGB', 'depth', 'combi'][2]

n_feat = {'RGB': img_feat_dims, 'depth': depth_channels, 'combi': img_feat_dims + depth_channels}[mode]

training_mask = (mode != 'RGB')  # use foreground mask for training?
eval_mask = (mode != 'RGB')  # use foreground mask for evaluation?

# 3D settings
dilate_mask = True  # 是否膨胀掩膜
dilate_size = 8  # 膨胀尺寸 8
n_fills = 3  # 填充次数 3
bg_thresh = 0.015  # 背景阈值  7e-3

# transformation settings  图像归一化的均值和标准差
norm_mean, norm_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# network hyperparameters 网络超参数
clamp = 1.9  # clamping参数(限制值范围) 1.9
n_coupling_blocks = 4  # higher = more flexible = more unstable耦合块数量 4
channels_hidden_teacher = 64  # 教师模型和学生模型的隐藏层神经元数量
channels_hidden_student = 1024  # number of neurons in hidden layers of student
use_gamma = True  # 是否使用gamma参数
kernel_sizes = [3] * (n_coupling_blocks - 1) + [5]  # 卷积核大小列表
pos_enc = True  # use positional encoding  是否使用位置编码
pos_enc_dim = 32  # number of dimensions of positional encoding  位置编码维度
asymmetric_student = True  # 是否使用非对称学生模型
n_st_blocks = 4  # 学生模型中残差块的数量

# training parameters
lr = 2e-4   # 学习率     2e-6
batch_size = 8  # 训练批次大小
eval_batch_size = batch_size * 2
# total epochs = meta_epochs * sub_epochs
# evaluation after <sub_epochs> epochs
meta_epochs = 3  # total epochs = meta_epochs * sub_epochs
sub_epochs = 24  # batch_size # evaluate after this number of epochs   8*32

# output settings
verbose = True  # 是否显示详细信息
hide_tqdm_bar = True
save_model = True

# eval settings
localize = True  # 是否进行异常定位