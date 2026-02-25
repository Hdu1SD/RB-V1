import rasterio
import numpy as np
from scipy.ndimage import generic_filter

# ================== 参数 ==================
#sample_img_path = r"E:\Data\20250804将乐稻叶瘟\地块1病.tif"   # 健康样本区影像
sample_img_path = r"E:\Data\20250804将乐稻叶瘟\地块总.tif"   # 健康样本区影像
big_img_path    = r"E:\Data\20250804将乐稻叶瘟\地块总.tif"       # 需要检测的整幅影像
out_path        = r"rice_disease_risk-2.tif"

eps = 1e-6
n_sigma = 0.1  # μ + 2σ
# =========================================


# ========= 病害指数函数 =========
def calc_DI(img):
    R  = img[5].astype("float32")
    RE = img[6].astype("float32")
    NIR = img[7].astype("float32")

    nRIBInir = ((NIR - RE) / (R + NIR + eps))/(RE/R)

    DI = nRIBInir
    return DI
# =================================


print("📍 第一步：计算健康样本阈值（忽略0值像元）")

with rasterio.open(sample_img_path) as src:
    sample_img = src.read()

DI_sample = calc_DI(sample_img)

# 有效像元掩膜：所有参与计算的波段都不能为0
valid_mask_sample = (
    (sample_img[5] > 0) &
    (sample_img[6] > 0) &
    (sample_img[7] > 0) &
    np.isfinite(DI_sample)
)

DI_valid = DI_sample[valid_mask_sample]

mu = np.mean(DI_valid)
sigma = np.std(DI_valid)
threshold = mu + n_sigma * sigma

print(f"μ = {mu:.4f}")
print(f"σ = {sigma:.4f}")
print(f"阈值 (μ + {n_sigma}σ) = {threshold:.4f}")
print("\n📍 第二步：在整幅影像中进行健康/病害区分")

with rasterio.open(big_img_path) as src:
    big_img = src.read()
    profile = src.profile

DI_big = calc_DI(big_img)

# 有效像元掩膜（0值不参与分类）
valid_mask_big = (
    (big_img[5] > 0) &
    (big_img[6] > 0) &
    (big_img[7] > 0) &
    np.isfinite(DI_big)
)

# 初始化输出（0 = 背景无效）
result = np.zeros_like(DI_big, dtype=np.uint8)

# 健康水稻
result[valid_mask_big] = 0

# 疑似病害水稻
result[(valid_mask_big) & (DI_big > threshold)] = 1


print("📍 第三步：保存结果")

profile.update(dtype=rasterio.uint8, count=1)

with rasterio.open(out_path, "w", **profile) as dst:
    dst.write(result, 1)
print("📍 第四步：生成带透明背景的彩色病害图")

height, width = result.shape

# 创建 RGBA 数组
rgba = np.zeros((4, height, width), dtype=np.uint8)

# ====== 有效像元掩膜（和前面保持一致） ======
valid_mask_big = (
    (big_img[5] > 0) &
    (big_img[6] > 0) &
    (big_img[7] > 0)
)

# ---------- 健康：绿色 ----------
rgba[0][(result == 0) & valid_mask_big] = 0     # R
rgba[1][(result == 0) & valid_mask_big] = 255   # G
rgba[2][(result == 0) & valid_mask_big] = 0     # B
rgba[3][(result == 0) & valid_mask_big] = 255   # Alpha 不透明

# ---------- 病害：红色 ----------
rgba[0][result == 1] = 255   # R
rgba[1][result == 1] = 0     # G
rgba[2][result == 1] = 0     # B
rgba[3][result == 1] = 255   # Alpha 不透明

# 其它区域 Alpha=0 → 完全透明

color_out_path = out_path.replace(".tif", "_color_rgba.tif")

profile.update(
    dtype=rasterio.uint8,
    count=4   # RGBA
)

with rasterio.open(color_out_path, "w", **profile) as dst:
    dst.write(rgba)

print("✅ 透明背景彩色病害图已生成：", color_out_path)
print("✅ 输出完成：", out_path)
