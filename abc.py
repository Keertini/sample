import cv2
import numpy as np
import matplotlib.pyplot as plt

def read_and_resize(img1_path, img2_path):
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return img1, img2

def convolve(img, kernel):
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    padded = np.pad(img, ((pad_h,pad_h),(pad_w,pad_w)), mode='edge')
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+kh, j:j+kw]
            out[i,j] = np.sum(region * kernel)
    return out

def normalize_to_uint8(arr):
    m, M = arr.min(), arr.max()
    if M - m < 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - m) * 255.0 / (M - m)).astype(np.uint8)

def histogram_equalization(img):
    hist, _ = np.histogram(img.flatten(), 256, [0,256])
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_scaled = (cdf_masked - cdf_masked.min()) * 255 / (cdf_masked.max() - cdf_masked.min())
    cdf_final = np.ma.filled(cdf_scaled, 0).astype('uint8')
    return cdf_final[img]

def gray_level_modifications(img):
    negative = 255 - img
    log_trans = (255/np.log(1+np.max(img))) * (np.log(img+1))
    gamma_trans = np.array(255 * (img/255) ** 0.5, dtype='uint8')  # gamma=0.5
    return negative, log_trans.astype(np.uint8), gamma_trans

def sobel_edge(img):
    Kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    Ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    Gx = convolve(img, Kx)
    Gy = convolve(img, Ky)
    G = np.sqrt(Gx**2 + Gy**2)
    return normalize_to_uint8(G)

def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(-(size//2), size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2*sigma**2))
    return (k / k.sum()).astype(np.float32)

def non_max_suppression(grad, theta):
    rows, cols = grad.shape
    Z = np.zeros((rows, cols), dtype=np.float32)
    angle = (theta * 180.0 / np.pi) % 180.0
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            q, r = 0.0, 0.0
            a = angle[i,j]
            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                q, r = grad[i, j+1], grad[i, j-1]
            elif 22.5 <= a < 67.5:
                q, r = grad[i+1, j-1], grad[i-1, j+1]
            elif 67.5 <= a < 112.5:
                q, r = grad[i+1, j], grad[i-1, j]
            elif 112.5 <= a < 157.5:
                q, r = grad[i-1, j-1], grad[i+1, j+1]
            Z[i,j] = grad[i,j] if grad[i,j] >= q and grad[i,j] >= r else 0.0
    return Z

def hysteresis(img, low, high):
    strong, weak = 255, 75
    res = np.zeros_like(img, dtype=np.uint8)
    strong_i, strong_j = np.where(img >= high)
    weak_i, weak_j = np.where((img >= low) & (img < high))
    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak
    rows, cols = img.shape
    changed = True
    while changed:
        changed = False
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                if res[i,j] == weak and np.any(res[i-1:i+2, j-1:j+2] == strong):
                    res[i,j] = strong
                    changed = True
    res[res != strong] = 0
    return res

def canny_edge(img, t_low=50, t_high=100):
    gk = gaussian_kernel(5, 1.0)
    sm = convolve(img, gk)
    Kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    Ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    Gx, Gy = convolve(sm, Kx), convolve(sm, Ky)
    mag = np.sqrt(Gx**2 + Gy**2)
    theta = np.arctan2(Gy, Gx)
    nms = non_max_suppression(mag, theta)
    return hysteresis(normalize_to_uint8(nms), t_low, t_high)

def bfs(start, condition, mark):
    h, w = condition.shape
    visited = np.zeros((h,w), dtype=bool)
    q = [start]
    visited[start] = True
    mark(*start)
    while q:
        y, x = q.pop(0)
        for dy in [-1,0,1]:
            for dx in [-1,0,1]:
                ny, nx = y+dy, x+dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny,nx] and condition[ny,nx]:
                    visited[ny,nx] = True
                    mark(ny,nx)
                    q.append((ny,nx))

def connected_components(binary_img):
    label = 1
    output = np.zeros_like(binary_img, dtype=np.int32)
    for i in range(binary_img.shape[0]):
        for j in range(binary_img.shape[1]):
            if binary_img[i,j]==255 and output[i,j]==0:
                def mark(y,x): output[y,x] = label
                bfs((i,j), binary_img==255, mark)
                label+=1
    return output

def arithmetic_logical_ops(img1, img2):
    add = np.clip(img1.astype(np.int32)+img2.astype(np.int32),0,255).astype(np.uint8)
    sub = np.clip(img1.astype(np.int32)-img2.astype(np.int32),0,255).astype(np.uint8)
    mul = np.clip((img1.astype(np.float32)*img2.astype(np.float32))/255,0,255).astype(np.uint8)
    div = np.clip((img1.astype(np.float32)/(img2+1e-5))*255,0,255).astype(np.uint8)
    bitwise_not = 255 - img1
    xor = np.bitwise_xor(img1, img2)
    return add, sub, mul, div, bitwise_not, xor

def sampling_quantization(img, factor=2, levels=16):
    sampled = img[::factor, ::factor]
    quantized = np.floor(img / (256/levels)) * (256/levels)
    return sampled.astype(np.uint8), quantized.astype(np.uint8)

def thresholding(img):
    binary = np.where(img>127,255,0).astype(np.uint8)
    hist, _ = np.histogram(img.ravel(), 256, [0,256])
    total, sum_total = img.size, np.dot(np.arange(256), hist)
    sumB, wB, max_var, thresh = 0,0,0,0
    for t in range(256):
        wB += hist[t]
        if wB==0: continue
        wF = total-wB
        if wF==0: break
        sumB += t*hist[t]
        mB, mF = sumB/wB, (sum_total-sumB)/wF
        var_between = wB*wF*(mB-mF)**2
        if var_between>max_var:
            max_var, thresh = var_between, t
    otsu = np.where(img>=thresh,255,0).astype(np.uint8)
    multi = np.zeros_like(img)
    multi[(img>=85)&(img<170)] = 127
    multi[img>=170] = 255
    return binary, otsu, multi

def zero_order_hold(img, scale=2):
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)

def first_order_hold(img, scale=2):
    rows, cols = img.shape
    enlarged = np.zeros((rows*scale, cols*scale), dtype=np.uint8)
    for i in range(rows*scale):
        for j in range(cols*scale):
            x, y = i/scale, j/scale
            x0, y0 = int(x), int(y)
            x1, y1 = min(x0+1, rows-1), min(y0+1, cols-1)
            dx, dy = x-x0, y-y0
            val = (1-dx)*(1-dy)*img[x0,y0] + dx*(1-dy)*img[x1,y0] + (1-dx)*dy*img[x0,y1] + dx*dy*img[x1,y1]
            enlarged[i,j] = int(val)
    return enlarged

def flip_horizontal(img): return img[:, ::-1]
def flip_vertical(img): return img[::-1, :]
def flip_both(img): return img[::-1, ::-1]

def crop_center(img, crop_ratio=0.5):
    h, w = img.shape
    ch, cw = int(h*crop_ratio), int(w*crop_ratio)
    y0, x0 = (h-ch)//2, (w-cw)//2
    return img[y0:y0+ch, x0:x0+cw]

def zoom_center(img, factor=2):
    crop = crop_center(img, 1.0/factor)
    up = zero_order_hold(crop, factor)
    return up[:img.shape[0], :img.shape[1]]

def region_growing(img, seed=None, thresh=10):
    h, w = img.shape
    if seed is None: seed = (h//2, w//2)
    sy, sx = seed
    seed_val = int(img[sy, sx])
    output = np.zeros((h,w), dtype=np.uint8)

    def condition(y,x): return abs(int(img[y,x]) - seed_val) <= thresh
    def mark(y,x): output[y,x] = 255

    bfs(seed, np.vectorize(condition)(*np.indices(img.shape)), mark)
    return output

def split_merge(img, var_thresh=500.0, min_size=16):
    h, w = img.shape
    seg = np.zeros_like(img, dtype=np.uint8)
    def process(y0,x0,h_,w_):
        region = img[y0:y0+h_, x0:x0+w_]
        if np.var(region) <= var_thresh or min(h_,w_) <= min_size:
            seg[y0:y0+h_, x0:x0+w_] = int(np.mean(region))
        else:
            h2, w2 = h_//2, w_//2
            if h2==0 or w2==0:
                seg[y0:y0+h_, x0:x0+w_] = int(np.mean(region))
                return
            process(y0,x0,h2,w2)
            process(y0,x0+w2,h2,w_-w2)
            process(y0+h2,x0,h_-h2,w2)
            process(y0+h2,x0+w2,h_-h2,w_-w2)
    process(0,0,h,w)
    return seg

img1, img2 = read_and_resize("sample1.jpeg", "sample2.jpeg")
he_img = histogram_equalization(img1)
negative, log_img, gamma_img = gray_level_modifications(img1)
sobel_img = sobel_edge(img1)
canny_img = canny_edge(img1)
binary_img = np.where(img1>127,255,0).astype(np.uint8)
connected = connected_components(binary_img)
add, sub, mul, div, bitwise_not, xor = arithmetic_logical_ops(img1, img2)
sampled, quantized = sampling_quantization(img1)
binary, otsu, multi = thresholding(img1)
zoh, foh = zero_order_hold(img1), first_order_hold(img1)
flip_h, flip_v, flip_b = flip_horizontal(img1), flip_vertical(img1), flip_both(img1)
crop_img, zoom_img = crop_center(img1, 0.5), zoom_center(img1, 2)
region_grow = region_growing(img1)
splitmerge = split_merge(img1)

images = [
    ("Original", img1), ("Hist Equalized", he_img),
    ("Negative", negative), ("Log", log_img), ("Gamma", gamma_img),
    ("Sobel", sobel_img), ("Canny", canny_img),
    ("Connected", (connected*40).astype(np.uint8)),
    ("Add", add), ("Subtract", sub), ("Multiply", mul),
    ("Divide", div), ("NOT", bitwise_not), ("XOR", xor),
    ("Sampled (↓)", sampled), ("Quantized", quantized),
    ("Binary", binary), ("Otsu", otsu), ("Multi-threshold", multi),
    ("ZOH (×2)", zoh), ("FOH (×2)", foh),
    ("Flip H", flip_h), ("Flip V", flip_v), ("Flip Both", flip_b),
    ("Crop (center)", crop_img), ("Zoom (center ×2)", zoom_img),
    ("Region Growing", region_grow), ("Split & Merge", splitmerge)
]

n, cols = len(images), 5
rows = round(n / cols)
plt.figure(figsize=(3.5*cols, 3.5*rows))
for i, (title, img) in enumerate(images, 1):
    plt.subplot(rows, cols, i)
    plt.imshow(img, cmap="gray")
    plt.title(title, fontsize=10)
    plt.axis("off")
plt.tight_layout()
plt.show()
