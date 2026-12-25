# -*- coding: utf-8 -*-
"""
lmcp App 图标生成脚本（黑客风 · 打针版）
纯代码绘制，无版权风险：黑底 + 网格 + 45° 注射器 + 终端绿药水/粒子 + lmcp
重跑: python scripts/make_icon.py
"""
from PIL import Image, ImageDraw, ImageFont
import os

S = 1024
img = Image.new('RGB', (S, S), (8, 10, 14))
d = ImageDraw.Draw(img)

# 淡网格：黑客矩阵感
GRID = (13, 26, 18)
for y in range(0, S, 32):
    d.line([(0, y), (S, y)], fill=GRID, width=1)
for x in range(0, S, 32):
    d.line([(x, 0), (x, S)], fill=GRID, width=1)

# 注射器画在独立图层（正置），最后旋转 45°（针头朝右下）
syr = Image.new('RGBA', (1000, 1000), (0, 0, 0, 0))
sd = ImageDraw.Draw(syr)

ACCENT = (255, 106, 61, 255)   # 橙红（OpenHands 系主色）
GREEN = (60, 255, 140, 255)    # 终端绿
PANEL = (16, 20, 26, 255)
LINE = (45, 52, 64, 255)

# 推杆头 + 柱塞（左侧）
sd.rectangle([30, 420, 62, 480], fill=ACCENT)
sd.line([(62, 450), (152, 450)], fill=ACCENT, width=22)

# 针管
sd.rounded_rectangle([150, 380, 600, 520], radius=28, fill=PANEL, outline=ACCENT, width=10)
# 刻度线
for tx in range(215, 580, 65):
    sd.line([(tx, 402), (tx, 442)], fill=LINE, width=8)
# 管内绿色药水（正在注射，液面偏右）
sd.rounded_rectangle([370, 398, 586, 502], radius=18, fill=(60, 255, 140, 80))

# 针座 + 针头
sd.rectangle([600, 422, 642, 478], fill=(205, 215, 228, 255))
sd.line([(642, 450), (842, 450)], fill=(224, 232, 240, 255), width=10)

# 针尖射出的数据粒子（绿色像素块，注入感）
for px, py, s in [(868, 430, 16), (900, 470, 12), (858, 496, 9), (926, 420, 9), (892, 502, 7), (944, 452, 6)]:
    sd.rectangle([px, py, px + s, py + s], fill=GREEN)

rotated = syr.rotate(-135, resample=Image.BICUBIC, center=(500, 500))  # 针头朝左下：插别人，不是插自己
img.paste(rotated, (0, 0), rotated)

# 右下角 lmcp（等宽小字）
d = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype('consola.ttf', 58)
except Exception:
    font = ImageFont.load_default()
d.text((S - 262, S - 108), 'lmcp', font=font, fill=(118, 128, 148))

out = os.path.join(os.path.dirname(__file__), '..', 'ios', 'lmcp',
                   'Images.xcassets', 'AppIcon.appiconset', 'app-icon-1024.png')
img.save(out)
print('icon saved:', os.path.abspath(out))
