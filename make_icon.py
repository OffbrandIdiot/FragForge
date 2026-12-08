from PIL import Image, ImageDraw
S = 1024
im = Image.new("RGBA", (S, S))
d = ImageDraw.Draw(im)
d.rounded_rectangle([24, 24, S - 24, S - 24], 220, fill=(21, 22, 27, 255))
o, w = (255, 122, 26, 255), (245, 245, 250, 255)
d.ellipse([190, 190, S - 190, S - 190], outline=o, width=56)
for box in ([484, 96, 540, 292], [484, 732, 540, 928], [96, 484, 292, 540], [732, 484, 928, 540]):
    d.rounded_rectangle(box, 24, fill=o)
for i, h in enumerate([90, 190, 320, 190, 90]):   # sound wave in the scope
    x = 360 + i * 72
    d.rounded_rectangle([x, 512 - h // 2, x + 40, 512 + h // 2], 20, fill=w)
im.save("icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
im.resize((256, 256), Image.LANCZOS).save("icon_preview.png")
