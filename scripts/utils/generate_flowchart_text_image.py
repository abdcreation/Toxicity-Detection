from PIL import Image, ImageDraw, ImageFont
import textwrap

# Simple text renderer as fallback if Graphviz is not installed
text = '''
Start -> Imports -> Config
 -> Data Loading (clean negatives, split modalities)
 -> Model Definitions -> Training Utilities
 -> 5-fold CV -> Metrics summary & CSV
 -> Comparison Plotting -> Export Figures & CSVs -> End
'''

# Render text into simple PNG
img_w, img_h = 1200, 400
bg = (255, 255, 255)
fg = (20, 20, 20)
img = Image.new('RGB', (img_w, img_h), color=bg)
d = ImageDraw.Draw(img)
try:
    fnt = ImageFont.truetype('arial.ttf', 16)
except Exception:
    fnt = ImageFont.load_default()

margin = 20
wrapped = '\n'.join(textwrap.wrap(text, width=80))
d.text((margin, margin), wrapped, font=fnt, fill=fg)
img.save('docs/flowchart_text_fallback.png')
print('Wrote docs/flowchart_text_fallback.png')
