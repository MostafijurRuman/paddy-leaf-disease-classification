import os, sys, json
from PIL import Image
root = sys.argv[1]
exts = {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
counts = {}
bad = []
total = 0
for dirpath, dirs, files in os.walk(root):
    for fn in files:
        if os.path.splitext(fn)[1].lower() in exts:
            p = os.path.join(dirpath, fn)
            rel_dir = os.path.relpath(dirpath, root)
            counts[rel_dir] = counts.get(rel_dir, 0) + 1
            total += 1
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception as e:
                bad.append((p, str(e)))
print(json.dumps({'total_images': total, 'per_folder': counts, 'corrupted': bad}, indent=1))
