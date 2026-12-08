"""Take the image model's baked-in dot pattern and static noise out of a plate or helper (non-local means,
edge-preserving). The stream adds its own fresh sensor noise every frame, so the plate must carry none.
usage: clean_plate.py <in> <out> [h=4]"""
import sys, cv2
h = float(sys.argv[3]) if len(sys.argv) > 3 else 4
cv2.imwrite(sys.argv[2], cv2.fastNlMeansDenoisingColored(cv2.imread(sys.argv[1]), None, h, h + 2, 5, 21), [cv2.IMWRITE_JPEG_QUALITY, 97])
