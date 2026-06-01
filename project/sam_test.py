# sam_test.py
from segment_anything import sam_model_registry

sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b.pth")
print("Loaded SAM model:", sam)