# Run once (and again if you change SPECIES or the image size).
# First: pip install -U ultralytics coremltools   (ultralytics 8.4.75+)
from ultralytics import YOLOE

SPECIES = ["fish", "crab", "sea star", "squid", "jellyfish", "shrimp",
           "octopus", "eel", "sea urchin", "animal"]  # no plankton/snow-like words

model = YOLOE("yoloe-26n-seg.pt")
model.set_classes(SPECIES)  # classes get baked into the export
model.export(format="coreml",
             quantize=16,   # FP16, so the Neural Engine can be used
             imgsz=320,     # must match IMG_SIZE in the main script
             nms=False)     # overwrites the old .mlpackage