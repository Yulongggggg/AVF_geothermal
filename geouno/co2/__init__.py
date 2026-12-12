"""CO₂ storage benchmark from Supplementary Section S7.2."""

MODEL_NAMES = {
    "fno": "FNO",
    "ufno": "U-FNO",
    "unet": "U-Net",
    "pod_deeponet512": "POD-DeepONet (512)",
    "mionet": "MIONet",
    "podmix512_p1": "GeoUNO (512 POD)",
    "podmix1024_p1": "GeoUNO (1,024 POD)",
}
PAPER_MODELS = tuple(MODEL_NAMES)
TRAINABLE_MODELS = tuple(name for name in PAPER_MODELS if name != "ufno")
SEEDS = (20261003, 20261004, 20261005)
TEST_CASES, TIMES = 500, 24
