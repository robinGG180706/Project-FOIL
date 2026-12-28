SEED = 42
MAX_COLS = 5
MOMENTUM = 0.9
GAMMA = 0.95
BATCH_SIZE = 128
NUM_TRAIN = 50000
STEP_MAX = 25000 # see fig 1a
WEIGHT_DECAY = 5e-4 # our choice (same as HW2): the paper does not give its value
PAPER_COUNTS = {  # Table 1
    "inception": 1_649_402,
    "inception_no_bn": 1_649_402,
    "alexnet": 1_387_786,
    "mlp_3x512": 1_735_178,
    "mlp_1x512": 1_209_866,
}

# Initial learning rates from Appendix A
LEARNING_RATES = {
    "inception": 0.1,
    "inception_no_bn": 0.1,
    "alexnet": 0.01,
    "mlp_3x512": 0.01,
    "mlp_1x512": 0.01,
}
