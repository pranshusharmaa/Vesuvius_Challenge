# Vesuvius_Challenge
Fast Vesuvius Surface Detection pipeline: extract sharded 3D patches, train a 3D U Net with AMP on GPU, and export best and last checkpoints for Kaggle inference. Includes RAM preload extraction for H100 speed, void label masking, and RunPod friendly scripts for quick end to end runs.
