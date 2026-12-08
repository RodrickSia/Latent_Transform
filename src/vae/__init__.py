"""LTA latent-transform attack through the Stable Diffusion 1.5 VAE.

    autoencoder                 load_vae / encode / decode
    generate_adversarial_image  per-image latent optimisation (Algorithm 1)
    loss                        EOT attack losses and the pixel/latent penalties
    utils                       perturbation + latent smoothing helpers
    main                        experiment CLI: python -m vae.main --surrogate resnet50 ...
    decode_delta                decode the latent perturbation on its own
"""
